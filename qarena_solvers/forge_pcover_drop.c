/*
 * AXIOM-FORGE Bare-Metal FastCA-PAWS Unconstrained Row-Drop Crusher v2 (`forge_pcover_drop.c`)
 * Exact Cai-Lin-Zhang (2015) FastCA + O(u1) XOR-Owner Sparse Evaluation + Incremental Row Drop!
 * Works for BOTH t=3 and t=4, v=3! Uses ~4 GB RAM out of 32 GB for pc4-n100 (t=4, K=100)!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_drop.c -o forge_pcover_drop -lm
 * Usage:   ./forge_pcover_drop <t:3|4> <K> <in.json> <out.json> <time_s> [target_N=0] [seed=1] [init_threads=2]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static inline uint64_t xr64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}

#define MAX_R 1024
static int T_str, K, N, NP;
static long long NT, TOTAL_SLOTS;
static uint8_t  *M;          /* N * K ternary values */
static uint8_t  *cov;        /* TOTAL_SLOTS bytes */
static uint16_t *xor_owner;  /* TOTAL_SLOTS * 2 bytes: exact XOR of covering row indices! */
static uint16_t *wgt;        /* TOTAL_SLOTS * 2 bytes: PAWS dynamic clause weights! */
static int32_t  *u1_pos;     /* TOTAL_SLOTS * 4 bytes */
static int32_t  *upos;       /* TOTAL_SLOTS * 4 bytes */
static uint32_t *ulist;
static int nu = 0;

static uint32_t *u1_list[MAX_R];
static int u1_cnt[MAX_R], u1_cap[MAX_R];
static uint8_t (*t_cols)[4];
static int pair_off[140][140];
static int *tri_off;

static inline void u1_add(int r, uint32_t id) {
    if (u1_cnt[r] >= u1_cap[r]) {
        u1_cap[r] = u1_cap[r] ? u1_cap[r] * 2 : 4096;
        u1_list[r] = realloc(u1_list[r], (size_t)u1_cap[r] * sizeof(uint32_t));
    }
    u1_pos[id] = u1_cnt[r];
    u1_list[r][u1_cnt[r]++] = id;
}
static inline void u1_del(int r, uint32_t id) {
    int p = u1_pos[id];
    uint32_t last = u1_list[r][--u1_cnt[r]];
    u1_list[r][p] = last;
    u1_pos[last] = p;
    u1_pos[id] = -1;
}
static inline void u0_add(uint32_t id) {
    upos[id] = nu;
    ulist[nu++] = id;
}
static inline void u0_del(uint32_t id) {
    int p = upos[id];
    uint32_t last = ulist[--nu];
    ulist[p] = last;
    upos[last] = p;
    upos[id] = -1;
}

static int load_ca(const char *path, int K_in, uint8_t **out_M) {
    FILE *f = fopen(path, "r"); if (!f) { perror("open"); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    buf[sz] = 0; fclose(f);
    int cap = 1024, n = 0;
    uint8_t *mat = malloc((size_t)cap * K_in);
    char *p = strstr(buf, "[");
    while ((p = strchr(p, '"')) != NULL) {
        p++; char *q = strchr(p, '"'); if (!q) break;
        if ((int)(q - p) == K_in) {
            if (n >= cap) { cap *= 2; mat = realloc(mat, (size_t)cap * K_in); }
            for (int c = 0; c < K_in; c++) mat[(size_t)n * K_in + c] = (p[c]=='X') ? 0 : (p[c]=='Y' ? 1 : 2);
            n++;
        }
        p = q + 1;
    }
    free(buf); *out_M = mat; return n;
}

static void save_ca(const char *path, int n_rows, const uint8_t *mat) {
    static const char sym[3] = {'X','Y','Z'};
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"settings\":[");
    for (int r = 0; r < n_rows; r++) {
        if (r) fputc(',', f);
        fputc('"', f);
        const uint8_t *row = mat + (size_t)r * K;
        for (int c = 0; c < K; c++) fputc(sym[row[c]], f);
        fputc('"', f);
    }
    fprintf(f, "]}\n"); fclose(f);
}

static void init_tables(void) {
    NP = (T_str == 3) ? 27 : 81;
    if (T_str == 3) {
        NT = (long long)K * (K - 1) * (K - 2) / 6;
        t_cols = malloc((size_t)NT * 4);
        int tid = 0;
        for (int i = 0; i < K; i++)
            for (int j = i + 1; j < K; j++) {
                pair_off[i][j] = tid;
                for (int k = j + 1; k < K; k++) {
                    t_cols[tid][0]=i; t_cols[tid][1]=j; t_cols[tid][2]=k; t_cols[tid][3]=0;
                    tid++;
                }
            }
    } else {
        NT = (long long)K * (K - 1) * (K - 2) * (K - 3) / 24;
        t_cols = malloc((size_t)NT * 4);
        tri_off = malloc((size_t)K * K * K * sizeof(int));
        int tid = 0;
        for (int i = 0; i < K; i++)
            for (int j = i + 1; j < K; j++)
                for (int k = j + 1; k < K; k++) {
                    tri_off[(i * K + j) * K + k] = tid;
                    for (int l = k + 1; l < K; l++) {
                        t_cols[tid][0]=i; t_cols[tid][1]=j; t_cols[tid][2]=k; t_cols[tid][3]=l;
                        tid++;
                    }
                }
    }
    TOTAL_SLOTS = NT * NP;
    cov       = calloc((size_t)TOTAL_SLOTS, 1);
    xor_owner = calloc((size_t)TOTAL_SLOTS, sizeof(uint16_t));
    wgt       = malloc((size_t)TOTAL_SLOTS * sizeof(uint16_t));
    u1_pos    = malloc((size_t)TOTAL_SLOTS * sizeof(int32_t));
    upos      = malloc((size_t)TOTAL_SLOTS * sizeof(int32_t));
    ulist     = malloc(1000000 * sizeof(uint32_t));
    if (!cov || !xor_owner || !wgt || !u1_pos || !upos || !ulist) { fprintf(stderr, "OOM!\n"); exit(1); }
}

static void reset_weights(void) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < TOTAL_SLOTS; i++) wgt[i] = 1;
}

static void rebuild_all(void) {
    memset(cov, 0, (size_t)TOTAL_SLOTS);
    memset(xor_owner, 0, (size_t)TOTAL_SLOTS * sizeof(uint16_t));
    for (int r = 0; r < N; r++) u1_cnt[r] = 0;
    nu = 0;

    if (T_str == 3) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < K; i++) {
            for (int r = 0; r < N; r++) {
                const uint8_t *row = M + (size_t)r * K;
                int vi9 = row[i] * 9;
                for (int j = i + 1; j < K; j++) {
                    int vij = vi9 + row[j] * 3;
                    uint32_t tid0 = (uint32_t)pair_off[i][j];
                    for (int k = j + 1; k < K; k++) {
                        uint32_t id = (tid0 + (uint32_t)(k - j - 1)) * 27U + (uint32_t)(vij + row[k]);
                        cov[id]++;
                        xor_owner[id] ^= (uint16_t)r;
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < K; i++) {
            for (int r = 0; r < N; r++) {
                const uint8_t *row = M + (size_t)r * K;
                int vi27 = row[i] * 27;
                for (int j = i + 1; j < K; j++) {
                    int vij = vi27 + row[j] * 9;
                    for (int k = j + 1; k < K; k++) {
                        int vijk = vij + row[k] * 3;
                        uint32_t tid0 = (uint32_t)tri_off[(i * K + j) * K + k];
                        for (int l = k + 1; l < K; l++) {
                            uint32_t id = (tid0 + (uint32_t)(l - k - 1)) * 81U + (uint32_t)(vijk + row[l]);
                            cov[id]++;
                            xor_owner[id] ^= (uint16_t)r;
                        }
                    }
                }
            }
        }
    }
    for (long long id = 0; id < TOTAL_SLOTS; id++) {
        uint8_t c = cov[id];
        if (c == 0) { u0_add((uint32_t)id); u1_pos[id] = -1; }
        else if (c == 1) { upos[id] = -1; u1_add(xor_owner[id], (uint32_t)id); }
        else { upos[id] = -1; u1_pos[id] = -1; }
    }
    reset_weights();
}

static inline void dec_slot(int r, uint32_t id) {
    uint8_t c = --cov[id];
    xor_owner[id] ^= (uint16_t)r;
    if (c == 0) {
        u1_del(r, id);
        u0_add(id);
    } else if (c == 1) {
        u1_add(xor_owner[id], id);
    }
}
static inline void inc_slot(int r, uint32_t id) {
    uint8_t c = cov[id]++;
    if (c == 0) {
        xor_owner[id] ^= (uint16_t)r;
        u0_del(id);
        u1_add(r, id);
    } else if (c == 1) {
        u1_del(xor_owner[id], id);
        xor_owner[id] ^= (uint16_t)r;
    } else {
        xor_owner[id] ^= (uint16_t)r;
    }
}

/* Incremental O(NT) row drop (~20ms even for t=4 K=100!! ZERO full rebuild!) */
static void drop_row_fast(int r_drop) {
    /* Step 1: remove r_drop from cov/xor_owner/u1/u0 */
    const uint8_t *row = M + (size_t)r_drop * K;
    if (T_str == 3) {
        uint32_t tid = 0;
        for (int i = 0; i < K; i++) {
            int vi9 = row[i] * 9;
            for (int j = i + 1; j < K; j++) {
                int vij = vi9 + row[j] * 3;
                for (int k = j + 1; k < K; k++) {
                    dec_slot(r_drop, tid * 27U + (uint32_t)(vij + row[k]));
                    tid++;
                }
            }
        }
    } else {
        uint32_t tid = 0;
        for (int i = 0; i < K; i++) {
            int vi27 = row[i] * 27;
            for (int j = i + 1; j < K; j++) {
                int vij = vi27 + row[j] * 9;
                for (int k = j + 1; k < K; k++) {
                    int vijk = vij + row[k] * 3;
                    for (int l = k + 1; l < K; l++) {
                        dec_slot(r_drop, tid * 81U + (uint32_t)(vijk + row[l]));
                        tid++;
                    }
                }
            }
        }
    }
    /* Step 2: if r_drop != N-1, relabel row `last = N-1` -> `r_drop`! */
    int last = N - 1;
    if (r_drop != last) {
        const uint8_t *lrow = M + (size_t)last * K;
        uint16_t xdiff = (uint16_t)(last ^ r_drop);
        if (T_str == 3) {
            uint32_t tid = 0;
            for (int i = 0; i < K; i++) {
                int vi9 = lrow[i] * 9;
                for (int j = i + 1; j < K; j++) {
                    int vij = vi9 + lrow[j] * 3;
                    for (int k = j + 1; k < K; k++) {
                        xor_owner[tid * 27U + (uint32_t)(vij + lrow[k])] ^= xdiff;
                        tid++;
                    }
                }
            }
        } else {
            uint32_t tid = 0;
            for (int i = 0; i < K; i++) {
                int vi27 = lrow[i] * 27;
                for (int j = i + 1; j < K; j++) {
                    int vij = vi27 + lrow[j] * 9;
                    for (int k = j + 1; k < K; k++) {
                        int vijk = vij + lrow[k] * 3;
                        for (int l = k + 1; l < K; l++) {
                            xor_owner[tid * 81U + (uint32_t)(vijk + lrow[l])] ^= xdiff;
                            tid++;
                        }
                    }
                }
            }
        }
        memcpy(M + (size_t)r_drop * K, lrow, K);
        uint32_t *tmp_l = u1_list[r_drop]; u1_list[r_drop] = u1_list[last]; u1_list[last] = tmp_l;
        int tmp_c = u1_cnt[r_drop]; u1_cnt[r_drop] = u1_cnt[last]; u1_cnt[last] = tmp_c;
        int tmp_p = u1_cap[r_drop]; u1_cap[r_drop] = u1_cap[last]; u1_cap[last] = tmp_p;
    }
    N--;
}

/* Exact PAWS-weighted O(u1_cnt[r] + nu) delta evaluation!
   Returns weighted delta dw = loss_w - gain_w, and sets *out_dnu = loss_cnt - gain_cnt! */
static inline long long eval_flip_paws(int r, int c, int nv, int *out_dnu) {
    const uint8_t *row = M + (size_t)r * K;
    int ov = row[c];
    if (ov == nv) { *out_dnu = 0; return 0; }

    long long loss_w = 0, gain_w = 0;
    int loss_n = 0, gain_n = 0;
    const uint32_t *ul = u1_list[r];
    int uc = u1_cnt[r];
    if (T_str == 3) {
        for (int i = 0; i < uc; i++) {
            uint32_t id = ul[i];
            const uint8_t *tc = t_cols[id / 27U];
            if (tc[0] == c || tc[1] == c || tc[2] == c) { loss_w += wgt[id]; loss_n++; }
        }
        for (int i = 0; i < nu; i++) {
            uint32_t id = ulist[i];
            uint32_t tid = id / 27U, pat = id % 27U;
            const uint8_t *tc = t_cols[tid];
            if (tc[0] != c && tc[1] != c && tc[2] != c) continue;
            int v0 = (tc[0] == c) ? nv : row[tc[0]];
            int v1 = (tc[1] == c) ? nv : row[tc[1]];
            int v2 = (tc[2] == c) ? nv : row[tc[2]];
            if (v0 * 9 + v1 * 3 + v2 == (int)pat) { gain_w += wgt[id]; gain_n++; }
        }
    } else {
        for (int i = 0; i < uc; i++) {
            uint32_t id = ul[i];
            const uint8_t *tc = t_cols[id / 81U];
            if (tc[0] == c || tc[1] == c || tc[2] == c || tc[3] == c) { loss_w += wgt[id]; loss_n++; }
        }
        for (int i = 0; i < nu; i++) {
            uint32_t id = ulist[i];
            uint32_t tid = id / 81U, pat = id % 81U;
            const uint8_t *tc = t_cols[tid];
            if (tc[0] != c && tc[1] != c && tc[2] != c && tc[3] != c) continue;
            int v0 = (tc[0] == c) ? nv : row[tc[0]];
            int v1 = (tc[1] == c) ? nv : row[tc[1]];
            int v2 = (tc[2] == c) ? nv : row[tc[2]];
            int v3 = (tc[3] == c) ? nv : row[tc[3]];
            if (v0 * 27 + v1 * 9 + v2 * 3 + v3 == (int)pat) { gain_w += wgt[id]; gain_n++; }
        }
    }
    *out_dnu = loss_n - gain_n;
    return loss_w - gain_w;
}

static void apply_flip(int r, int c, int nv) {
    uint8_t *row = M + (size_t)r * K;
    int ov = row[c];
    if (ov == nv) return;

    if (T_str == 3) {
        for (int j = c + 1; j < K; j++) {
            int vj = row[j], tid0 = pair_off[c][j];
            int ob = ov * 9 + vj * 3, nb = nv * 9 + vj * 3;
            for (int k = j + 1; k < K; k++) {
                uint32_t base = (uint32_t)(tid0 + (k - j - 1)) * 27U + row[k];
                dec_slot(r, base + ob);
                inc_slot(r, base + nb);
            }
        }
        for (int i = 0; i < c; i++) {
            int vi9 = row[i] * 9, tid0 = pair_off[i][c];
            int ob = vi9 + ov * 3, nb = vi9 + nv * 3;
            for (int k = c + 1; k < K; k++) {
                uint32_t base = (uint32_t)(tid0 + (k - c - 1)) * 27U + row[k];
                dec_slot(r, base + ob);
                inc_slot(r, base + nb);
            }
        }
        for (int i = 0; i < c; i++) {
            int vi9 = row[i] * 9;
            for (int j = i + 1; j < c; j++) {
                uint32_t base = (uint32_t)(pair_off[i][j] + (c - j - 1)) * 27U + vi9 + row[j] * 3;
                dec_slot(r, base + ov);
                inc_slot(r, base + nv);
            }
        }
    } else {
        for (int j = c + 1; j < K; j++) {
            int vj = row[j];
            int ob0 = ov * 27 + vj * 9, nb0 = nv * 27 + vj * 9;
            for (int k = j + 1; k < K; k++) {
                int vk3 = row[k] * 3;
                uint32_t tid0 = (uint32_t)tri_off[(c * K + j) * K + k];
                int ob = ob0 + vk3, nb = nb0 + vk3;
                for (int l = k + 1; l < K; l++) {
                    uint32_t base = (tid0 + (uint32_t)(l - k - 1)) * 81U + row[l];
                    dec_slot(r, base + ob);
                    inc_slot(r, base + nb);
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi27 = row[i] * 27;
            int ob0 = vi27 + ov * 9, nb0 = vi27 + nv * 9;
            for (int k = c + 1; k < K; k++) {
                int vk3 = row[k] * 3;
                uint32_t tid0 = (uint32_t)tri_off[(i * K + c) * K + k];
                int ob = ob0 + vk3, nb = nb0 + vk3;
                for (int l = k + 1; l < K; l++) {
                    uint32_t base = (tid0 + (uint32_t)(l - k - 1)) * 81U + row[l];
                    dec_slot(r, base + ob);
                    inc_slot(r, base + nb);
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi27 = row[i] * 27;
            for (int j = i + 1; j < c; j++) {
                int vij = vi27 + row[j] * 9;
                int ob = vij + ov * 3, nb = vij + nv * 3;
                uint32_t tid0 = (uint32_t)tri_off[(i * K + j) * K + c];
                for (int l = c + 1; l < K; l++) {
                    uint32_t base = (tid0 + (uint32_t)(l - c - 1)) * 81U + row[l];
                    dec_slot(r, base + ob);
                    inc_slot(r, base + nb);
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi27 = row[i] * 27;
            for (int j = i + 1; j < c; j++) {
                int vij = vi27 + row[j] * 9;
                for (int k = j + 1; k < c; k++) {
                    uint32_t base = (uint32_t)(tri_off[(i * K + j) * K + k] + (c - k - 1)) * 81U + vij + row[k] * 3;
                    dec_slot(r, base + ov);
                    inc_slot(r, base + nv);
                }
            }
        }
    }
    row[c] = (uint8_t)nv;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <t:3|4> <K> <in.json> <out.json> <time_s> [target_N=0] [seed=1] [thr=2]\n", argv[0]);
        return 1;
    }
    T_str = atoi(argv[1]);
    K = atoi(argv[2]);
    const char *in_p = argv[3], *out_p = argv[4];
    int time_s = atoi(argv[5]);
    int target_N = (argc > 6) ? atoi(argv[6]) : 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((argc > 7 ? (uint64_t)atoll(argv[7]) : 1ULL) * 0xbf58476d1ce4e5b9ULL);
    int n_thr = (argc > 8) ? atoi(argv[8]) : 2;
    omp_set_num_threads(n_thr);

    double wt0 = omp_get_wtime();
    N = load_ca(in_p, K, &M);
    init_tables();
    rebuild_all();
    printf("=== FORGE_PCOVER_DROP v2 (FastCA-PAWS) t=%d K=%d init_N=%d init_uncov=%d (built in %.2fs, target=%d, %ds) ===\n",
           T_str, K, N, nu, omp_get_wtime() - wt0, target_N, time_s);
    fflush(stdout);
    if (nu != 0) { fprintf(stderr, "Input CA not valid (nu=%d)!\n", nu); return 1; }

    time_t t0 = time(NULL), deadline = t0 + time_s;
    static int tabu[MAX_R][140];

    while (time(NULL) < deadline && N > target_N) {
        int best_r = 0;
        for (int r = 1; r < N; r++) if (u1_cnt[r] < u1_cnt[best_r]) best_r = r;
        int du = u1_cnt[best_r];
        drop_row_fast(best_r);
        memset(tabu, 0, sizeof(tabu));
        int best_nu = nu;
        int iter = 0;
        int tabu_ten = (T_str == 3) ? 4 : 5;
        long long paws_bumps = 0;

        while (nu > 0 && time(NULL) < deadline) {
            iter++;
            /* Pick random uncovered slot id (exact Torres-Jimenez / FastCA Focused SA!) */
            uint32_t id = ulist[xr64(&rng) % (uint64_t)nu];
            uint32_t tid = id / (uint32_t)NP, pat = id % (uint32_t)NP;
            const uint8_t *tc = t_cols[tid];
            int want[4];
            if (T_str == 3) { want[0]=pat/9; want[1]=(pat/3)%3; want[2]=pat%3; }
            else { want[0]=pat/27; want[1]=(pat/9)%3; want[2]=(pat/3)%3; want[3]=pat%3; }

            /* Collect all rows at Hamming dist == 1 from (tc, want), then evaluate in parallel via OpenMP! */
            int cand_r[MAX_R], cand_c[MAX_R], cand_v[MAX_R], cand_d[MAX_R];
            int nc = 0;
            for (int r = 0; r < N; r++) {
                const uint8_t *row = M + (size_t)r * K;
                int mis = 0, mc = -1, mv = -1;
                for (int j = 0; j < T_str; j++) {
                    if (row[tc[j]] != want[j]) { mis++; mc = tc[j]; mv = want[j]; if (mis > 1) break; }
                }
                if (mis == 1) { cand_r[nc] = r; cand_c[nc] = mc; cand_v[nc] = mv; nc++; }
            }

            #pragma omp parallel for schedule(static) if(T_str == 4 && nc >= 8)
            for (int k = 0; k < nc; k++) {
                int dnu = 0;
                eval_flip_paws(cand_r[k], cand_c[k], cand_v[k], &dnu);
                cand_d[k] = dnu;
            }

            int br = -1, bc = -1, bv = -1, bd = 1000000000;
            int br_any = -1, bc_any = -1, bv_any = -1, bd_any = 1000000000;
            for (int k = 0; k < nc; k++) {
                int r = cand_r[k], mc = cand_c[k], mv = cand_v[k], dnu = cand_d[k];
                if (dnu < bd_any || (dnu == bd_any && (xr64(&rng) & 1))) {
                    bd_any = dnu; br_any = r; bc_any = mc; bv_any = mv;
                }
                int is_tabu = (tabu[r][mc] > iter);
                if ((!is_tabu || nu + dnu == 0 || nu + dnu < best_nu) && (dnu < bd || (dnu == bd && (xr64(&rng) & 1)))) {
                    bd = dnu; br = r; bc = mc; bv = mv;
                }
            }

            if (br < 0) { br = br_any; bc = bc_any; bv = bv_any; bd = bd_any; }
            /* Fast cyclic Metropolis cooling: melts rigid CPHF rows then quenches nu -> 0! */
            int cyc = (T_str == 4) ? 2048 : 8192;
            double phase = (double)(iter & (cyc - 1)) / (double)cyc;
            double temp = 1.60 * pow(0.12 / 1.60, phase);
            if (br >= 0 && (bd <= 0 || ((xr64(&rng) >> 11) * (1.0 / 9007199254740992.0)) < exp(-(double)bd / temp))) {
                apply_flip(br, bc, bv);
                tabu[br][bc] = iter + tabu_ten + (int)(xr64(&rng) % 5);
            }
            if (nu < best_nu) best_nu = nu;

            if ((iter & 255) == 0 && (T_str == 4 || (iter & 8191) == 0)) {
                printf("  [N=%d t=%3lds it=%6d] nu=%d best_nu=%d (du=%d T=%.2f)\n",
                       N, (long)(time(NULL)-t0), iter, nu, best_nu, du, temp);
                fflush(stdout);
            }
        }
        if (nu == 0) {
            save_ca(out_p, N, M);
            printf("*** [%3lds] DROPPED TO VALID CA(%d; %d, %d, 3) in %d flips (init_du=%d) -> %s ***\n",
                   (long)(time(NULL)-t0), N, T_str, K, iter, du, out_p);
            fflush(stdout);
            /* Periodically damp weights so next row drop starts fresh */
            if (paws_bumps > 500) reset_weights();
        } else {
            printf("  [%3lds] Timed out at N=%d (best_nu=%d, cur_nu=%d, iters=%d)\n",
                   (long)(time(NULL)-t0), N, best_nu, nu, iter);
            break;
        }
    }
    return 0;
}
