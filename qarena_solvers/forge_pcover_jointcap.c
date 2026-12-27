/*
 * AXIOM-FORGE Joint Multi-Row Residual Cap-Compressor (`forge_pcover_jointcap.c`)
 * Works for BOTH t=3 and t=4, v=3!
 *
 * Takes an existing valid CA JSON (produced by forge_pcover_hybrid3 / hybrid4),
 * fixes the first N_core rows, extracts the tiny exact residual Miss[0..nm-1] list,
 * and runs multi-thread Iterative Row-Drop PAWS + Targeted WalkSAT/SA jointly across
 * ALL R free cap rows! Every time R cap rows hit 0 misses, saves the new record
 * (N_core + R rows!), drops the least-essential cap row (R -> R - 1), and repeats!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_jointcap.c -o forge_pcover_jointcap -lm
 * Usage:   ./forge_pcover_jointcap <t:3|4> <K> <in.json> <N_core> <target_R> <time_s> <out.json> [threads=4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static inline uint64_t xrand(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}
static inline double urand(uint64_t *s) {
    return (xrand(s) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    uint8_t c[4];
    uint8_t v[4];
} Miss;

static int load_ca_json(const char *path, int K, uint8_t ***out_rows) {
    FILE *f = fopen(path, "r");
    if (!f) { perror("open json"); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    buf[sz] = 0;
    fclose(f);

    int cap = 1024, N = 0;
    uint8_t **rows = (uint8_t **)malloc((size_t)cap * sizeof(uint8_t *));
    char *p = strstr(buf, "[");
    if (!p) exit(1);
    while ((p = strchr(p, '"')) != NULL) {
        p++;
        char *q = strchr(p, '"');
        if (!q) break;
        if ((int)(q - p) == K) {
            if (N >= cap) { cap *= 2; rows = (uint8_t **)realloc(rows, (size_t)cap * sizeof(uint8_t *)); }
            rows[N] = (uint8_t *)malloc(K);
            for (int c = 0; c < K; c++) {
                rows[N][c] = (p[c] == 'X') ? 0 : (p[c] == 'Y' ? 1 : 2);
            }
            N++;
        }
        p = q + 1;
    }
    free(buf);
    *out_rows = rows;
    return N;
}

static void save_ca_json(const char *path, int N_core, uint8_t **core_rows, int R, const uint8_t *cap_rows, int K) {
    static const char sym[3] = {'X', 'Y', 'Z'};
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"settings\":[");
    int first = 1;
    for (int r = 0; r < N_core; r++) {
        if (!first) fputc(',', f); first = 0;
        fputc('"', f);
        for (int c = 0; c < K; c++) fputc(sym[core_rows[r][c]], f);
        fputc('"', f);
    }
    for (int r = 0; r < R; r++) {
        if (!first) fputc(',', f); first = 0;
        fputc('"', f);
        const uint8_t *row = cap_rows + (size_t)r * K;
        for (int c = 0; c < K; c++) fputc(sym[row[c]], f);
        fputc('"', f);
    }
    fprintf(f, "]}\n");
    fclose(f);
}

static int extract_misses(int t, int K, int N_core, uint8_t **core, Miss **out_miss) {
    int cap = 100000, nm = 0;
    Miss *miss = (Miss *)malloc((size_t)cap * sizeof(Miss));
    if (t == 3) {
        uint32_t full = (1U << 27) - 1U;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int c0 = 0; c0 < K; c0++) {
            Miss local[4096]; int nl = 0;
            for (int c1 = c0 + 1; c1 < K; c1++) {
                for (int c2 = c1 + 1; c2 < K; c2++) {
                    uint32_t mask = 0;
                    for (int r = 0; r < N_core; r++) {
                        mask |= (1U << (core[r][c0]*9 + core[r][c1]*3 + core[r][c2]));
                        if (mask == full) break;
                    }
                    if (mask != full) {
                        for (int code = 0; code < 27; code++) {
                            if (!(mask & (1U << code))) {
                                Miss m;
                                m.c[0]=c0; m.c[1]=c1; m.c[2]=c2; m.c[3]=0;
                                m.v[0]=code/9; m.v[1]=(code/3)%3; m.v[2]=code%3; m.v[3]=0;
                                local[nl++] = m;
                                if (nl == 4096) {
                                    #pragma omp critical
                                    {
                                        if (nm + nl > cap) { while (nm + nl > cap) cap *= 2; miss = realloc(miss, (size_t)cap * sizeof(Miss)); }
                                        memcpy(miss + nm, local, (size_t)nl * sizeof(Miss));
                                        nm += nl;
                                    }
                                    nl = 0;
                                }
                            }
                        }
                    }
                }
            }
            if (nl > 0) {
                #pragma omp critical
                {
                    if (nm + nl > cap) { while (nm + nl > cap) cap *= 2; miss = realloc(miss, (size_t)cap * sizeof(Miss)); }
                    memcpy(miss + nm, local, (size_t)nl * sizeof(Miss));
                    nm += nl;
                }
            }
        }
    } else {
        /* t = 4: use 2x uint64_t bitmask (64 + 17 bits = 81 bits!) */
        uint64_t full0 = ~0ULL, full1 = (1ULL << 17) - 1ULL;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int c0 = 0; c0 < K; c0++) {
            Miss local[4096]; int nl = 0;
            for (int c1 = c0 + 1; c1 < K; c1++) {
                for (int c2 = c1 + 1; c2 < K; c2++) {
                    for (int c3 = c2 + 1; c3 < K; c3++) {
                        uint64_t m0 = 0, m1 = 0;
                        for (int r = 0; r < N_core; r++) {
                            int code = core[r][c0]*27 + core[r][c1]*9 + core[r][c2]*3 + core[r][c3];
                            if (code < 64) m0 |= (1ULL << code);
                            else m1 |= (1ULL << (code - 64));
                            if (m0 == full0 && m1 == full1) break;
                        }
                        if (m0 != full0 || m1 != full1) {
                            for (int code = 0; code < 81; code++) {
                                int hit = (code < 64) ? (int)((m0 >> code) & 1ULL) : (int)((m1 >> (code - 64)) & 1ULL);
                                if (!hit) {
                                    Miss m;
                                    m.c[0]=c0; m.c[1]=c1; m.c[2]=c2; m.c[3]=c3;
                                    m.v[0]=code/27; m.v[1]=(code/9)%3; m.v[2]=(code/3)%3; m.v[3]=code%3;
                                    local[nl++] = m;
                                    if (nl == 4096) {
                                        #pragma omp critical
                                        {
                                            if (nm + nl > cap) { while (nm + nl > cap) cap *= 2; miss = realloc(miss, (size_t)cap * sizeof(Miss)); }
                                            memcpy(miss + nm, local, (size_t)nl * sizeof(Miss));
                                            nm += nl;
                                        }
                                        nl = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (nl > 0) {
                #pragma omp critical
                {
                    if (nm + nl > cap) { while (nm + nl > cap) cap *= 2; miss = realloc(miss, (size_t)cap * sizeof(Miss)); }
                    memcpy(miss + nm, local, (size_t)nl * sizeof(Miss));
                    nm += nl;
                }
            }
        }
    }
    *out_miss = miss;
    return nm;
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <t:3|4> <K> <in.json> <N_core> <target_R> <time_s> <out.json> [threads=4]\n", argv[0]);
        return 1;
    }
    int t = atoi(argv[1]), K = atoi(argv[2]);
    const char *in_path = argv[3];
    int N_core = atoi(argv[4]);
    int tgt_R = atoi(argv[5]);
    int time_s = atoi(argv[6]);
    const char *out_path = argv[7];
    int n_thr = (argc > 8) ? atoi(argv[8]) : 4;
    omp_set_num_threads(n_thr);

    uint8_t **all_rows = NULL;
    int N_in = load_ca_json(in_path, K, &all_rows);
    if (N_core > N_in) N_core = N_in;
    printf("Loaded %s: N=%d, K=%d, t=%d | fixing N_core=%d, compressing R=%d -> target_R=%d\n",
           in_path, N_in, K, t, N_core, N_in - N_core, tgt_R);
    fflush(stdout);

    Miss *miss = NULL;
    int nm = extract_misses(t, K, N_core, all_rows, &miss);
    printf("Extracted %d exact residual uncovered %d-tuples after N_core=%d rows!\n", nm, t, N_core);
    fflush(stdout);
    if (nm == 0) {
        save_ca_json(out_path, N_core, all_rows, 0, NULL, K);
        return 0;
    }

    /* Build per-column adjacency into miss[] */
    int *deg = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) for (int j = 0; j < t; j++) deg[miss[i].c[j]]++;
    int *off = (int *)malloc((K + 1) * sizeof(int));
    off[0] = 0;
    for (int c = 0; c < K; c++) off[c + 1] = off[c] + deg[c];
    int *adj_id = (int *)malloc((size_t)off[K] * sizeof(int));
    uint8_t *adj_v = (uint8_t *)malloc((size_t)off[K]);
    int *cur = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) {
        for (int j = 0; j < t; j++) {
            int c = miss[i].c[j];
            int idx = off[c] + cur[c]++;
            adj_id[idx] = i;
            adj_v[idx] = miss[i].v[j];
        }
    }
    free(deg); free(cur);

    /* Start from existing cap rows (or random if tgt_R < N_in - N_core) */
    int cur_R = N_in - N_core;
    uint8_t *best_cap = (uint8_t *)malloc((size_t)(cur_R + 1) * K);
    for (int r = 0; r < cur_R; r++) memcpy(best_cap + (size_t)r * K, all_rows[N_core + r], K);
    save_ca_json(out_path, N_core, all_rows, cur_R, best_cap, K);

    time_t t0 = time(NULL), deadline = t0 + time_s;

    /* Iterative row-drop: drop 1 row at a time and solve with 4 parallel WalkSAT/PAWS threads! */
    while (cur_R > tgt_R && time(NULL) < deadline) {
        int next_R = cur_R - 1;
        /* Pick the row in best_cap with FEWEST uniquely covered misses to drop! */
        int *cc = (int *)calloc(nm, sizeof(int));
        int *who = (int *)malloc(nm * sizeof(int));
        for (int r = 0; r < cur_R; r++) {
            const uint8_t *row = best_cap + (size_t)r * K;
            for (int i = 0; i < nm; i++) {
                int ok = 1;
                for (int j = 0; j < t; j++) if (row[miss[i].c[j]] != miss[i].v[j]) { ok = 0; break; }
                if (ok) { cc[i]++; who[i] = r; }
            }
        }
        int *uniq = (int *)calloc(cur_R, sizeof(int));
        for (int i = 0; i < nm; i++) if (cc[i] == 1) uniq[who[i]]++;
        int drop_r = 0;
        for (int r = 1; r < cur_R; r++) if (uniq[r] < uniq[drop_r]) drop_r = r;
        int drop_u = uniq[drop_r];
        free(cc); free(who); free(uniq);

        uint8_t *seed_cap = (uint8_t *)malloc((size_t)next_R * K);
        for (int r = 0, rr = 0; r < cur_R; r++) {
            if (r == drop_r) continue;
            memcpy(seed_cap + (size_t)(rr++) * K, best_cap + (size_t)r * K, K);
        }

        volatile int solved = 0;
        uint8_t *sol_cap = (uint8_t *)malloc((size_t)next_R * K);

        #pragma omp parallel num_threads(n_thr)
        {
            int tid = omp_get_thread_num();
            uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1 + next_R * 17) ^ ((uint64_t)time(NULL) * 0xbf58476d1ce4e5b9ULL);
            uint8_t *cap = (uint8_t *)malloc((size_t)next_R * K);
            uint8_t *mc  = (uint8_t *)malloc((size_t)next_R * nm);
            uint16_t *cov = (uint16_t *)malloc(nm * sizeof(uint16_t));
            int *ulist = (int *)malloc(nm * sizeof(int));
            int *upos  = (int *)malloc(nm * sizeof(int));
            uint32_t *wgt = (uint32_t *)malloc(nm * sizeof(uint32_t));
            int *tabu = (int *)calloc((size_t)next_R * K * 3, sizeof(int));

            /* Thread 0,1 start from seed_cap; Thread 2,3 start from perturbed/random! */
            int attempt = 0;
            while (!solved && time(NULL) < deadline) {
                attempt++;
                if (attempt == 1 && tid < 2) {
                    memcpy(cap, seed_cap, (size_t)next_R * K);
                    if (tid == 1) {
                        for (int k = 0; k < next_R * 3; k++) cap[xrand(&rng) % (next_R * K)] = (uint8_t)(xrand(&rng) % 3);
                    }
                } else {
                    memcpy(cap, seed_cap, (size_t)next_R * K);
                    int nmut = (tid == 3) ? (next_R * K) : (next_R * 8);
                    for (int k = 0; k < nmut; k++) cap[xrand(&rng) % (next_R * K)] = (uint8_t)(xrand(&rng) % 3);
                }

                memset(cov, 0, nm * sizeof(uint16_t));
                for (int r = 0; r < next_R; r++) {
                    const uint8_t *row = cap + (size_t)r * K;
                    uint8_t *mcr = mc + (size_t)r * nm;
                    for (int i = 0; i < nm; i++) {
                        int m = 0;
                        for (int j = 0; j < t; j++) m += (row[miss[i].c[j]] == miss[i].v[j]);
                        mcr[i] = (uint8_t)m;
                        if (m == t) cov[i]++;
                    }
                }
                int nu = 0;
                for (int i = 0; i < nm; i++) {
                    wgt[i] = 1;
                    if (cov[i] == 0) { upos[i] = nu; ulist[nu++] = i; } else upos[i] = -1;
                }
                memset(tabu, 0, (size_t)next_R * K * 3 * sizeof(int));

                int max_steps = 40000;
                int tenure = 5 + (int)(xrand(&rng) % 8);
                for (int step = 1; step <= max_steps && nu > 0 && !solved; step++) {
                    if ((step & 255) == 0 && time(NULL) >= deadline) break;

                    /* Pick random uncovered residual tuple uid! */
                    int uid = ulist[xrand(&rng) % nu];
                    Miss um = miss[uid];

                    /* Find best single-cell flip among ALL (r, j) that moves uid closer or covers uid! */
                    int best_r = -1, best_c = -1, best_nv = -1;
                    long long best_score = 1LL << 60;
                    int n_ties = 0;

                    for (int r = 0; r < next_R; r++) {
                        uint8_t *mcr = mc + (size_t)r * nm;
                        if (mcr[uid] < t - 1) continue; /* only rows at distance 1 from covering uid! */
                        /* Find the 1 mismatched column */
                        const uint8_t *row = cap + (size_t)r * K;
                        int mc_j = -1;
                        for (int j = 0; j < t; j++) if (row[um.c[j]] != um.v[j]) { mc_j = j; break; }
                        if (mc_j < 0) continue;
                        int c = um.c[mc_j], nv = um.v[mc_j], ov = row[c];

                        /* Compute exact weighted delta! */
                        long long dw = 0;
                        int dn = 0;
                        int o0 = off[c], o1 = off[c + 1];
                        for (int idx = o0; idx < o1; idx++) {
                            int mid = adj_id[idx];
                            uint8_t want = adj_v[idx];
                            if (want == ov) {
                                if (mcr[mid] == t && cov[mid] == 1) { dw += wgt[mid]; dn++; }
                            } else if (want == nv) {
                                if (mcr[mid] == t - 1 && cov[mid] == 0) { dw -= wgt[mid]; dn--; }
                            }
                        }
                        int is_tabu = (tabu[(r * K + c) * 3 + nv] > step) && (nu + dn > 0);
                        if (is_tabu && best_r >= 0) continue;
                        long long sc = dw;
                        if (sc < best_score) { best_score = sc; best_r = r; best_c = c; best_nv = nv; n_ties = 1; }
                        else if (sc == best_score) {
                            n_ties++;
                            if ((int)(xrand(&rng) % n_ties) == 0) { best_r = r; best_c = c; best_nv = nv; }
                        }
                    }

                    if (best_r < 0) {
                        /* No row at distance 1 -> pick row with MAX match on uid and fix 1 mismatched col! */
                        int max_m = -1;
                        for (int r = 0; r < next_R; r++) {
                            int m = mc[(size_t)r * nm + uid];
                            if (m > max_m) { max_m = m; best_r = r; }
                        }
                        const uint8_t *row = cap + (size_t)best_r * K;
                        for (int j = 0; j < t; j++) {
                            if (row[um.c[j]] != um.v[j]) { best_c = um.c[j]; best_nv = um.v[j]; break; }
                        }
                    }

                    /* Apply (best_r, best_c -> best_nv) */
                    uint8_t *row = cap + (size_t)best_r * K;
                    uint8_t *mcr = mc + (size_t)best_r * nm;
                    int ov = row[best_c];
                    row[best_c] = (uint8_t)best_nv;
                    tabu[(best_r * K + best_c) * 3 + ov] = step + tenure;

                    int o0 = off[best_c], o1 = off[best_c + 1];
                    for (int idx = o0; idx < o1; idx++) {
                        int mid = adj_id[idx];
                        uint8_t want = adj_v[idx];
                        if (want == ov) {
                            if (mcr[mid] == t) {
                                if (--cov[mid] == 0) { upos[mid] = nu; ulist[nu++] = mid; }
                            }
                            mcr[mid]--;
                        } else if (want == best_nv) {
                            mcr[mid]++;
                            if (mcr[mid] == t) {
                                if (cov[mid]++ == 0) {
                                    int p = upos[mid]; int last = ulist[--nu];
                                    ulist[p] = last; upos[last] = p; upos[mid] = -1;
                                }
                            }
                        }
                    }

                    /* PAWS clause weighting on stalled uncovered tuples! */
                    if ((step & 63) == 0 && nu > 0) {
                        for (int i = 0; i < nu; i++) wgt[ulist[i]]++;
                    }
                }

                if (nu == 0) {
                    #pragma omp critical
                    {
                        if (!solved) {
                            solved = 1;
                            memcpy(sol_cap, cap, (size_t)next_R * K);
                        }
                    }
                }
            }
            free(cap); free(mc); free(cov); free(ulist); free(upos); free(wgt); free(tabu);
        }

        if (solved) {
            cur_R = next_R;
            memcpy(best_cap, sol_cap, (size_t)cur_R * K);
            save_ca_json(out_path, N_core, all_rows, cur_R, best_cap, K);
            printf("  *** [%3lds] COMPRESSED -> N = %d (%d core + %d cap)! (dropped uniq=%d) -> %s ***\n",
                   (long)(time(NULL) - t0), N_core + cur_R, N_core, cur_R, drop_u, out_path);
            fflush(stdout);
        } else {
            printf("  [%3lds] Stopped at N = %d (%d core + %d cap)\n", (long)(time(NULL)-t0), N_core + cur_R, N_core, cur_R);
            free(seed_cap); free(sol_cap);
            break;
        }
        free(seed_cap); free(sol_cap);
    }

    printf("FINAL JOINT-CAP: N = %d (%d core + %d cap) saved to %s\n", N_core + cur_R, N_core, cur_R, out_path);
    return 0;
}
