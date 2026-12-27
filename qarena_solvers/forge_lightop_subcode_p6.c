/* AXIOM-FORGE Bare-Metal AVX2 Dumer p=4 (2+2) + p=6 (3+3) Algebraic Subcode Cracker
 * for QArena `lightop/c10-9216` disconnected APM subcodes (n <= 2304, m <= 1152)!
 * Build: gcc -O3 -march=native -fopenmp forge_lightop_subcode_p6.c -o forge_lightop_subcode_p6
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
#include <immintrin.h>

#define MAX_N 2400
#define MAX_M 1200
#define MW 20        /* 20 * 64 = 1280 >= MAX_M */
#define LBITS 18
#define HSIZE (1 << LBITS)
#define HMASK (HSIZE - 1)

static int N, M;
static int orig_q[MAX_N];
static int check_deg[MAX_M];
static int check_v[MAX_M][16];

static int best_wt = 24;
static char out_path[512];

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

typedef struct {
    uint32_t key;
    uint16_t a, b, c;
} Entry;

static void report_hit(const uint64_t *cw_r, int r_dim, const int *piv_col,
                       const int *info_cols, int n_sel, const int *sel_idx, int wt) {
    #pragma omp critical
    {
        if (wt < best_wt && wt > 0) {
            best_wt = wt;
            int supp[128], ns = 0;
            for (int i = 0; i < n_sel; i++) supp[ns++] = orig_q[info_cols[sel_idx[i]]];
            for (int row = 0; row < r_dim; row++) {
                if ((cw_r[row >> 6] >> (row & 63)) & 1ULL) {
                    if (ns < 128) supp[ns++] = orig_q[piv_col[row]];
                }
            }
            /* sort supp */
            for (int i = 0; i < ns; i++)
                for (int j = i + 1; j < ns; j++)
                    if (supp[j] < supp[i]) { int t = supp[i]; supp[i] = supp[j]; supp[j] = t; }
            printf("  >>> [HIT wt=%d] qubits:", wt);
            for (int i = 0; i < ns; i++) printf(" %d", supp[i]);
            printf("\n");
            fflush(stdout);
            if (out_path[0]) {
                FILE *fo = fopen(out_path, "a");
                if (fo) {
                    fprintf(fo, "%d", wt);
                    for (int i = 0; i < ns; i++) fprintf(fo, " %d", supp[i]);
                    fprintf(fo, "\n");
                    fclose(fo);
                }
            }
        }
    }
}

static inline int popcnt_xor2(const uint64_t *a, const uint64_t *b, int nw, int lim) {
    int w = 0;
    for (int i = 0; i < nw; i++) {
        w += __builtin_popcountll(a[i] ^ b[i]);
        if (w >= lim) return w;
    }
    return w;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        printf("Usage: %s subcode.txt out_hits.txt threads time_s [init_best]\n", argv[0]);
        return 1;
    }
    strncpy(out_path, argv[2], sizeof(out_path) - 1);
    int nthreads = atoi(argv[3]);
    double time_lim = atof(argv[4]);
    if (argc >= 6) best_wt = atoi(argv[5]);

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open subcode"); return 1; }
    if (fscanf(f, "%d %d", &N, &M) != 2) return 1;
    for (int i = 0; i < N; i++) if (fscanf(f, "%d", &orig_q[i]) != 1) return 1;
    for (int r = 0; r < M; r++) {
        if (fscanf(f, "%d", &check_deg[r]) != 1) return 1;
        for (int j = 0; j < check_deg[r]; j++) if (fscanf(f, "%d", &check_v[r][j]) != 1) return 1;
    }
    fclose(f);
    printf("=== Subcode %s: N=%d M=%d (threads=%d time=%.0fs init_best=%d) ===\n",
           argv[1], N, M, nthreads, time_lim, best_wt);
    fflush(stdout);

    double t0 = omp_get_wtime();
    uint64_t total_iters = 0;

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL) ^ (uint64_t)(t0 * 1e6);

        int perm[MAX_N], inv_p[MAX_N];
        /* Row-major bitmatrix for RREF: M rows x NW_N words */
        int nw_n = (N + 63) / 64;
        uint64_t *Hmat = (uint64_t *)aligned_alloc(32, (size_t)M * 40 * sizeof(uint64_t));
        /* Column-major A matrix: k_info cols x MW words (only remaining r - LBITS rows? Keep all r rows!) */
        uint64_t *Acol = (uint64_t *)aligned_alloc(32, (size_t)MAX_N * MW * sizeof(uint64_t));
        uint32_t *Akey = (uint32_t *)malloc(MAX_N * sizeof(uint32_t));
        int piv_col[MAX_M], info_cols[MAX_N];
        uint8_t is_piv[MAX_N];

        /* Hash table for Dumer p=4 and p=6 */
        int *head = (int *)malloc(HSIZE * sizeof(int));
        int max_ent = 65536;
        Entry *ents = (Entry *)malloc(max_ent * sizeof(Entry));
        int *nxt = (int *)malloc(max_ent * sizeof(int));
        uint64_t *Lvec = (uint64_t *)aligned_alloc(32, (size_t)max_ent * MW * sizeof(uint64_t));

        uint64_t my_iters = 0;
        while (omp_get_wtime() - t0 < time_lim) {
            /* 1. Random column permutation */
            for (int i = 0; i < N; i++) perm[i] = i;
            for (int i = N - 1; i > 0; i--) {
                int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            }
            for (int i = 0; i < N; i++) inv_p[perm[i]] = i;

            /* Build permuted Hmat */
            memset(Hmat, 0, (size_t)M * 40 * sizeof(uint64_t));
            for (int r = 0; r < M; r++) {
                uint64_t *row = Hmat + (size_t)r * 40;
                for (int j = 0; j < check_deg[r]; j++) {
                    int c = inv_p[check_v[r][j]];
                    row[c >> 6] |= (1ULL << (c & 63));
                }
            }

            /* 2. Fast RREF (left-to-right pivots) */
            memset(is_piv, 0, N);
            int rank = 0;
            for (int c = 0; c < N && rank < M; c++) {
                int cw = c >> 6; uint64_t cm = 1ULL << (c & 63);
                int pr = -1;
                for (int r = rank; r < M; r++) {
                    if (Hmat[(size_t)r * 40 + cw] & cm) { pr = r; break; }
                }
                if (pr < 0) continue;
                if (pr != rank) {
                    uint64_t *r1 = Hmat + (size_t)rank * 40;
                    uint64_t *r2 = Hmat + (size_t)pr * 40;
                    for (int w = 0; w < nw_n; w++) { uint64_t t = r1[w]; r1[w] = r2[w]; r2[w] = t; }
                }
                uint64_t *rp = Hmat + (size_t)rank * 40;
                for (int r = 0; r < M; r++) {
                    if (r != rank && (Hmat[(size_t)r * 40 + cw] & cm)) {
                        uint64_t *rr = Hmat + (size_t)r * 40;
                        for (int w = cw; w < nw_n; w++) rr[w] ^= rp[w];
                    }
                }
                piv_col[rank] = perm[c];
                is_piv[c] = 1;
                rank++;
            }

            int k_info = 0;
            for (int c = 0; c < N; c++) if (!is_piv[c]) info_cols[k_info++] = perm[c];
            int nw_r = (rank + 63) / 64;

            /* Extract info columns in transposed form Acol[j][0..nw_r-1] and LBITS key */
            /* Pick LBITS from rows 0..LBITS-1! */
            int k_c_idx[MAX_N], ki = 0;
            for (int c = 0; c < N; c++) if (!is_piv[c]) k_c_idx[ki++] = c;

            for (int j = 0; j < k_info; j++) {
                uint64_t *col = Acol + (size_t)j * MW;
                memset(col, 0, nw_r * sizeof(uint64_t));
                int c = k_c_idx[j];
                int cw = c >> 6; uint64_t cm = 1ULL << (c & 63);
                for (int r = 0; r < rank; r++) {
                    if (Hmat[(size_t)r * 40 + cw] & cm) col[r >> 6] |= (1ULL << (r & 63));
                }
                Akey[j] = (uint32_t)(col[0] & HMASK);
                /* Check weight-1 info vector immediately! */
                int w = 1;
                for (int wi = 0; wi < nw_r; wi++) w += __builtin_popcountll(col[wi]);
                if (w < best_wt) {
                    int s[1] = {j};
                    report_hit(col, rank, piv_col, info_cols, 1, s, w);
                }
            }

            /* 3. Exact Dumer p=4 (2+2) MITM on up to 512 info cols (256 L + 256 R -> 32,640 each -> 1.06B combos!) */
            int k4 = k_info < 512 ? k_info : 512;
            int kL4 = k4 / 2, kR4 = k4 - kL4;
            memset(head, -1, HSIZE * sizeof(int));
            int nent = 0;
            for (int a = 0; a < kL4; a++) {
                const uint64_t *ca = Acol + (size_t)a * MW;
                uint32_t ka = Akey[a];
                for (int b = a + 1; b < kL4; b++) {
                    const uint64_t *cb = Acol + (size_t)b * MW;
                    uint32_t key = ka ^ Akey[b];
                    uint64_t *lv = Lvec + (size_t)nent * MW;
                    int w = 2;
                    for (int wi = 0; wi < nw_r; wi++) {
                        uint64_t v = ca[wi] ^ cb[wi];
                        lv[wi] = v;
                        w += __builtin_popcountll(v);
                    }
                    if (w < best_wt) {
                        int s[2] = {a, b};
                        report_hit(lv, rank, piv_col, info_cols, 2, s, w);
                    }
                    ents[nent] = (Entry){key, (uint16_t)a, (uint16_t)b, 0};
                    nxt[nent] = head[key];
                    head[key] = nent++;
                }
            }
            int lim4 = best_wt - 4;
            for (int c = kL4; c < k4; c++) {
                const uint64_t *cc = Acol + (size_t)c * MW;
                uint32_t kc = Akey[c];
                for (int d = c + 1; d < k4; d++) {
                    const uint64_t *cd = Acol + (size_t)d * MW;
                    uint32_t key = kc ^ Akey[d];
                    int h = head[key];
                    if (h < 0) continue;
                    uint64_t rv[MW];
                    for (int wi = 0; wi < nw_r; wi++) rv[wi] = cc[wi] ^ cd[wi];
                    for (; h >= 0; h = nxt[h]) {
                        int wr = popcnt_xor2(rv, Lvec + (size_t)h * MW, nw_r, lim4);
                        if (wr < lim4) {
                            uint64_t comb[MW];
                            const uint64_t *lv = Lvec + (size_t)h * MW;
                            for (int wi = 0; wi < nw_r; wi++) comb[wi] = rv[wi] ^ lv[wi];
                            int s[4] = {ents[h].a, ents[h].b, c, d};
                            report_hit(comb, rank, piv_col, info_cols, 4, s, wr + 4);
                            lim4 = best_wt - 4;
                        }
                    }
                }
            }

            /* 4. Exact Dumer p=6 (3+3) MITM on up to 128 info cols (64 L + 64 R -> 41,664 each -> 1.73B combos!) */
            int k6 = k_info < 128 ? k_info : 128;
            int kL6 = k6 / 2;
            if (kL6 >= 3 && (k6 - kL6) >= 3) {
                memset(head, -1, HSIZE * sizeof(int));
                nent = 0;
                for (int a = 0; a < kL6; a++) {
                    const uint64_t *ca = Acol + (size_t)a * MW;
                    uint32_t ka = Akey[a];
                    for (int b = a + 1; b < kL6; b++) {
                        uint64_t ab[MW];
                        const uint64_t *cb = Acol + (size_t)b * MW;
                        for (int wi = 0; wi < nw_r; wi++) ab[wi] = ca[wi] ^ cb[wi];
                        uint32_t kab = ka ^ Akey[b];
                        for (int c = b + 1; c < kL6; c++) {
                            const uint64_t *cc = Acol + (size_t)c * MW;
                            uint32_t key = kab ^ Akey[c];
                            uint64_t *lv = Lvec + (size_t)nent * MW;
                            int w = 3;
                            for (int wi = 0; wi < nw_r; wi++) {
                                uint64_t v = ab[wi] ^ cc[wi];
                                lv[wi] = v;
                                w += __builtin_popcountll(v);
                            }
                            if (w < best_wt) {
                                int s[3] = {a, b, c};
                                report_hit(lv, rank, piv_col, info_cols, 3, s, w);
                            }
                            ents[nent] = (Entry){key, (uint16_t)a, (uint16_t)b, (uint16_t)c};
                            nxt[nent] = head[key];
                            head[key] = nent++;
                        }
                    }
                }
                int lim6 = best_wt - 6;
                for (int d = kL6; d < k6; d++) {
                    const uint64_t *cd = Acol + (size_t)d * MW;
                    uint32_t kd = Akey[d];
                    for (int e = d + 1; e < k6; e++) {
                        uint64_t de[MW];
                        const uint64_t *ce = Acol + (size_t)e * MW;
                        for (int wi = 0; wi < nw_r; wi++) de[wi] = cd[wi] ^ ce[wi];
                        uint32_t kde = kd ^ Akey[e];
                        for (int g = e + 1; g < k6; g++) {
                            uint32_t key = kde ^ Akey[g];
                            int h = head[key];
                            if (h < 0) continue;
                            const uint64_t *cg = Acol + (size_t)g * MW;
                            uint64_t rv[MW];
                            for (int wi = 0; wi < nw_r; wi++) rv[wi] = de[wi] ^ cg[wi];
                            for (; h >= 0; h = nxt[h]) {
                                int wr = popcnt_xor2(rv, Lvec + (size_t)h * MW, nw_r, lim6);
                                if (wr < lim6) {
                                    uint64_t comb[MW];
                                    const uint64_t *lv = Lvec + (size_t)h * MW;
                                    for (int wi = 0; wi < nw_r; wi++) comb[wi] = rv[wi] ^ lv[wi];
                                    int s[6] = {ents[h].a, ents[h].b, ents[h].c, d, e, g};
                                    report_hit(comb, rank, piv_col, info_cols, 6, s, wr + 6);
                                    lim6 = best_wt - 6;
                                }
                            }
                        }
                    }
                }
            }
            my_iters++;
        }
        #pragma omp atomic
        total_iters += my_iters;

        free(Hmat); free(Acol); free(Akey); free(head); free(ents); free(nxt); free(Lvec);
    }
    double dt = omp_get_wtime() - t0;
    printf("DONE %s: iters=%lu (%.1f iters/s) best_wt=%d\n", argv[1], (unsigned long)total_iters, total_iters / dt, best_wt);
    return 0;
}
