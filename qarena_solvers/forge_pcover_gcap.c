/*
 * AXIOM-FORGE Blazing-Fast Exact Residual Greedy Capper (`forge_pcover_gcap.c`)
 * Takes any near-complete CA JSON (e.g. from CPHF), extracts exact uncovered t-tuples (t=3 or 4),
 * and greedily adds minimum-count rows (max-gain column-by-column with restarts) until 0 misses remain!
 * Output is 100% valid and directly feedable to `forge_pcover_jointcap` for further joint compression!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_gcap.c -o forge_pcover_gcap
 * Usage:   ./forge_pcover_gcap <t:3|4> <K> <in.json> <out.json> [cands_per_row=32] [threads=4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

typedef struct { uint8_t c[4], v[4]; } Miss;

static inline uint64_t xr64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}

static int load_ca(const char *path, int K, uint8_t ***out) {
    FILE *f = fopen(path, "r"); if (!f) { perror("open"); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    buf[sz] = 0; fclose(f);
    int cap = 1024, N = 0;
    uint8_t **rows = malloc((size_t)cap * sizeof(uint8_t *));
    char *p = strstr(buf, "[");
    while ((p = strchr(p, '"')) != NULL) {
        p++; char *q = strchr(p, '"'); if (!q) break;
        if ((int)(q - p) == K) {
            if (N >= cap) { cap *= 2; rows = realloc(rows, (size_t)cap * sizeof(uint8_t *)); }
            rows[N] = malloc(K);
            for (int c = 0; c < K; c++) rows[N][c] = (p[c]=='X') ? 0 : (p[c]=='Y' ? 1 : 2);
            N++;
        }
        p = q + 1;
    }
    free(buf); *out = rows; return N;
}

static void save_ca(const char *path, int N, uint8_t **rows, int K) {
    static const char sym[3] = {'X','Y','Z'};
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"settings\":[");
    for (int r = 0; r < N; r++) {
        if (r) fputc(',', f);
        fputc('"', f);
        for (int c = 0; c < K; c++) fputc(sym[rows[r][c]], f);
        fputc('"', f);
    }
    fprintf(f, "]}\n"); fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "Usage: %s <t:3|4> <K> <in.json> <out.json> [cands=32] [threads=4]\n", argv[0]); return 1; }
    int t = atoi(argv[1]), K = atoi(argv[2]);
    const char *in_p = argv[3], *out_p = argv[4];
    int cands = (argc > 5) ? atoi(argv[5]) : 32;
    int n_thr = (argc > 6) ? atoi(argv[6]) : 4;
    omp_set_num_threads(n_thr);

    uint8_t **rows;
    int N_core = load_ca(in_p, K, &rows);
    int cap_m = 65536, nm = 0;
    Miss *miss = malloc((size_t)cap_m * sizeof(Miss));

    /* Bitset-accelerated residual extraction (64 rows per word!) */
    int W = (N_core + 63) / 64;
    uint64_t *bm = calloc((size_t)K * 3 * W, sizeof(uint64_t));
    for (int r = 0; r < N_core; r++)
        for (int c = 0; c < K; c++)
            bm[((size_t)c * 3 + rows[r][c]) * W + (r >> 6)] |= (1ULL << (r & 63));

    if (t == 3) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < K; a++) {
            Miss loc[4096]; int nl = 0;
            for (int b = a + 1; b < K; b++) {
                uint64_t ab[9][16];
                for (int va = 0; va < 3; va++)
                    for (int vb = 0; vb < 3; vb++)
                        for (int w = 0; w < W; w++)
                            ab[va*3+vb][w] = bm[((size_t)a*3+va)*W+w] & bm[((size_t)b*3+vb)*W+w];
                for (int c = b + 1; c < K; c++) {
                    for (int va = 0; va < 3; va++)
                        for (int vb = 0; vb < 3; vb++) {
                            const uint64_t *pab = ab[va*3+vb];
                            for (int vc = 0; vc < 3; vc++) {
                                const uint64_t *pc = &bm[((size_t)c*3+vc)*W];
                                int hit = 0;
                                for (int w = 0; w < W; w++) if (pab[w] & pc[w]) { hit = 1; break; }
                                if (!hit) {
                                    loc[nl++] = (Miss){{(uint8_t)a,(uint8_t)b,(uint8_t)c,0},{(uint8_t)va,(uint8_t)vb,(uint8_t)vc,0}};
                                    if (nl == 4096) {
                                        #pragma omp critical
                                        {
                                            while (nm + nl > cap_m) { cap_m *= 2; miss = realloc(miss, (size_t)cap_m * sizeof(Miss)); }
                                            memcpy(miss + nm, loc, (size_t)nl * sizeof(Miss)); nm += nl;
                                        }
                                        nl = 0;
                                    }
                                }
                            }
                        }
                }
            }
            if (nl) {
                #pragma omp critical
                {
                    while (nm + nl > cap_m) { cap_m *= 2; miss = realloc(miss, (size_t)cap_m * sizeof(Miss)); }
                    memcpy(miss + nm, loc, (size_t)nl * sizeof(Miss)); nm += nl;
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < K; a++) {
            Miss loc[4096]; int nl = 0;
            for (int b = a + 1; b < K; b++) {
                uint64_t ab[9][16];
                for (int va = 0; va < 3; va++)
                    for (int vb = 0; vb < 3; vb++)
                        for (int w = 0; w < W; w++)
                            ab[va*3+vb][w] = bm[((size_t)a*3+va)*W+w] & bm[((size_t)b*3+vb)*W+w];
                for (int c = b + 1; c < K; c++) {
                    uint64_t abc[27][16];
                    for (int abv = 0; abv < 9; abv++)
                        for (int vc = 0; vc < 3; vc++)
                            for (int w = 0; w < W; w++)
                                abc[abv*3+vc][w] = ab[abv][w] & bm[((size_t)c*3+vc)*W+w];
                    for (int d = c + 1; d < K; d++) {
                        for (int abcv = 0; abcv < 27; abcv++) {
                            const uint64_t *pabc = abc[abcv];
                            for (int vd = 0; vd < 3; vd++) {
                                const uint64_t *pd = &bm[((size_t)d*3+vd)*W];
                                int hit = 0;
                                for (int w = 0; w < W; w++) if (pabc[w] & pd[w]) { hit = 1; break; }
                                if (!hit) {
                                    loc[nl++] = (Miss){{(uint8_t)a,(uint8_t)b,(uint8_t)c,(uint8_t)d},
                                                       {(uint8_t)(abcv/9),(uint8_t)((abcv/3)%3),(uint8_t)(abcv%3),(uint8_t)vd}};
                                    if (nl == 4096) {
                                        #pragma omp critical
                                        {
                                            while (nm + nl > cap_m) { cap_m *= 2; miss = realloc(miss, (size_t)cap_m * sizeof(Miss)); }
                                            memcpy(miss + nm, loc, (size_t)nl * sizeof(Miss)); nm += nl;
                                        }
                                        nl = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (nl) {
                #pragma omp critical
                {
                    while (nm + nl > cap_m) { cap_m *= 2; miss = realloc(miss, (size_t)cap_m * sizeof(Miss)); }
                    memcpy(miss + nm, loc, (size_t)nl * sizeof(Miss)); nm += nl;
                }
            }
        }
    }
    free(bm);
    printf("Core N=%d (t=%d, K=%d): exact residual misses = %d\n", N_core, t, K, nm);
    fflush(stdout);

    int N = N_core;
    int rows_cap = N_core + 256;
    rows = realloc(rows, (size_t)rows_cap * sizeof(uint8_t *));
    uint8_t *alive = malloc((size_t)nm + 1);
    memset(alive, 1, (size_t)nm);
    int rem = nm;

    /* Build column adjacency to misses */
    int *deg = calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) for (int j = 0; j < t; j++) deg[miss[i].c[j]]++;
    int *off = calloc(K + 1, sizeof(int));
    for (int c = 0; c < K; c++) off[c + 1] = off[c] + deg[c];
    int *adj_id = malloc((size_t)off[K] * sizeof(int));
    uint8_t *adj_v = malloc((size_t)off[K]);
    int *cur = calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++)
        for (int j = 0; j < t; j++) {
            int c = miss[i].c[j];
            int idx = off[c] + cur[c]++;
            adj_id[idx] = i; adj_v[idx] = miss[i].v[j];
        }
    free(deg); free(cur);

    /* Iterative Max-Coverage Row Builder (density + coordinate ascent!) */
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    while (rem > 0) {
        uint8_t best_row[256];
        int best_cov = -1;
        uint8_t *mc = malloc((size_t)nm + 1);
        for (int ci = 0; ci < cands; ci++) {
            uint8_t row[256];
            /* Seed with an alive miss! */
            int pick = (int)(xr64(&rng) % (uint64_t)rem);
            int seed_m = 0;
            for (int i = 0; i < nm; i++) if (alive[i]) { if (pick-- == 0) { seed_m = i; break; } }
            for (int c = 0; c < K; c++) row[c] = (uint8_t)(xr64(&rng) % 3);
            for (int j = 0; j < t; j++) row[miss[seed_m].c[j]] = miss[seed_m].v[j];

            /* Coordinate ascent with exact potential: weight(match=t)=1000, match=t-1=30, match=t-2=3! */
            static const int pw[5] = {0, 1, 8, 64, 512};
            for (int i = 0; i < nm; i++) {
                if (!alive[i]) continue;
                int m = 0;
                for (int j = 0; j < t; j++) m += (row[miss[i].c[j]] == miss[i].v[j]);
                mc[i] = (uint8_t)m;
            }
            for (int pass = 0; pass < 4; pass++) {
                int chg = 0;
                int ord[256]; for (int c = 0; c < K; c++) ord[c] = c;
                for (int c = K - 1; c > 0; c--) { int j = (int)(xr64(&rng) % (c + 1)); int tmp = ord[c]; ord[c] = ord[j]; ord[j] = tmp; }
                for (int oi = 0; oi < K; oi++) {
                    int c = ord[oi], ov = row[c];
                    int sc[3] = {0, 0, 0};
                    for (int idx = off[c]; idx < off[c + 1]; idx++) {
                        int mid = adj_id[idx];
                        if (!alive[mid]) continue;
                        int base_m = mc[mid] - (adj_v[idx] == ov);
                        int w0 = pw[base_m], w1 = pw[base_m + 1];
                        sc[adj_v[idx]] += (w1 - w0);
                    }
                    int bv = ov, bsc = sc[ov];
                    for (int v = 0; v < 3; v++) if (sc[v] > bsc) { bsc = sc[v]; bv = v; }
                    if (bv != ov) {
                        for (int idx = off[c]; idx < off[c + 1]; idx++) {
                            int mid = adj_id[idx];
                            if (!alive[mid]) continue;
                            if (adj_v[idx] == ov) mc[mid]--;
                            else if (adj_v[idx] == bv) mc[mid]++;
                        }
                        row[c] = (uint8_t)bv;
                        chg = 1;
                    }
                }
                if (!chg) break;
            }
            int cov = 0;
            for (int i = 0; i < nm; i++) if (alive[i] && mc[i] == t) cov++;
            if (cov > best_cov) { best_cov = cov; memcpy(best_row, row, K); }
        }
        free(mc);
        /* Add best_row and retire covered misses! */
        if (N >= rows_cap) { rows_cap *= 2; rows = realloc(rows, (size_t)rows_cap * sizeof(uint8_t *)); }
        rows[N] = malloc(K);
        memcpy(rows[N], best_row, K);
        N++;
        for (int i = 0; i < nm; i++) {
            if (!alive[i]) continue;
            int ok = 1;
            for (int j = 0; j < t; j++) if (best_row[miss[i].c[j]] != miss[i].v[j]) { ok = 0; break; }
            if (ok) { alive[i] = 0; rem--; }
        }
    }
    save_ca(out_p, N, rows, K);
    printf("GCAP DONE: %d core + %d cap = %d TOTAL rows -> %s\n", N_core, N - N_core, N, out_p);
    return 0;
}
