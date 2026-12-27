/*
 * AXIOM-FORGE Bare-Metal L2/L3-Cache CPHF (Covering Perfect Hash Family) Crusher
 * (`forge_pcover_cphf.c`) — Exact Sherwood-Martirosyan-Colbourn Algebraic Engine for t=3 & t=4, v=3!
 *
 * Algebraic Breakthrough:
 *   Instead of searching N * K ternary entries directly (60,300 vars on pc4-n100!),
 *   search a TINY n x K CPHF matrix H over GF(3)^t (only 7 * 100 = 700 vars on pc4-n100!):
 *   - Mode 0 (Affine, h_0 = 1):
 *       t=3: 9 symbols -> N = 3 + 24*n rows! (n=3 -> 75 on pc3-n40/n50! n=4 -> 99 on pc3-n127!)
 *       t=4: 27 symbols -> N = 3 + 78*n rows! (n=6 -> 471! n=7 -> 549 vs grayarealabs 603!)
 *   - Mode 1 (Projective PG(t-1, 3)):
 *       t=3: 13 symbols -> N = 1 + 26*n rows! (n=2 -> 53 on pc3-n20! n=3 -> 79 on pc3-n40/50! n=4 -> 105 on pc3-n127!)
 *       t=4: 40 symbols -> N = 1 + 80*n rows! (n=6 -> 481! n=7 -> 561 vs grayarealabs 603!)
 *
 * Performance Architecture:
 *   - Precomputed 64-bit bitset indep_mask[a][b] (t=3) / indep_mask[a][b][c] (t=4) (512 KB, fits in L2 cache!)
 *   - Exact cov[tid] byte array (333 KB for pc3-n127; 3.92 MB for pc4-n100 — fits 100% in L3 cache!)
 *   - Skip 95% of tuples via `if (cov[tid] >= 2) continue;`!
 *   - Evaluate ALL S candidate symbols for (r, c) simultaneously!
 *   - Focused Uncovered-Tuple WalkSAT + Metropolis SA + Tabu + PAWS!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_cphf.c -o forge_pcover_cphf -lm
 * Usage:   ./forge_pcover_cphf <t:3|4> <K> <n_rows> <mode:0=aff,1=pg> <time_s> <out.json> [seed=1] [threads=1]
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
static inline double urand(uint64_t *s) {
    return (xr64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static int T_str, K_cols, N_h, MODE, NSYM;
static uint8_t sym_vec[40][4]; /* GF(3)^t vectors */

/* Independence bitsets:
   t=3: indep3[a][b] bit c is 1 iff det(a,b,c) != 0 mod 3
   t=4: indep4[a][b][c] bit d is 1 iff det(a,b,c,d) != 0 mod 3 */
static uint64_t indep3[16][16];
static uint64_t indep4[40][40][40];

static int det3_nz(const uint8_t *a, const uint8_t *b, const uint8_t *c) {
    int d = a[0]*(b[1]*c[2] - b[2]*c[1])
          - a[1]*(b[0]*c[2] - b[2]*c[0])
          + a[2]*(b[0]*c[1] - b[1]*c[0]);
    d %= 3;
    return d != 0;
}

static int det4_nz(const uint8_t *r0, const uint8_t *r1, const uint8_t *r2, const uint8_t *r3) {
    uint8_t m[4][4];
    for (int j = 0; j < 4; j++) { m[0][j]=r0[j]; m[1][j]=r1[j]; m[2][j]=r2[j]; m[3][j]=r3[j]; }
    /* Gaussian elimination mod 3 */
    for (int col = 0; col < 4; col++) {
        int piv = -1;
        for (int row = col; row < 4; row++) if (m[row][col] != 0) { piv = row; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            for (int j = col; j < 4; j++) { uint8_t t = m[col][j]; m[col][j] = m[piv][j]; m[piv][j] = t; }
        }
        int inv = m[col][col]; /* in GF(3), 1^-1=1, 2^-1=2! */
        for (int row = col + 1; row < 4; row++) {
            int f = (m[row][col] * inv) % 3;
            if (f) {
                for (int j = col; j < 4; j++) {
                    int v = m[row][j] - f * m[col][j];
                    v %= 3; if (v < 0) v += 3;
                    m[row][j] = (uint8_t)v;
                }
            }
        }
    }
    return 1;
}

static void init_symbols(void) {
    NSYM = 0;
    if (T_str == 3) {
        if (MODE == 0) {
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    sym_vec[NSYM][0] = 1; sym_vec[NSYM][1] = a; sym_vec[NSYM][2] = b; sym_vec[NSYM][3] = 0;
                    NSYM++;
                }
        } else {
            /* PG(2, 3): first nonzero entry is 1 */
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int c = 0; c < 3; c++) {
                        int first = a ? a : (b ? b : c);
                        if (first == 1) {
                            sym_vec[NSYM][0] = a; sym_vec[NSYM][1] = b; sym_vec[NSYM][2] = c; sym_vec[NSYM][3] = 0;
                            NSYM++;
                        }
                    }
        }
        for (int a = 0; a < NSYM; a++)
            for (int b = 0; b < NSYM; b++) {
                uint64_t mask = 0;
                for (int c = 0; c < NSYM; c++)
                    if (det3_nz(sym_vec[a], sym_vec[b], sym_vec[c])) mask |= (1ULL << c);
                indep3[a][b] = mask;
            }
    } else {
        if (MODE == 0) {
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int c = 0; c < 3; c++) {
                        sym_vec[NSYM][0] = 1; sym_vec[NSYM][1] = a; sym_vec[NSYM][2] = b; sym_vec[NSYM][3] = c;
                        NSYM++;
                    }
        } else {
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int c = 0; c < 3; c++)
                        for (int d = 0; d < 3; d++) {
                            int first = a ? a : (b ? b : (c ? c : d));
                            if (first == 1) {
                                sym_vec[NSYM][0]=a; sym_vec[NSYM][1]=b; sym_vec[NSYM][2]=c; sym_vec[NSYM][3]=d;
                                NSYM++;
                            }
                        }
        }
        for (int a = 0; a < NSYM; a++)
            for (int b = 0; b < NSYM; b++)
                for (int c = 0; c < NSYM; c++) {
                    uint64_t mask = 0;
                    for (int d = 0; d < NSYM; d++)
                        if (det4_nz(sym_vec[a], sym_vec[b], sym_vec[c], sym_vec[d])) mask |= (1ULL << d);
                    indep4[a][b][c] = mask;
                }
    }
}

/* Tuple indexing tables */
static int NT;
static uint8_t (*t_cols)[4];
/* Fast offset tables:
   t=3: pair_off[i][j] -> tid of (i, j, k) is pair_off[i][j] + (k - j - 1)
   t=4: tri_off[i][j][k] -> tid of (i, j, k, l) is tri_off[i][j][k] + (l - k - 1) */
static int pair_off[140][140];
static int *tri_off; /* [K*K*K] for t=4 */

static void init_tuples(void) {
    if (T_str == 3) {
        NT = K_cols * (K_cols - 1) * (K_cols - 2) / 6;
        t_cols = malloc((size_t)NT * 4);
        int tid = 0;
        for (int i = 0; i < K_cols; i++)
            for (int j = i + 1; j < K_cols; j++) {
                pair_off[i][j] = tid;
                for (int k = j + 1; k < K_cols; k++) {
                    t_cols[tid][0] = i; t_cols[tid][1] = j; t_cols[tid][2] = k; t_cols[tid][3] = 0;
                    tid++;
                }
            }
    } else {
        NT = (int)((long long)K_cols * (K_cols - 1) * (K_cols - 2) * (K_cols - 3) / 24);
        t_cols = malloc((size_t)NT * 4);
        tri_off = (int *)malloc((size_t)K_cols * K_cols * K_cols * sizeof(int));
        int tid = 0;
        for (int i = 0; i < K_cols; i++)
            for (int j = i + 1; j < K_cols; j++)
                for (int k = j + 1; k < K_cols; k++) {
                    tri_off[(i * K_cols + j) * K_cols + k] = tid;
                    for (int l = k + 1; l < K_cols; l++) {
                        t_cols[tid][0]=i; t_cols[tid][1]=j; t_cols[tid][2]=k; t_cols[tid][3]=l;
                        tid++;
                    }
                }
    }
}

static void save_ca_json(const char *path, const uint8_t *H) {
    static const char ch[3] = {'X', 'Y', 'Z'};
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"settings\":[");
    int first = 1;
    char buf[256]; buf[K_cols] = 0;

    if (MODE == 0) {
        /* 3 shared constant rows */
        for (int s = 0; s < 3; s++) {
            for (int c = 0; c < K_cols; c++) buf[c] = ch[s];
            fprintf(f, "%s\"%s\"", first ? "" : ",", buf); first = 0;
        }
        /* For each CPHF row, expand all x in GF(3)^t with (x_1..x_{t-1}) != 0 */
        int pow_t = (T_str == 3) ? 27 : 81;
        for (int r = 0; r < N_h; r++) {
            const uint8_t *row = H + r * K_cols;
            for (int xi = 0; xi < pow_t; xi++) {
                int x[4];
                int tmp = xi;
                for (int d = 0; d < T_str; d++) { x[d] = tmp % 3; tmp /= 3; }
                int nz = 0;
                for (int d = 1; d < T_str; d++) if (x[d]) nz = 1;
                if (!nz) continue;
                for (int c = 0; c < K_cols; c++) {
                    const uint8_t *v = sym_vec[row[c]];
                    int dot = 0;
                    for (int d = 0; d < T_str; d++) dot += x[d] * v[d];
                    buf[c] = ch[dot % 3];
                }
                fprintf(f, "%s\"%s\"", first ? "" : ",", buf); first = 0;
            }
        }
    } else {
        /* 1 shared all-X row (x=0) */
        for (int c = 0; c < K_cols; c++) buf[c] = 'X';
        fprintf(f, "\"%s\"", buf); first = 0;
        int pow_t = (T_str == 3) ? 27 : 81;
        for (int r = 0; r < N_h; r++) {
            const uint8_t *row = H + r * K_cols;
            for (int xi = 1; xi < pow_t; xi++) {
                int x[4];
                int tmp = xi;
                for (int d = 0; d < T_str; d++) { x[d] = tmp % 3; tmp /= 3; }
                for (int c = 0; c < K_cols; c++) {
                    const uint8_t *v = sym_vec[row[c]];
                    int dot = 0;
                    for (int d = 0; d < T_str; d++) dot += x[d] * v[d];
                    buf[c] = ch[dot % 3];
                }
                fprintf(f, ",\"%s\"", buf);
            }
        }
    }
    fprintf(f, "]}\n");
    fclose(f);
}

typedef struct {
    uint8_t *H;
    uint8_t *cov;
    int *ulist;
    int *upos;
    int nu;
    uint64_t rng;
} Worker;

static inline void u_add(Worker *w, int tid) {
    w->upos[tid] = w->nu;
    w->ulist[w->nu++] = tid;
}
static inline void u_del(Worker *w, int tid) {
    int p = w->upos[tid];
    int last = w->ulist[--w->nu];
    w->ulist[p] = last;
    w->upos[last] = p;
    w->upos[tid] = -1;
}

static void rebuild_cov(Worker *w) {
    memset(w->cov, 0, (size_t)NT);
    for (int r = 0; r < N_h; r++) {
        const uint8_t *row = w->H + r * K_cols;
        if (T_str == 3) {
            int tid = 0;
            for (int i = 0; i < K_cols; i++) {
                int vi = row[i];
                for (int j = i + 1; j < K_cols; j++) {
                    uint64_t m = indep3[vi][row[j]];
                    for (int k = j + 1; k < K_cols; k++) {
                        w->cov[tid++] += (uint8_t)((m >> row[k]) & 1ULL);
                    }
                }
            }
        } else {
            int tid = 0;
            for (int i = 0; i < K_cols; i++) {
                int vi = row[i];
                for (int j = i + 1; j < K_cols; j++) {
                    int vj = row[j];
                    for (int k = j + 1; k < K_cols; k++) {
                        uint64_t m = indep4[vi][vj][row[k]];
                        for (int l = k + 1; l < K_cols; l++) {
                            w->cov[tid++] += (uint8_t)((m >> row[l]) & 1ULL);
                        }
                    }
                }
            }
        }
    }
    w->nu = 0;
    for (int tid = 0; tid < NT; tid++) {
        if (w->cov[tid] == 0) u_add(w, tid);
        else w->upos[tid] = -1;
    }
}

/* Compute exact delta[v] for ALL v in 0..NSYM-1 when changing H[r][c] from old_v -> v!
   Uses cov[tid] >= 2 fast-skip: ~95% of tuples skipped in 1 cycle! */
static void eval_cell_all(const Worker *w, int r, int c, int *delta) {
    const uint8_t *row = w->H + r * K_cols;
    const uint8_t *cov = w->cov;
    int old_v = row[c];
    int gain[40], loss[40];
    memset(gain, 0, sizeof(int) * NSYM);
    memset(loss, 0, sizeof(int) * NSYM);
    int n_old_crit = 0;

    if (T_str == 3) {
        /* 3 cases: c < j < k, i < c < k, i < j < c */
        for (int j = c + 1; j < K_cols; j++) {
            int vj = row[j], tid0 = pair_off[c][j];
            for (int k = j + 1; k < K_cols; k++) {
                uint8_t cv = cov[tid0 + (k - j - 1)];
                if (cv >= 2) continue;
                uint64_t m = indep3[vj][row[k]];
                if (cv == 0) {
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                } else if ((m >> old_v) & 1ULL) {
                    n_old_crit++;
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i], tid0 = pair_off[i][c];
            for (int k = c + 1; k < K_cols; k++) {
                uint8_t cv = cov[tid0 + (k - c - 1)];
                if (cv >= 2) continue;
                uint64_t m = indep3[vi][row[k]];
                if (cv == 0) {
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                } else if ((m >> old_v) & 1ULL) {
                    n_old_crit++;
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                uint8_t cv = cov[pair_off[i][j] + (c - j - 1)];
                if (cv >= 2) continue;
                uint64_t m = indep3[vi][row[j]];
                if (cv == 0) {
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                } else if ((m >> old_v) & 1ULL) {
                    n_old_crit++;
                    uint64_t x = m;
                    while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                }
            }
        }
    } else {
        /* t=4: 4 cases: (c,j,k,l), (i,c,k,l), (i,j,c,l), (i,j,k,c) */
        for (int j = c + 1; j < K_cols; j++) {
            int vj = row[j];
            for (int k = j + 1; k < K_cols; k++) {
                int vk = row[k];
                int tid0 = tri_off[(c * K_cols + j) * K_cols + k];
                for (int l = k + 1; l < K_cols; l++) {
                    uint8_t cv = cov[tid0 + (l - k - 1)];
                    if (cv >= 2) continue;
                    uint64_t m = indep4[vj][vk][row[l]];
                    if (cv == 0) {
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                    } else if ((m >> old_v) & 1ULL) {
                        n_old_crit++;
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int k = c + 1; k < K_cols; k++) {
                int vk = row[k];
                int tid0 = tri_off[(i * K_cols + c) * K_cols + k];
                for (int l = k + 1; l < K_cols; l++) {
                    uint8_t cv = cov[tid0 + (l - k - 1)];
                    if (cv >= 2) continue;
                    uint64_t m = indep4[vi][vk][row[l]];
                    if (cv == 0) {
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                    } else if ((m >> old_v) & 1ULL) {
                        n_old_crit++;
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                int vj = row[j];
                int tid0 = tri_off[(i * K_cols + j) * K_cols + c];
                for (int l = c + 1; l < K_cols; l++) {
                    uint8_t cv = cov[tid0 + (l - c - 1)];
                    if (cv >= 2) continue;
                    uint64_t m = indep4[vi][vj][row[l]];
                    if (cv == 0) {
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                    } else if ((m >> old_v) & 1ULL) {
                        n_old_crit++;
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                int vj = row[j];
                for (int k = j + 1; k < c; k++) {
                    uint8_t cv = cov[tri_off[(i * K_cols + j) * K_cols + k] + (c - k - 1)];
                    if (cv >= 2) continue;
                    uint64_t m = indep4[vi][vj][row[k]];
                    if (cv == 0) {
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); gain[b]++; x &= x - 1; }
                    } else if ((m >> old_v) & 1ULL) {
                        n_old_crit++;
                        uint64_t x = m;
                        while (x) { int b = __builtin_ctzll(x); loss[b]++; x &= x - 1; }
                    }
                }
            }
        }
    }
    /* For each v: delta[v] = (n_old_crit - loss[v]) - gain[v]!
       Wait: if a critical tuple had old_v ok and v ok, loss[v] increments so it is NOT lost (n_old_crit - loss[v] = 0)! */
    for (int v = 0; v < NSYM; v++) delta[v] = (n_old_crit - loss[v]) - gain[v];
    delta[old_v] = 0;
}

static void apply_cell(Worker *w, int r, int c, int new_v) {
    uint8_t *row = w->H + r * K_cols;
    int old_v = row[c];
    if (old_v == new_v) return;
    uint8_t *cov = w->cov;

    if (T_str == 3) {
        for (int j = c + 1; j < K_cols; j++) {
            int vj = row[j], tid0 = pair_off[c][j];
            for (int k = j + 1; k < K_cols; k++) {
                uint64_t m = indep3[vj][row[k]];
                int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                if (o != n) {
                    int tid = tid0 + (k - j - 1);
                    if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                    else   { if (cov[tid]++ == 0) u_del(w, tid); }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i], tid0 = pair_off[i][c];
            for (int k = c + 1; k < K_cols; k++) {
                uint64_t m = indep3[vi][row[k]];
                int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                if (o != n) {
                    int tid = tid0 + (k - c - 1);
                    if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                    else   { if (cov[tid]++ == 0) u_del(w, tid); }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                uint64_t m = indep3[vi][row[j]];
                int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                if (o != n) {
                    int tid = pair_off[i][j] + (c - j - 1);
                    if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                    else   { if (cov[tid]++ == 0) u_del(w, tid); }
                }
            }
        }
    } else {
        for (int j = c + 1; j < K_cols; j++) {
            int vj = row[j];
            for (int k = j + 1; k < K_cols; k++) {
                int vk = row[k], tid0 = tri_off[(c * K_cols + j) * K_cols + k];
                for (int l = k + 1; l < K_cols; l++) {
                    uint64_t m = indep4[vj][vk][row[l]];
                    int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                    if (o != n) {
                        int tid = tid0 + (l - k - 1);
                        if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                        else   { if (cov[tid]++ == 0) u_del(w, tid); }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int k = c + 1; k < K_cols; k++) {
                int vk = row[k], tid0 = tri_off[(i * K_cols + c) * K_cols + k];
                for (int l = k + 1; l < K_cols; l++) {
                    uint64_t m = indep4[vi][vk][row[l]];
                    int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                    if (o != n) {
                        int tid = tid0 + (l - k - 1);
                        if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                        else   { if (cov[tid]++ == 0) u_del(w, tid); }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                int vj = row[j], tid0 = tri_off[(i * K_cols + j) * K_cols + c];
                for (int l = c + 1; l < K_cols; l++) {
                    uint64_t m = indep4[vi][vj][row[l]];
                    int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                    if (o != n) {
                        int tid = tid0 + (l - c - 1);
                        if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                        else   { if (cov[tid]++ == 0) u_del(w, tid); }
                    }
                }
            }
        }
        for (int i = 0; i < c; i++) {
            int vi = row[i];
            for (int j = i + 1; j < c; j++) {
                int vj = row[j];
                for (int k = j + 1; k < c; k++) {
                    uint64_t m = indep4[vi][vj][row[k]];
                    int o = (int)((m >> old_v) & 1ULL), n = (int)((m >> new_v) & 1ULL);
                    if (o != n) {
                        int tid = tri_off[(i * K_cols + j) * K_cols + k] + (c - k - 1);
                        if (o) { if (--cov[tid] == 0) u_add(w, tid); }
                        else   { if (cov[tid]++ == 0) u_del(w, tid); }
                    }
                }
            }
        }
    }
    row[c] = (uint8_t)new_v;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <t:3|4> <K> <n_h> <mode:0=aff,1=pg> <time_s> <out.json> [seed=1] [threads=1]\n", argv[0]);
        return 1;
    }
    T_str = atoi(argv[1]);
    K_cols = atoi(argv[2]);
    N_h = atoi(argv[3]);
    MODE = atoi(argv[4]);
    int time_s = atoi(argv[5]);
    const char *out_path = argv[6];
    uint64_t base_seed = (argc > 7) ? (uint64_t)atoll(argv[7]) : 1;
    int n_thr = (argc > 8) ? atoi(argv[8]) : 1;

    init_symbols();
    init_tuples();
    int ca_rows = (MODE == 0) ? (3 + N_h * ((T_str == 3 ? 27 : 81) - 3))
                              : (1 + N_h * ((T_str == 3 ? 27 : 81) - 1));
    printf("=== CPHF(%d; %d, 3, %d) mode=%s (NSYM=%d) -> CA_rows=%d | NT=%d | thr=%d ===\n",
           N_h, K_cols, T_str, MODE ? "PG" : "AFF", NSYM, ca_rows, NT, n_thr);
    fflush(stdout);

    volatile int solved = 0;
    int global_best = NT;
    uint8_t *global_best_H = (uint8_t *)malloc((size_t)N_h * K_cols);
    time_t t0 = time(NULL), deadline = t0 + time_s;

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        Worker w;
        w.H = (uint8_t *)malloc((size_t)N_h * K_cols);
        w.cov = (uint8_t *)malloc((size_t)NT);
        w.ulist = (int *)malloc((size_t)NT * sizeof(int));
        w.upos = (int *)malloc((size_t)NT * sizeof(int));
        w.rng = 0x9e3779b97f4a7c15ULL ^ ((base_seed + (uint64_t)tid * 1315423911ULL) * 0xbf58476d1ce4e5b9ULL);

        for (int i = 0; i < N_h * K_cols; i++) w.H[i] = (uint8_t)(xr64(&w.rng) % (uint64_t)NSYM);
        rebuild_cov(&w);

        int *tabu = (int *)calloc((size_t)N_h * K_cols, sizeof(int));
        int best_u = w.nu;
        int delta[40];
        long long iter = 0;
        double T_hi = (T_str == 3) ? 1.8 : 1.8;
        double T_lo = 0.02;
        long long cyc = (T_str == 3) ? 40000 : 12000;
        double alpha = pow(T_lo / T_hi, 1.0 / (double)cyc);
        double temp = T_hi;
        long long last_imp = 0;

        if (tid == 0) {
            printf("  [T0 init] uncov=%d / %d (%.3f%%)\n", w.nu, NT, 100.0 * w.nu / NT);
            fflush(stdout);
        }

        while (!solved && w.nu > 0) {
            iter++;
            if ((iter & 255) == 0 && time(NULL) >= deadline) break;
            if (iter % cyc == 0) temp = T_hi * 0.7;
            else temp *= alpha;
            if (temp < T_lo) temp = T_lo;

            /* Pick a random uncovered tuple! */
            int utid = w.ulist[xr64(&w.rng) % (uint64_t)w.nu];
            const uint8_t *cols = t_cols[utid];

            /* Mode A (85%): Focused Best-Move over (r, c in cols) among symbols that COVER utid!
               Mode B (15%): Random cell (r, c) Metropolis SA step for ergodicity! */
            int br = -1, bc = -1, bv = -1, bd = 1000000000;
            if ((xr64(&w.rng) & 7) != 0) {
                /* Scan ALL N_h rows, and for each row scan ALL T_str cols when nu < 3500! */
                int c_start = (int)(xr64(&w.rng) % (uint64_t)T_str);
                int n_try_c = (w.nu < 3500) ? T_str : 2;
                for (int r = 0; r < N_h; r++) {
                    const uint8_t *row = w.H + r * K_cols;
                    for (int ci = 0; ci < n_try_c; ci++) {
                        int p = (c_start + ci) % T_str;
                        int cc = cols[p];
                        /* Quick check: is there ANY symbol v for cc that makes utid independent in row r? */
                        uint64_t m;
                        if (T_str == 3) {
                            int a = row[cols[(p+1)%3]], b = row[cols[(p+2)%3]];
                            m = indep3[a][b];
                        } else {
                            int a = row[cols[(p+1)%4]], b = row[cols[(p+2)%4]], d = row[cols[(p+3)%4]];
                            m = indep4[a][b][d];
                        }
                        if (!m) continue;
                        eval_cell_all(&w, r, cc, delta);
                        int is_tabu = (tabu[r * K_cols + cc] > iter);
                        uint64_t x = m;
                        while (x) {
                            int v = __builtin_ctzll(x);
                            x &= x - 1;
                            int dv = delta[v];
                            if ((!is_tabu || w.nu + dv < best_u) && (dv < bd || (dv == bd && (xr64(&w.rng) & 1)))) {
                                bd = dv; br = r; bc = cc; bv = v;
                            }
                        }
                    }
                }
                if (br >= 0 && (bd <= 0 || urand(&w.rng) < exp(-(double)bd / temp))) {
                    apply_cell(&w, br, bc, bv);
                    tabu[br * K_cols + bc] = (int)iter + 6 + (int)(xr64(&w.rng) % 7);
                }
            } else {
                int r = (int)(xr64(&w.rng) % (uint64_t)N_h);
                int cc = cols[xr64(&w.rng) % (uint64_t)T_str];
                eval_cell_all(&w, r, cc, delta);
                int ov = w.H[r * K_cols + cc];
                for (int v = 0; v < NSYM; v++) {
                    if (v == ov) continue;
                    if (delta[v] < bd || (delta[v] == bd && (xr64(&w.rng) & 1))) {
                        bd = delta[v]; bv = v;
                    }
                }
                if (bv >= 0 && (bd <= 0 || urand(&w.rng) < exp(-(double)bd / temp))) {
                    apply_cell(&w, r, cc, bv);
                }
            }

            if (w.nu < best_u) {
                best_u = w.nu;
                if (best_u < global_best) {
                    #pragma omp critical
                    {
                        if (best_u < global_best) {
                            global_best = best_u;
                            memcpy(global_best_H, w.H, (size_t)N_h * K_cols);
                            printf("  [T%d %3lds it=%6lld] NEW BEST uncov = %d (T=%.2f)!\n",
                                   tid, (long)(time(NULL)-t0), iter, global_best, temp);
                            fflush(stdout);
                            if (global_best == 0 && !solved) {
                                solved = 1;
                                save_ca_json(out_path, w.H);
                                printf("*** SOLVED!! CPHF(%d; %d, 3, %d) -> CA(%d; %d, %d, 3) saved to %s! ***\n",
                                       N_h, K_cols, T_str, ca_rows, T_str, K_cols, out_path);
                                fflush(stdout);
                            }
                        }
                    }
                }
            }
        }
        free(w.H); free(w.cov); free(w.ulist); free(w.upos); free(tabu);
    }
    if (!solved) save_ca_json(out_path, global_best_H);
    free(global_best_H);
    printf("DONE CPHF(%d; %d, 3, %d) CA_rows=%d: global_best_uncov=%d (solved=%d)\n",
           N_h, K_cols, T_str, ca_rows, global_best, solved);
    return solved ? 0 : 2;
}
