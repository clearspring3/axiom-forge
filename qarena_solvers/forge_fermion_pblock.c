// forge_fermion_clifford.c
// Bare-metal SIMD-bitset Symplectic Clifford + Majorana-Permutation + Hierarchical Block-Parity Lifting
// optimizer for QArena `fermion` board (zero-ancilla Hubbard fermion-to-qubit encodings).
//
// Compile: gcc -O3 -march=native -fopenmp -o forge_fermion_clifford forge_fermion_clifford.c -lm
// Usage:
//   ./forge_fermion_clifford <lx> <ly> <mode:1|2> <init:0..6> <seconds> <out_json> [seed] [in_json]
//     init=0: JW snake, 1: JW morton, 2: BK snake, 3: BK morton, 4: BK hilbert, 5: Spatial TT,
//     init=6: Hierarchical Block-Parity Lift from in_json (auto-detects bx x by single-spin block!)
//     init=-1: Load full mode-1 or mode-2 encoding from in_json and continue optimizing!

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_Q 2048
#define MAX_W 32
#define MAX_M 4096
#define MAX_T 9216
#define MAX_B 144

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline double urand(uint64_t *s) {
    return (xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    int lx, ly, mode;
    int Q;
    int M;
    int W;
    int T;
    int B;
    int mult;

    int term_k[MAX_T];
    int term_m[MAX_T][4];

    int maj_deg[MAX_M];
    int maj_terms[MAX_M][16];

    uint64_t maj_x[MAX_M][MAX_W];
    uint64_t maj_z[MAX_M][MAX_W];
    uint64_t p0_x[MAX_W];
    uint64_t p0_z[MAX_W];

    uint64_t q_tx[MAX_Q][MAX_B];
    uint64_t q_tz[MAX_Q][MAX_B];

    int term_w[MAX_T];
    int raw_total;
} State;

static State S_cur, S_best;
static int lock_p0_q = -1, lock_p0_t = 0, perim_mode = 0;

static void build_workload(State *S, int lx, int ly, int mode) {
    memset(S, 0, sizeof(State));
    S->lx = lx;
    S->ly = ly;
    S->mode = mode;
    int sites = lx * ly;
    S->Q = (mode == 1) ? sites : 2 * sites;
    S->M = 2 * S->Q;
    S->W = (S->Q + 63) / 64;
    S->mult = (mode == 1) ? 2 : 1;

    int T = 0;
    if (mode == 1) {
        for (int y = 0; y < ly; y++) {
            for (int x = 0; x < lx; x++) {
                int u = y * lx + x;
                if (x + 1 < lx) {
                    int v = u + 1;
                    S->term_k[T] = 2; S->term_m[T][0] = 2*u;   S->term_m[T][1] = 2*v+1; T++;
                    S->term_k[T] = 2; S->term_m[T][0] = 2*u+1; S->term_m[T][1] = 2*v;   T++;
                }
                if (y + 1 < ly) {
                    int v = u + lx;
                    S->term_k[T] = 2; S->term_m[T][0] = 2*u;   S->term_m[T][1] = 2*v+1; T++;
                    S->term_k[T] = 2; S->term_m[T][0] = 2*u+1; S->term_m[T][1] = 2*v;   T++;
                }
            }
        }
        for (int u = 0; u < sites; u++) {
            S->term_k[T] = 2; S->term_m[T][0] = 2*u; S->term_m[T][1] = 2*u+1; T++;
        }
        if (perim_mode > 0) {
            for (int y = 0; y < ly; y++) {
                for (int x = 0; x < lx; x++) {
                    int is_p = (perim_mode == 1) ? (x == lx - 1 || y == ly - 1)
                                                 : (x == 0 || x == lx - 1 || y == 0 || y == ly - 1);
                    if (is_p) {
                        int u = y * lx + x;
                        /* Weight 2x per boundary edge (2 hopping terms per Majorana!) */
                        for (int rep = 0; rep < 2; rep++) {
                            S->term_k[T] = 1; S->term_m[T][0] = 2*u;     T++;
                            S->term_k[T] = 1; S->term_m[T][0] = 2*u + 1; T++;
                        }
                    }
                }
            }
        }
    } else {
        for (int y = 0; y < ly; y++) {
            for (int x = 0; x < lx; x++) {
                int u = y * lx + x;
                if (x + 1 < lx) {
                    int v = u + 1;
                    for (int sp = 0; sp < 2; sp++) {
                        int p = 2*u + sp, q = 2*v + sp;
                        S->term_k[T] = 2; S->term_m[T][0] = 2*p;   S->term_m[T][1] = 2*q+1; T++;
                        S->term_k[T] = 2; S->term_m[T][0] = 2*p+1; S->term_m[T][1] = 2*q;   T++;
                    }
                }
                if (y + 1 < ly) {
                    int v = u + lx;
                    for (int sp = 0; sp < 2; sp++) {
                        int p = 2*u + sp, q = 2*v + sp;
                        S->term_k[T] = 2; S->term_m[T][0] = 2*p;   S->term_m[T][1] = 2*q+1; T++;
                        S->term_k[T] = 2; S->term_m[T][0] = 2*p+1; S->term_m[T][1] = 2*q;   T++;
                    }
                }
            }
        }
        for (int u = 0; u < sites; u++) {
            S->term_k[T] = 4;
            S->term_m[T][0] = 4*u; S->term_m[T][1] = 4*u+1;
            S->term_m[T][2] = 4*u+2; S->term_m[T][3] = 4*u+3;
            T++;
        }
    }
    S->T = T;
    S->B = (T + 63) / 64;

    for (int t = 0; t < T; t++) {
        for (int i = 0; i < S->term_k[t]; i++) {
            int m = S->term_m[t][i];
            S->maj_terms[m][S->maj_deg[m]++] = t;
        }
    }
}

static void rebuild_term_bitsets(State *S) {
    memset(S->q_tx, 0, sizeof(S->q_tx));
    memset(S->q_tz, 0, sizeof(S->q_tz));
    memset(S->p0_x, 0, sizeof(S->p0_x));
    memset(S->p0_z, 0, sizeof(S->p0_z));
    for (int m = 0; m < S->M; m++) {
        for (int w = 0; w < S->W; w++) {
            S->p0_x[w] ^= S->maj_x[m][w];
            S->p0_z[w] ^= S->maj_z[m][w];
        }
    }
    int tot = 0;
    for (int t = 0; t < S->T; t++) {
        uint64_t tx[MAX_W] = {0}, tz[MAX_W] = {0};
        for (int i = 0; i < S->term_k[t]; i++) {
            int m = S->term_m[t][i];
            for (int w = 0; w < S->W; w++) {
                tx[w] ^= S->maj_x[m][w];
                tz[w] ^= S->maj_z[m][w];
            }
        }
        int tw = 0;
        int tb = t >> 6;
        uint64_t tbit = 1ULL << (t & 63);
        for (int w = 0; w < S->W; w++) {
            uint64_t s = tx[w] | tz[w];
            tw += __builtin_popcountll(s);
            uint64_t xw = tx[w];
            while (xw) {
                int b = __builtin_ctzll(xw);
                S->q_tx[(w << 6) + b][tb] |= tbit;
                xw &= xw - 1;
            }
            uint64_t zw = tz[w];
            while (zw) {
                int b = __builtin_ctzll(zw);
                S->q_tz[(w << 6) + b][tb] |= tbit;
                zw &= zw - 1;
            }
        }
        S->term_w[t] = tw;
        tot += tw;
    }
    S->raw_total = tot;
}

static int compute_maxweight(const State *S) {
    int mw = 0;
    int sites = S->lx * S->ly;
    for (int t = 0; t < S->T; t++) {
        uint64_t tx[MAX_W] = {0}, tz[MAX_W] = {0};
        for (int i = 0; i < S->term_k[t]; i++) {
            int m = S->term_m[t][i];
            for (int w = 0; w < S->W; w++) {
                tx[w] ^= S->maj_x[m][w];
                tz[w] ^= S->maj_z[m][w];
            }
        }
        int tw = 0;
        for (int w = 0; w < S->W; w++) tw += __builtin_popcountll(tx[w] | tz[w]);
        int eff = (S->mode == 1 && t >= S->T - sites) ? 2 * tw : tw;
        if (eff > mw) mw = eff;
    }
    return mw;
}

static int verify_car(const State *S) {
    for (int i = 0; i < S->M; i++) {
        uint64_t any = 0;
        for (int w = 0; w < S->W; w++) any |= S->maj_x[i][w] | S->maj_z[i][w];
        if (!any) return 0;
        for (int j = i + 1; j < S->M; j++) {
            int ac = 0;
            for (int w = 0; w < S->W; w++) {
                ac ^= __builtin_parityll((S->maj_x[i][w] & S->maj_z[j][w]) ^ (S->maj_z[i][w] & S->maj_x[j][w]));
            }
            if (!ac) return 0;
        }
    }
    return 1;
}

static void hilbert_d2xy(int n, int d, int *rx, int *ry) {
    int x = 0, y = 0;
    for (int s = 1; s < n; s <<= 1) {
        int a = 1 & (d >> 1);
        int b = 1 & (d ^ a);
        if (b == 0) {
            if (a == 1) { x = s - 1 - x; y = s - 1 - y; }
            int tmp = x; x = y; y = tmp;
        }
        x += s * a;
        y += s * b;
        d >>= 2;
    }
    *rx = x; *ry = y;
}

static void get_site_order(int lx, int ly, int kind, int *order) {
    int sites = lx * ly;
    if (kind == 0) {
        int k = 0;
        for (int y = 0; y < ly; y++) {
            for (int xi = 0; xi < lx; xi++) {
                int x = (y & 1) ? (lx - 1 - xi) : xi;
                order[k++] = y * lx + x;
            }
        }
    } else if (kind == 1) {
        typedef struct { uint32_t code; int u; } Item;
        Item items[MAX_Q];
        int k = 0;
        for (int y = 0; y < ly; y++) {
            for (int x = 0; x < lx; x++) {
                uint32_t c = 0;
                for (int b = 0; b < 8; b++) {
                    c |= ((x >> b) & 1) << (2*b);
                    c |= ((y >> b) & 1) << (2*b + 1);
                }
                items[k].code = c;
                items[k].u = y * lx + x;
                k++;
            }
        }
        for (int i = 0; i < sites; i++)
            for (int j = i + 1; j < sites; j++)
                if (items[j].code < items[i].code) { Item t = items[i]; items[i] = items[j]; items[j] = t; }
        for (int i = 0; i < sites; i++) order[i] = items[i].u;
    } else if (kind == 2) {
        int n = 1;
        while (n < lx || n < ly) n <<= 1;
        int k = 0;
        for (int d = 0; d < n * n; d++) {
            int x, y;
            hilbert_d2xy(n, d, &x, &y);
            if (x < lx && y < ly) order[k++] = y * lx + x;
        }
    } else if (kind == 4) { // 4-column strip snake!
        int k = 0;
        for (int sx = 0; sx < lx; sx += 4) {
            int w = (sx + 4 <= lx) ? 4 : (lx - sx);
            int ydir = ((sx / 4) & 1);
            for (int yi = 0; yi < ly; yi++) {
                int y = ydir ? (ly - 1 - yi) : yi;
                for (int xi = 0; xi < w; xi++) {
                    int x = sx + ((yi & 1) ? (w - 1 - xi) : xi);
                    order[k++] = y * lx + x;
                }
            }
        }
    } else {
        int bs = (lx >= 4 && ly >= 4) ? 4 : 2;
        int k = 0;
        for (int by = 0; by < ly; by += bs) {
            int bx_dir = ((by / bs) & 1);
            for (int bxi = 0; bxi < lx; bxi += bs) {
                int bx = bx_dir ? (lx - bs - bxi) : bxi;
                for (int dy = 0; dy < bs && by + dy < ly; dy++) {
                    for (int dxi = 0; dxi < bs && bx + dxi < lx; dxi++) {
                        int dx = (dy & 1) ? (bs - 1 - dxi) : dxi;
                        if (bx + dx < lx) order[k++] = (by + dy) * lx + (bx + dx);
                    }
                }
            }
        }
    }
}

static void init_jw(State *S, const int *mode_order) {
    memset(S->maj_x, 0, sizeof(S->maj_x));
    memset(S->maj_z, 0, sizeof(S->maj_z));
    for (int k = 0; k < S->Q; k++) {
        int m0 = 2 * mode_order[k];
        int m1 = m0 + 1;
        for (int j = 0; j < k; j++) {
            S->maj_z[m0][j >> 6] |= 1ULL << (j & 63);
            S->maj_z[m1][j >> 6] |= 1ULL << (j & 63);
        }
        S->maj_x[m0][k >> 6] |= 1ULL << (k & 63);
        S->maj_x[m1][k >> 6] |= 1ULL << (k & 63);
        S->maj_z[m1][k >> 6] |= 1ULL << (k & 63);
    }
}

static void apply_fenwick_clifford_range(State *S, int off, int len) {
    for (int step = 1; step < len; step <<= 1) {
        for (int i = step - 1; i + step < len; i += 2 * step) {
            int c = off + i, t = off + i + step;
            int cw = c >> 6, cb = c & 63;
            int tw = t >> 6, tb = t & 63;
            for (int m = 0; m < S->M; m++) {
                uint64_t xc = (S->maj_x[m][cw] >> cb) & 1ULL;
                uint64_t zt = (S->maj_z[m][tw] >> tb) & 1ULL;
                S->maj_x[m][tw] ^= xc << tb;
                S->maj_z[m][cw] ^= zt << cb;
            }
        }
    }
}

typedef struct { int m; double x, y; } TTItem;
static void tt_rec(State *S, TTItem *arr, int n, int *next_q, uint64_t *cx, uint64_t *cz) {
    if (n == 1) {
        int m = arr[0].m;
        if (m >= 0) {
            for (int w = 0; w < S->W; w++) { S->maj_x[m][w] = cx[w]; S->maj_z[m][w] = cz[w]; }
        }
        return;
    }
    int q = (*next_q)++;
    int qw = q >> 6, qb = q & 63;
    uint64_t bit = 1ULL << qb;

    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    for (int i = 0; i < n; i++) {
        if (arr[i].m < 0) continue;
        if (arr[i].x < xmin) xmin = arr[i].x;
        if (arr[i].x > xmax) xmax = arr[i].x;
        if (arr[i].y < ymin) ymin = arr[i].y;
        if (arr[i].y > ymax) ymax = arr[i].y;
    }
    int by_x = (xmax - xmin >= ymax - ymin);
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double ki = by_x ? arr[i].x : arr[i].y;
            double kj = by_x ? arr[j].x : arr[j].y;
            double si = by_x ? arr[i].y : arr[i].x;
            double sj = by_x ? arr[j].y : arr[j].x;
            if (kj < ki - 1e-9 || (fabs(kj - ki) < 1e-9 && (sj < si - 1e-9 || (fabs(sj - si) < 1e-9 && arr[j].m < arr[i].m)))) {
                TTItem tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            }
        }
    }
    int k = (n - 3) / 2;
    int a = k / 3, r = k % 3;
    int s0 = 1 + 2 * (a + (r >= 1 ? 1 : 0));
    int s1 = 1 + 2 * (a + (r >= 2 ? 1 : 0));
    int s2 = n - s0 - s1;

    cx[qw] |= bit;
    tt_rec(S, arr, s0, next_q, cx, cz);
    cz[qw] |= bit;
    tt_rec(S, arr + s0, s1, next_q, cx, cz);
    cx[qw] &= ~bit;
    tt_rec(S, arr + s0 + s1, s2, next_q, cx, cz);
    cz[qw] &= ~bit;
}

// Load a JSON (full 2N-qubit QArena format) and extract spin-0 single-spin encoding on M_in = N_in/2 qubits!
static int load_json_raw(const char *path, int *out_N, uint64_t mx[MAX_M][MAX_W], uint64_t mz[MAX_M][MAX_W]) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc(sz + 1);
    if (!buf) { fclose(f); return 0; }
    size_t rd = fread(buf, 1, sz, f);
    buf[rd] = 0;
    fclose(f);

    char *p = strstr(buf, "\"x\":\"");
    if (!p) { free(buf); return 0; }
    p += 5;
    int N = 0;
    while (p[N] == '0' || p[N] == '1') N++;
    *out_N = N;
    int M = 2 * N;
    memset(mx, 0, sizeof(uint64_t) * M * MAX_W);
    memset(mz, 0, sizeof(uint64_t) * M * MAX_W);

    p = buf;
    for (int m = 0; m < M; m++) {
        p = strstr(p, "\"x\":\"");
        if (!p) { free(buf); return 0; }
        p += 5;
        for (int q = 0; q < N; q++) if (p[q] == '1') mx[m][q >> 6] |= 1ULL << (q & 63);
        p = strstr(p, "\"z\":\"");
        if (!p) { free(buf); return 0; }
        p += 5;
        for (int q = 0; q < N; q++) if (p[q] == '1') mz[m][q >> 6] |= 1ULL << (q & 63);
    }
    free(buf);
    return 1;
}

// Hierarchical Block-Parity Lifting: tile an (lx x ly) single-spin grid with optimal (bx x by) blocks!
static int init_block_lift(State *S, const char *block_json) {
    static uint64_t raw_x[MAX_M][MAX_W], raw_z[MAX_M][MAX_W];
    int N_in = 0;
    if (!load_json_raw(block_json, &N_in, raw_x, raw_z)) return 0;
    int K = N_in / 2; // single-spin block sites!
    int bx = (int)round(sqrt((double)K));
    int by = K / bx;
    if (bx * by != K || S->lx % bx != 0 || S->ly % by != 0) {
        fprintf(stderr, "Block size K=%d (%dx%d) does not tile %dx%d\n", K, bx, by, S->lx, S->ly);
        return 0;
    }

    // Extract single-spin block Majoranas g[0..2K-1] on qubits 0..K-1 (spin-0 Majoranas are 4u, 4u+1)
    static uint64_t bx_m[MAX_M][MAX_W], bz_m[MAX_M][MAX_W];
    int bW = (K + 63) / 64;
    memset(bx_m, 0, sizeof(bx_m));
    memset(bz_m, 0, sizeof(bz_m));
    for (int u = 0; u < K; u++) {
        for (int ab = 0; ab < 2; ab++) {
            int src = 4 * u + ab;
            int dst = 2 * u + ab;
            for (int q = 0; q < K; q++) {
                if ((raw_x[src][q >> 6] >> (q & 63)) & 1ULL) bx_m[dst][q >> 6] |= 1ULL << (q & 63);
                if ((raw_z[src][q >> 6] >> (q & 63)) & 1ULL) bz_m[dst][q >> 6] |= 1ULL << (q & 63);
            }
        }
    }
    // Compute block total parity P_B = XOR_{m=0}^{2K-1} g_m
    uint64_t px[MAX_W] = {0}, pz[MAX_W] = {0};
    for (int m = 0; m < 2 * K; m++) {
        for (int w = 0; w < bW; w++) { px[w] ^= bx_m[m][w]; pz[w] ^= bz_m[m][w]; }
    }
    int pw = 0;
    for (int w = 0; w < bW; w++) pw += __builtin_popcountll(px[w] | pz[w]);
    printf("Block lift: %dx%d (K=%d, w(P_B)=%d) -> %dx%d\n", bx, by, K, pw, S->lx, S->ly);

    // Order the (nx x ny) blocks along Hilbert/Morton curve!
    int nx = S->lx / bx, ny = S->ly / by;
    int R = nx * ny;
    int blk_ord[MAX_Q];
    get_site_order(nx, ny, 2, blk_ord); // Hilbert order of blocks!

    memset(S->maj_x, 0, sizeof(S->maj_x));
    memset(S->maj_z, 0, sizeof(S->maj_z));

    // Place block r at position r in blk_ord; assign qubits [r*K .. (r+1)*K - 1]
    // Multiply block r's Majoranas by P_B^{(s)} for all s < r (block-JW!)
    // Also record one root qubit per block (first qubit in support of P_B) for Fenwick-of-blocks!
    int root_q[MAX_Q];
    int p_first = -1;
    for (int q = 0; q < K; q++) {
        if (((px[q >> 6] >> (q & 63)) | (pz[q >> 6] >> (q & 63))) & 1ULL) { p_first = q; break; }
    }

    for (int r = 0; r < R; r++) {
        int b_idx = blk_ord[r];
        int bx_i = b_idx % nx, by_i = b_idx / nx;
        root_q[r] = r * K + p_first;
        // Reflect/orient block according to parity for better locality
        int flip_x = (bx_i & 1);
        int flip_y = (by_i & 1);

        for (int ly_i = 0; ly_i < by; ly_i++) {
            for (int lx_i = 0; lx_i < bx; lx_i++) {
                int sx = flip_x ? (bx - 1 - lx_i) : lx_i;
                int sy = flip_y ? (by - 1 - ly_i) : ly_i;
                int u_loc = sy * bx + sx;
                int u_glob = (by_i * by + ly_i) * S->lx + (bx_i * bx + lx_i);

                for (int ab = 0; ab < 2; ab++) {
                    int gm = 2 * u_glob + ab;
                    int lm = 2 * u_loc + ab;
                    // Copy local block Majorana into qubits [r*K .. (r+1)*K-1]
                    for (int q = 0; q < K; q++) {
                        int gq = r * K + q;
                        if ((bx_m[lm][q >> 6] >> (q & 63)) & 1ULL) S->maj_x[gm][gq >> 6] |= 1ULL << (gq & 63);
                        if ((bz_m[lm][q >> 6] >> (q & 63)) & 1ULL) S->maj_z[gm][gq >> 6] |= 1ULL << (gq & 63);
                    }
                    // Multiply by P_B^{(s)} for all s < r
                    for (int s = 0; s < r; s++) {
                        for (int q = 0; q < K; q++) {
                            int gq = s * K + q;
                            if ((px[q >> 6] >> (q & 63)) & 1ULL) S->maj_x[gm][gq >> 6] ^= 1ULL << (gq & 63);
                            if ((pz[q >> 6] >> (q & 63)) & 1ULL) S->maj_z[gm][gq >> 6] ^= 1ULL << (gq & 63);
                        }
                    }
                }
            }
        }
    }

    // If w(P_B) == 1 (or even >1, we can compress P_B^{(r)} via Fenwick across root_q[0..R-1] if P_B is single-qubit!)
    if (pw == 1) {
        // Determine Pauli type of P_B on p_first: 1=X, 2=Z, 3=Y
        int px0 = (px[p_first >> 6] >> (p_first & 63)) & 1ULL;
        int pz0 = (pz[p_first >> 6] >> (p_first & 63)) & 1ULL;
        int p_type = px0 | (pz0 << 1); // 1=X, 2=Z, 3=Y
        // Choose orthogonal Pauli q_type != p_type to act as Fenwick target (anticommutes with p_type)
        int q_type = (p_type == 2) ? 1 : 2;
        int p1x = p_type & 1, p1z = (p_type >> 1) & 1;
        int p2x = q_type & 1, p2z = (q_type >> 1) & 1;
        // Apply Fenwick tree of G(root[c], p_type; root[t], q_type) so P_B^{(s)} cancels across blocks!
        for (int step = 1; step < R; step <<= 1) {
            for (int i = step - 1; i + step < R; i += 2 * step) {
                int q1 = root_q[i], q2 = root_q[i + step];
                int w1 = q1 >> 6, b1 = q1 & 63;
                int w2 = q2 >> 6, b2 = q2 & 63;
                for (int m = 0; m < S->M; m++) {
                    uint64_t x1 = (S->maj_x[m][w1] >> b1) & 1ULL;
                    uint64_t z1 = (S->maj_z[m][w1] >> b1) & 1ULL;
                    uint64_t x2 = (S->maj_x[m][w2] >> b2) & 1ULL;
                    uint64_t z2 = (S->maj_z[m][w2] >> b2) & 1ULL;
                    uint64_t a1 = (x1 & p1z) ^ (z1 & p1x);
                    uint64_t a2 = (x2 & p2z) ^ (z2 & p2x);
                    if (a2) { if (p1x) S->maj_x[m][w1] ^= 1ULL << b1; if (p1z) S->maj_z[m][w1] ^= 1ULL << b1; }
                    if (a1) { if (p2x) S->maj_x[m][w2] ^= 1ULL << b2; if (p2z) S->maj_z[m][w2] ^= 1ULL << b2; }
                }
            }
        }
    }
    rebuild_term_bitsets(S);
    return 1;
}

static void init_encoding(State *S, int init_kind, const char *in_json) {
    int sites = S->lx * S->ly;
    int site_ord[MAX_Q];
    int mode_ord[MAX_Q];
    if (init_kind == 6 && in_json && S->mode == 1) {
        if (init_block_lift(S, in_json)) return;
        fprintf(stderr, "Block lift failed, falling back to BK-Morton\n");
        init_kind = 3;
    }
    if (init_kind == 5) {
        memset(S->maj_x, 0, sizeof(S->maj_x));
        memset(S->maj_z, 0, sizeof(S->maj_z));
        TTItem items[MAX_M + 1];
        int n = 0;
        for (int y = 0; y < S->ly; y++) {
            for (int x = 0; x < S->lx; x++) {
                int u = y * S->lx + x;
                if (S->mode == 1) {
                    items[n++] = (TTItem){2*u, x, y};
                    items[n++] = (TTItem){2*u+1, x, y};
                } else {
                    for (int sp = 0; sp < 2; sp++) {
                        int p = 2*u + sp;
                        items[n++] = (TTItem){2*p, x + 0.01*sp, y};
                        items[n++] = (TTItem){2*p+1, x + 0.01*sp, y};
                    }
                }
            }
        }
        items[n++] = (TTItem){-1, S->lx * 0.5, S->ly * 0.5};
        int next_q = 0;
        uint64_t cx[MAX_W] = {0}, cz[MAX_W] = {0};
        tt_rec(S, items, n, &next_q, cx, cz);
    } else {
        int ord_kind = 0;
        if (init_kind == 0 || init_kind == 2) ord_kind = 0;      // snake
        else if (init_kind == 1 || init_kind == 3) ord_kind = 1; // morton
        else if (init_kind == 4 || init_kind == 7) ord_kind = 2; // hilbert
        else if (init_kind == 8) ord_kind = 3;                   // 4x4 tiled
        else if (init_kind == 9) ord_kind = 4;                   // 4-col strip snake
        else ord_kind = 3;
        get_site_order(S->lx, S->ly, ord_kind, site_ord);
        if (S->mode == 1) {
            for (int i = 0; i < sites; i++) mode_ord[i] = site_ord[i];
        } else {
            for (int i = 0; i < sites; i++) {
                mode_ord[i] = 2 * site_ord[i];
                mode_ord[sites + i] = 2 * site_ord[i] + 1;
            }
        }
        init_jw(S, mode_ord);
        if (init_kind >= 2 && init_kind <= 4) {
            if (S->mode == 1) {
                apply_fenwick_clifford_range(S, 0, S->Q);
            } else {
                apply_fenwick_clifford_range(S, 0, sites);
                apply_fenwick_clifford_range(S, sites, sites);
            }
        }
    }
    rebuild_term_bitsets(S);
}

static inline int eval_pair_all9(const State *S, int q1, int q2, int *best_p1, int *best_p2) {
    const uint64_t *x1p = S->q_tx[q1];
    const uint64_t *z1p = S->q_tz[q1];
    const uint64_t *x2p = S->q_tx[q2];
    const uint64_t *z2p = S->q_tz[q2];
    int B = S->B;

    int d[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int old_cnt = 0;

    for (int b = 0; b < B; b++) {
        uint64_t x1 = x1p[b], z1 = z1p[b];
        uint64_t x2 = x2p[b], z2 = z2p[b];
        uint64_t s1 = x1 | z1, s2 = x2 | z2;
        if (!(s1 | s2)) continue;
        old_cnt += __builtin_popcountll(s1) + __builtin_popcountll(s2);

        uint64_t a1_x = z1, a1_z = x1, a1_y = x1 ^ z1;
        uint64_t a2_x = z2, a2_z = x2, a2_y = x2 ^ z2;

        d[0] += __builtin_popcountll((x1 ^ a2_x) | z1) + __builtin_popcountll((x2 ^ a1_x) | z2);
        d[1] += __builtin_popcountll((x1 ^ a2_z) | z1) + __builtin_popcountll(x2 | (z2 ^ a1_x));
        d[2] += __builtin_popcountll((x1 ^ a2_y) | z1) + __builtin_popcountll((x2 ^ a1_x) | (z2 ^ a1_x));
        d[3] += __builtin_popcountll(x1 | (z1 ^ a2_x)) + __builtin_popcountll((x2 ^ a1_z) | z2);
        d[4] += __builtin_popcountll(x1 | (z1 ^ a2_z)) + __builtin_popcountll(x2 | (z2 ^ a1_z));
        d[5] += __builtin_popcountll(x1 | (z1 ^ a2_y)) + __builtin_popcountll((x2 ^ a1_z) | (z2 ^ a1_z));
        d[6] += __builtin_popcountll((x1 ^ a2_x) | (z1 ^ a2_x)) + __builtin_popcountll((x2 ^ a1_y) | z2);
        d[7] += __builtin_popcountll((x1 ^ a2_z) | (z1 ^ a2_z)) + __builtin_popcountll(x2 | (z2 ^ a1_y));
        d[8] += __builtin_popcountll((x1 ^ a2_y) | (z1 ^ a2_y)) + __builtin_popcountll((x2 ^ a1_y) | (z2 ^ a1_y));
    }

    int best_d = 1000000000, bi = 0;
    for (int i = 0; i < 9; i++) {
        int cp1 = (i / 3) + 1, cp2 = (i % 3) + 1;
        if (lock_p0_q >= 0 && ((q1 == lock_p0_q && cp1 != lock_p0_t) || (q2 == lock_p0_q && cp2 != lock_p0_t))) continue;
        int di = d[i] - old_cnt;
        if (di < best_d) { best_d = di; bi = i; }
    }
    *best_p1 = (bi / 3) + 1;
    *best_p2 = (bi % 3) + 1;
    return best_d;
}

static inline int eval_pair_one(const State *S, int q1, int p1, int q2, int p2) {
    if (lock_p0_q >= 0 && ((q1 == lock_p0_q && p1 != lock_p0_t) || (q2 == lock_p0_q && p2 != lock_p0_t))) return 1000000000;
    const uint64_t *x1p = S->q_tx[q1];
    const uint64_t *z1p = S->q_tz[q1];
    const uint64_t *x2p = S->q_tx[q2];
    const uint64_t *z2p = S->q_tz[q2];
    int B = S->B;
    int delta = 0;
    uint64_t m1x = (p1 & 1) ? ~0ULL : 0ULL;
    uint64_t m1z = (p1 & 2) ? ~0ULL : 0ULL;
    uint64_t m2x = (p2 & 1) ? ~0ULL : 0ULL;
    uint64_t m2z = (p2 & 2) ? ~0ULL : 0ULL;

    for (int b = 0; b < B; b++) {
        uint64_t x1 = x1p[b], z1 = z1p[b];
        uint64_t x2 = x2p[b], z2 = z2p[b];
        uint64_t s1 = x1 | z1, s2 = x2 | z2;
        if (!(s1 | s2)) continue;
        uint64_t a1 = (x1 & m1z) ^ (z1 & m1x);
        uint64_t a2 = (x2 & m2z) ^ (z2 & m2x);
        uint64_t nx1 = x1 ^ (a2 & m1x);
        uint64_t nz1 = z1 ^ (a2 & m1z);
        uint64_t nx2 = x2 ^ (a1 & m2x);
        uint64_t nz2 = z2 ^ (a1 & m2z);
        delta += __builtin_popcountll(nx1 | nz1) + __builtin_popcountll(nx2 | nz2)
               - __builtin_popcountll(s1) - __builtin_popcountll(s2);
    }
    return delta;
}

static void apply_clifford(State *S, int q1, int p1, int q2, int p2) {
    uint64_t m1x = (p1 & 1) ? ~0ULL : 0ULL;
    uint64_t m1z = (p1 & 2) ? ~0ULL : 0ULL;
    uint64_t m2x = (p2 & 1) ? ~0ULL : 0ULL;
    uint64_t m2z = (p2 & 2) ? ~0ULL : 0ULL;

    int delta = 0;
    for (int b = 0; b < S->B; b++) {
        uint64_t x1 = S->q_tx[q1][b], z1 = S->q_tz[q1][b];
        uint64_t x2 = S->q_tx[q2][b], z2 = S->q_tz[q2][b];
        uint64_t s1 = x1 | z1, s2 = x2 | z2;
        if (!(s1 | s2)) continue;
        uint64_t a1 = (x1 & m1z) ^ (z1 & m1x);
        uint64_t a2 = (x2 & m2z) ^ (z2 & m2x);
        uint64_t nx1 = x1 ^ (a2 & m1x);
        uint64_t nz1 = z1 ^ (a2 & m1z);
        uint64_t nx2 = x2 ^ (a1 & m2x);
        uint64_t nz2 = z2 ^ (a1 & m2z);
        S->q_tx[q1][b] = nx1; S->q_tz[q1][b] = nz1;
        S->q_tx[q2][b] = nx2; S->q_tz[q2][b] = nz2;
        delta += __builtin_popcountll(nx1 | nz1) + __builtin_popcountll(nx2 | nz2)
               - __builtin_popcountll(s1) - __builtin_popcountll(s2);
    }
    S->raw_total += delta;

    int w1 = q1 >> 6, b1 = q1 & 63;
    int w2 = q2 >> 6, b2 = q2 & 63;
    int p1x = p1 & 1, p1z = (p1 >> 1) & 1;
    int p2x = p2 & 1, p2z = (p2 >> 1) & 1;
    for (int m = 0; m < S->M; m++) {
        uint64_t x1 = (S->maj_x[m][w1] >> b1) & 1ULL;
        uint64_t z1 = (S->maj_z[m][w1] >> b1) & 1ULL;
        uint64_t x2 = (S->maj_x[m][w2] >> b2) & 1ULL;
        uint64_t z2 = (S->maj_z[m][w2] >> b2) & 1ULL;
        if (!(x1 | z1 | x2 | z2)) continue;
        uint64_t a1 = (x1 & p1z) ^ (z1 & p1x);
        uint64_t a2 = (x2 & p2z) ^ (z2 & p2x);
        if (a2) {
            if (p1x) S->maj_x[m][w1] ^= 1ULL << b1;
            if (p1z) S->maj_z[m][w1] ^= 1ULL << b1;
        }
        if (a1) {
            if (p2x) S->maj_x[m][w2] ^= 1ULL << b2;
            if (p2z) S->maj_z[m][w2] ^= 1ULL << b2;
        }
    }
    // Also update P_0 by the exact same Clifford!
    {
        uint64_t x1 = (S->p0_x[w1] >> b1) & 1ULL;
        uint64_t z1 = (S->p0_z[w1] >> b1) & 1ULL;
        uint64_t x2 = (S->p0_x[w2] >> b2) & 1ULL;
        uint64_t z2 = (S->p0_z[w2] >> b2) & 1ULL;
        uint64_t a1 = (x1 & p1z) ^ (z1 & p1x);
        uint64_t a2 = (x2 & p2z) ^ (z2 & p2x);
        if (a2) { if (p1x) S->p0_x[w1] ^= 1ULL << b1; if (p1z) S->p0_z[w1] ^= 1ULL << b1; }
        if (a1) { if (p2x) S->p0_x[w2] ^= 1ULL << b2; if (p2z) S->p0_z[w2] ^= 1ULL << b2; }
    }
}

static int eval_p0_swap(const State *S, int m) {
    if (lock_p0_q >= 0) return 1000000000;
    int delta = 0;
    for (int i = 0; i < S->maj_deg[m]; i++) {
        int t = S->maj_terms[m][i];
        uint64_t ox[MAX_W] = {0}, oz[MAX_W] = {0};
        uint64_t nx[MAX_W] = {0}, nz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int om = S->term_m[t][j];
            for (int w = 0; w < S->W; w++) {
                ox[w] ^= S->maj_x[om][w]; oz[w] ^= S->maj_z[om][w];
                if (om == m) { nx[w] ^= S->p0_x[w]; nz[w] ^= S->p0_z[w]; }
                else         { nx[w] ^= S->maj_x[om][w]; nz[w] ^= S->maj_z[om][w]; }
            }
        }
        int ow = 0, nw = 0;
        for (int w = 0; w < S->W; w++) {
            ow += __builtin_popcountll(ox[w] | oz[w]);
            nw += __builtin_popcountll(nx[w] | nz[w]);
        }
        delta += nw - ow;
    }
    return delta;
}

static void apply_p0_swap(State *S, int m) {
    int delta = 0;
    for (int i = 0; i < S->maj_deg[m]; i++) {
        int t = S->maj_terms[m][i];
        int tb = t >> 6;
        uint64_t tbit = 1ULL << (t & 63);
        uint64_t ox[MAX_W] = {0}, oz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int om = S->term_m[t][j];
            for (int w = 0; w < S->W; w++) { ox[w] ^= S->maj_x[om][w]; oz[w] ^= S->maj_z[om][w]; }
        }
        for (int w = 0; w < S->W; w++) {
            delta -= __builtin_popcountll(ox[w] | oz[w]);
            uint64_t xw = ox[w]; while (xw) { int b = __builtin_ctzll(xw); S->q_tx[(w<<6)+b][tb] &= ~tbit; xw &= xw - 1; }
            uint64_t zw = oz[w]; while (zw) { int b = __builtin_ctzll(zw); S->q_tz[(w<<6)+b][tb] &= ~tbit; zw &= zw - 1; }
        }
    }
    for (int w = 0; w < S->W; w++) {
        uint64_t tx = S->maj_x[m][w]; S->maj_x[m][w] = S->p0_x[w]; S->p0_x[w] = tx;
        uint64_t tz = S->maj_z[m][w]; S->maj_z[m][w] = S->p0_z[w]; S->p0_z[w] = tz;
    }
    for (int i = 0; i < S->maj_deg[m]; i++) {
        int t = S->maj_terms[m][i];
        int tb = t >> 6;
        uint64_t tbit = 1ULL << (t & 63);
        uint64_t nx[MAX_W] = {0}, nz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int nm = S->term_m[t][j];
            for (int w = 0; w < S->W; w++) { nx[w] ^= S->maj_x[nm][w]; nz[w] ^= S->maj_z[nm][w]; }
        }
        for (int w = 0; w < S->W; w++) {
            delta += __builtin_popcountll(nx[w] | nz[w]);
            uint64_t xw = nx[w]; while (xw) { int b = __builtin_ctzll(xw); S->q_tx[(w<<6)+b][tb] |= tbit; xw &= xw - 1; }
            uint64_t zw = nz[w]; while (zw) { int b = __builtin_ctzll(zw); S->q_tz[(w<<6)+b][tb] |= tbit; zw &= zw - 1; }
        }
    }
    S->raw_total += delta;
}

static int eval_maj_swap(const State *S, int m1, int m2) {
    if (m1 == m2) return 0;
    int aff[32], na = 0;
    for (int i = 0; i < S->maj_deg[m1]; i++) aff[na++] = S->maj_terms[m1][i];
    for (int i = 0; i < S->maj_deg[m2]; i++) {
        int t = S->maj_terms[m2][i];
        int dup = 0;
        for (int j = 0; j < na; j++) if (aff[j] == t) { dup = 1; break; }
        if (!dup) aff[na++] = t;
    }
    int delta = 0;
    for (int i = 0; i < na; i++) {
        int t = aff[i];
        uint64_t ox[MAX_W] = {0}, oz[MAX_W] = {0};
        uint64_t nx[MAX_W] = {0}, nz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int om = S->term_m[t][j];
            int nm = (om == m1) ? m2 : ((om == m2) ? m1 : om);
            for (int w = 0; w < S->W; w++) {
                ox[w] ^= S->maj_x[om][w]; oz[w] ^= S->maj_z[om][w];
                nx[w] ^= S->maj_x[nm][w]; nz[w] ^= S->maj_z[nm][w];
            }
        }
        int ow = 0, nw = 0;
        for (int w = 0; w < S->W; w++) {
            ow += __builtin_popcountll(ox[w] | oz[w]);
            nw += __builtin_popcountll(nx[w] | nz[w]);
        }
        delta += nw - ow;
    }
    return delta;
}

static void apply_maj_swap(State *S, int m1, int m2) {
    if (m1 == m2) return;
    int aff[32], na = 0;
    for (int i = 0; i < S->maj_deg[m1]; i++) aff[na++] = S->maj_terms[m1][i];
    for (int i = 0; i < S->maj_deg[m2]; i++) {
        int t = S->maj_terms[m2][i];
        int dup = 0;
        for (int j = 0; j < na; j++) if (aff[j] == t) { dup = 1; break; }
        if (!dup) aff[na++] = t;
    }
    int delta = 0;
    for (int i = 0; i < na; i++) {
        int t = aff[i];
        int tb = t >> 6;
        uint64_t tbit = 1ULL << (t & 63);
        uint64_t ox[MAX_W] = {0}, oz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int om = S->term_m[t][j];
            for (int w = 0; w < S->W; w++) { ox[w] ^= S->maj_x[om][w]; oz[w] ^= S->maj_z[om][w]; }
        }
        for (int w = 0; w < S->W; w++) {
            delta -= __builtin_popcountll(ox[w] | oz[w]);
            uint64_t xw = ox[w];
            while (xw) { int b = __builtin_ctzll(xw); S->q_tx[(w<<6)+b][tb] &= ~tbit; xw &= xw - 1; }
            uint64_t zw = oz[w];
            while (zw) { int b = __builtin_ctzll(zw); S->q_tz[(w<<6)+b][tb] &= ~tbit; zw &= zw - 1; }
        }
    }
    for (int w = 0; w < S->W; w++) {
        uint64_t tx = S->maj_x[m1][w]; S->maj_x[m1][w] = S->maj_x[m2][w]; S->maj_x[m2][w] = tx;
        uint64_t tz = S->maj_z[m1][w]; S->maj_z[m1][w] = S->maj_z[m2][w]; S->maj_z[m2][w] = tz;
    }
    for (int i = 0; i < na; i++) {
        int t = aff[i];
        int tb = t >> 6;
        uint64_t tbit = 1ULL << (t & 63);
        uint64_t nx[MAX_W] = {0}, nz[MAX_W] = {0};
        for (int j = 0; j < S->term_k[t]; j++) {
            int nm = S->term_m[t][j];
            for (int w = 0; w < S->W; w++) { nx[w] ^= S->maj_x[nm][w]; nz[w] ^= S->maj_z[nm][w]; }
        }
        for (int w = 0; w < S->W; w++) {
            delta += __builtin_popcountll(nx[w] | nz[w]);
            uint64_t xw = nx[w];
            while (xw) { int b = __builtin_ctzll(xw); S->q_tx[(w<<6)+b][tb] |= tbit; xw &= xw - 1; }
            uint64_t zw = nz[w];
            while (zw) { int b = __builtin_ctzll(zw); S->q_tz[(w<<6)+b][tb] |= tbit; zw &= zw - 1; }
        }
    }
    S->raw_total += delta;
}

// Fast co-occurring qubit candidate table (pairs sharing at least 1 term!)
static int co_cnt[MAX_Q];
static int co_nbr[MAX_Q][256];

static void build_co_table(const State *S) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int q1 = 0; q1 < S->Q; q1++) {
        int cnt = 0;
        for (int q2 = 0; q2 < S->Q; q2++) {
            if (q1 == q2) continue;
            uint64_t ov = 0;
            for (int b = 0; b < S->B; b++) {
                ov |= (S->q_tx[q1][b] | S->q_tz[q1][b]) & (S->q_tx[q2][b] | S->q_tz[q2][b]);
                if (ov) break;
            }
            if (ov && cnt < 256) co_nbr[q1][cnt++] = q2;
        }
        co_cnt[q1] = cnt;
    }
}

static int clifford_steepest_polish(State *S, int max_rounds, int use_co_only) {
    int total_imp = 0;
    for (int r = 0; r < max_rounds; r++) {
        int best_d = 0, best_q1 = -1, best_q2 = -1, best_p1 = 0, best_p2 = 0;

        if (use_co_only) {
            if (r % 20 == 0) build_co_table(S);
            #pragma omp parallel
            {
                int ld = 0, lq1 = -1, lq2 = -1, lp1 = 0, lp2 = 0;
                #pragma omp for schedule(dynamic, 8)
                for (int q1 = 0; q1 < S->Q; q1++) {
                    int cc = co_cnt[q1];
                    for (int idx = 0; idx < cc; idx++) {
                        int q2 = co_nbr[q1][idx];
                        if (q2 <= q1) continue;
                        int p1, p2;
                        int d = eval_pair_all9(S, q1, q2, &p1, &p2);
                        if (d < ld) { ld = d; lq1 = q1; lq2 = q2; lp1 = p1; lp2 = p2; }
                    }
                }
                #pragma omp critical
                {
                    if (ld < best_d) { best_d = ld; best_q1 = lq1; best_q2 = lq2; best_p1 = lp1; best_p2 = lp2; }
                }
            }
        } else {
            #pragma omp parallel
            {
                int ld = 0, lq1 = -1, lq2 = -1, lp1 = 0, lp2 = 0;
                #pragma omp for schedule(dynamic, 4)
                for (int q1 = 0; q1 < S->Q; q1++) {
                    for (int q2 = q1 + 1; q2 < S->Q; q2++) {
                        int p1, p2;
                        int d = eval_pair_all9(S, q1, q2, &p1, &p2);
                        if (d < ld) { ld = d; lq1 = q1; lq2 = q2; lp1 = p1; lp2 = p2; }
                    }
                }
                #pragma omp critical
                {
                    if (ld < best_d) { best_d = ld; best_q1 = lq1; best_q2 = lq2; best_p1 = lp1; best_p2 = lp2; }
                }
            }
        }

        if (best_d < 0) {
            apply_clifford(S, best_q1, best_p1, best_q2, best_p2);
            total_imp -= best_d;
        } else {
            break;
        }
    }
    return total_imp;
}

static int majorana_polish(State *S) {
    int total_imp = 0;
    int improved = 1;
    while (improved) {
        improved = 0;
        for (int m = 0; m < S->M; m++) {
            int d = eval_p0_swap(S, m);
            if (d < 0) { apply_p0_swap(S, m); total_imp -= d; improved = 1; }
        }
        for (int p = 0; p < S->Q; p++) {
            int d = eval_maj_swap(S, 2*p, 2*p + 1);
            if (d < 0) { apply_maj_swap(S, 2*p, 2*p + 1); total_imp -= d; improved = 1; }
        }
        for (int y = 0; y < S->ly; y++) {
            for (int x = 0; x < S->lx; x++) {
                int u = y * S->lx + x;
                int nbrs[2], nn = 0;
                if (x + 1 < S->lx) nbrs[nn++] = u + 1;
                if (y + 1 < S->ly) nbrs[nn++] = u + S->lx;
                for (int ni = 0; ni < nn; ni++) {
                    int v = nbrs[ni];
                    if (S->mode == 1) {
                        for (int a = 0; a < 2; a++) {
                            for (int b = 0; b < 2; b++) {
                                int d = eval_maj_swap(S, 2*u + a, 2*v + b);
                                if (d < 0) { apply_maj_swap(S, 2*u + a, 2*v + b); total_imp -= d; improved = 1; }
                            }
                        }
                        int before = S->raw_total;
                        apply_maj_swap(S, 2*u, 2*v);
                        apply_maj_swap(S, 2*u + 1, 2*v + 1);
                        if (S->raw_total < before) {
                            total_imp += before - S->raw_total;
                            improved = 1;
                        } else {
                            apply_maj_swap(S, 2*u + 1, 2*v + 1);
                            apply_maj_swap(S, 2*u, 2*v);
                        }
                    } else {
                        for (int sp = 0; sp < 2; sp++) {
                            int p = 2*u + sp, q = 2*v + sp;
                            for (int a = 0; a < 2; a++) {
                                for (int b = 0; b < 2; b++) {
                                    int d = eval_maj_swap(S, 2*p + a, 2*q + b);
                                    if (d < 0) { apply_maj_swap(S, 2*p + a, 2*q + b); total_imp -= d; improved = 1; }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return total_imp;
}

static void save_json(const State *S, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) { perror("fopen"); return; }
    int N = 2 * S->lx * S->ly;
    fprintf(f, "{\"majoranas\":[");
    int first = 1;
    char xbuf[MAX_Q + 1], zbuf[MAX_Q + 1];
    xbuf[N] = 0; zbuf[N] = 0;

    if (S->mode == 1) {
        int sites = S->lx * S->ly;
        // Exact total parity P_0 = XOR_{m=0}^{2*sites-1} gamma_m^{(0)} on qubits 0..sites-1!
        // Multiplying ALL spin-1 Majoranas by P_0 guarantees 100% CAR anticommutation with ZERO extra term weight!
        uint64_t p0x[MAX_W] = {0}, p0z[MAX_W] = {0};
        for (int m = 0; m < S->M; m++) {
            for (int w = 0; w < S->W; w++) {
                p0x[w] ^= S->maj_x[m][w];
                p0z[w] ^= S->maj_z[m][w];
            }
        }
        for (int u = 0; u < sites; u++) {
            for (int sp = 0; sp < 2; sp++) {
                for (int ab = 0; ab < 2; ab++) {
                    int m = 2 * u + ab;
                    memset(xbuf, '0', N);
                    memset(zbuf, '0', N);
                    if (sp == 0) {
                        for (int q = 0; q < sites; q++) {
                            if ((S->maj_x[m][q >> 6] >> (q & 63)) & 1ULL) xbuf[q] = '1';
                            if ((S->maj_z[m][q >> 6] >> (q & 63)) & 1ULL) zbuf[q] = '1';
                        }
                    } else {
                        for (int q = 0; q < sites; q++) {
                            if ((p0x[q >> 6] >> (q & 63)) & 1ULL) xbuf[q] = '1';
                            if ((p0z[q >> 6] >> (q & 63)) & 1ULL) zbuf[q] = '1';
                            if ((S->maj_x[m][q >> 6] >> (q & 63)) & 1ULL) xbuf[sites + q] = '1';
                            if ((S->maj_z[m][q >> 6] >> (q & 63)) & 1ULL) zbuf[sites + q] = '1';
                        }
                    }
                    if (!first) fprintf(f, ",");
                    first = 0;
                    fprintf(f, "{\"x\":\"%s\",\"z\":\"%s\",\"sign\":0}", xbuf, zbuf);
                }
            }
        }
    } else {
        for (int m = 0; m < S->M; m++) {
            for (int q = 0; q < N; q++) {
                xbuf[q] = ((S->maj_x[m][q >> 6] >> (q & 63)) & 1ULL) ? '1' : '0';
                zbuf[q] = ((S->maj_z[m][q >> 6] >> (q & 63)) & 1ULL) ? '1' : '0';
            }
            if (!first) fprintf(f, ",");
            first = 0;
            fprintf(f, "{\"x\":\"%s\",\"z\":\"%s\",\"sign\":0}", xbuf, zbuf);
        }
    }
    fprintf(f, "]}\n");
    fclose(f);
}

static int load_state_from_json(State *S, const char *path) {
    static uint64_t rx[MAX_M][MAX_W], rz[MAX_M][MAX_W];
    int N_in = 0;
    if (!load_json_raw(path, &N_in, rx, rz)) return 0;
    if (S->mode == 2) {
        if (N_in != S->Q) return 0;
        memcpy(S->maj_x, rx, sizeof(S->maj_x));
        memcpy(S->maj_z, rz, sizeof(S->maj_z));
    } else {
        if (N_in != 2 * S->Q) return 0;
        memset(S->maj_x, 0, sizeof(S->maj_x));
        memset(S->maj_z, 0, sizeof(S->maj_z));
        for (int u = 0; u < S->Q; u++) {
            for (int ab = 0; ab < 2; ab++) {
                int src = 4 * u + ab, dst = 2 * u + ab;
                for (int q = 0; q < S->Q; q++) {
                    if ((rx[src][q >> 6] >> (q & 63)) & 1ULL) S->maj_x[dst][q >> 6] |= 1ULL << (q & 63);
                    if ((rz[src][q >> 6] >> (q & 63)) & 1ULL) S->maj_z[dst][q >> 6] |= 1ULL << (q & 63);
                }
            }
        }
    }
    rebuild_term_bitsets(S);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <lx> <ly> <mode:1|2> <init:-1..6> <seconds> <out_json> [seed] [in_json]\n", argv[0]);
        return 1;
    }
    int lx = atoi(argv[1]);
    int ly = atoi(argv[2]);
    int mode = atoi(argv[3]);
    int init_kind = atoi(argv[4]);
    double max_sec = atof(argv[5]);
    const char *out_json = argv[6];
    uint64_t rng = (argc >= 8) ? (uint64_t)atoll(argv[7]) : 0x123456789abcdef0ULL;
    const char *in_json = (argc >= 9 && strcmp(argv[8], "NONE") != 0) ? argv[8] : NULL;
    if (argc >= 10) perim_mode = atoi(argv[9]);

    double t0 = wall_time();
    build_workload(&S_cur, lx, ly, mode);
    if (init_kind == -1 && in_json) {
        if (!load_state_from_json(&S_cur, in_json)) {
            fprintf(stderr, "Failed to load %s\n", in_json);
            return 1;
        }
        printf("Loaded %s (mode=%d, Q=%d, T=%d): init weight=%d (mw=%d)\n",
               in_json, mode, S_cur.Q, S_cur.T, S_cur.raw_total * S_cur.mult, compute_maxweight(&S_cur));
    } else {
        init_encoding(&S_cur, init_kind, in_json);
        printf("Init hub%dx%d mode=%d init=%d (Q=%d, T=%d): weight=%d (mw=%d) CAR_OK=%d\n",
               lx, ly, mode, init_kind, S_cur.Q, S_cur.T, S_cur.raw_total * S_cur.mult, compute_maxweight(&S_cur), verify_car(&S_cur));
    }
    if (!verify_car(&S_cur)) { fprintf(stderr, "FATAL: Initial state violates CAR!\n"); return 3; }
    if (perim_mode > 0) {
        int pw = 0, pq = -1, pt = 0;
        for (int q = 0; q < S_cur.Q; q++) {
            int px = (S_cur.p0_x[q >> 6] >> (q & 63)) & 1ULL;
            int pz = (S_cur.p0_z[q >> 6] >> (q & 63)) & 1ULL;
            if (px || pz) { pw++; pq = q; pt = px | (pz << 1); }
        }
        if (pw == 1) {
            lock_p0_q = pq; lock_p0_t = pt;
            printf("LOCKED P_0: w(P_0)=1 on q=%d type=%d (perim_mode=%d)\n", pq, pt, perim_mode);
        } else {
            fprintf(stderr, "WARNING: init does not have w(P_0)==1 (pw=%d)!\n", pw);
        }
    }
    fflush(stdout);

    S_best = S_cur;
    save_json(&S_best, out_json);

    int use_co_polish = (S_cur.Q >= 512);
    for (int outer = 0; outer < 12; outer++) {
        int imp_c = clifford_steepest_polish(&S_cur, 2000, use_co_polish);
        int imp_m = majorana_polish(&S_cur);
        if (S_cur.raw_total < S_best.raw_total) {
            S_best = S_cur;
            save_json(&S_best, out_json);
        }
        printf("  [Polish %d t=%.1fs] weight=%d (mw=%d) [cliff=-%d, maj=-%d]\n",
               outer, wall_time() - t0, S_cur.raw_total * S_cur.mult, compute_maxweight(&S_cur),
               imp_c * S_cur.mult, imp_m * S_cur.mult);
        fflush(stdout);
        if (imp_c == 0 && imp_m == 0) break;
        if (wall_time() - t0 > max_sec) break;
    }

    // Locality-guided SA + non-resetting ILS!
    int iter = 0, stag = 0;
    int sa_steps = (S_cur.Q <= 64) ? 200000 : (S_cur.Q <= 256 ? 120000 : 60000);
    while (wall_time() - t0 < max_sec) {
        iter++;
        if (stag >= 4) { S_cur = S_best; stag = 0; }
        build_co_table(&S_cur);

        double T_start = (iter % 3 == 0) ? 3.5 : ((iter % 3 == 1) ? 1.8 : 0.9);
        double T_end = 0.05;
        int acc = 0;
        for (int step = 0; step < sa_steps; step++) {
            double frac = (double)step / (double)sa_steps;
            double temp = T_start * pow(T_end / T_start, frac);
            uint64_t r = xorshift64(&rng);
            int mv = r & 15;
            if (mv < 10) {
                // 80% co-occurring qubit pair, 20% random pair!
                int q1 = xorshift64(&rng) % S_cur.Q;
                int q2;
                if (co_cnt[q1] > 0 && ((r >> 4) & 7) < 6) {
                    q2 = co_nbr[q1][xorshift64(&rng) % co_cnt[q1]];
                } else {
                    q2 = xorshift64(&rng) % (S_cur.Q - 1);
                    if (q2 >= q1) q2++;
                }
                int p1, p2, d;
                if (mv < 3) {
                    d = eval_pair_all9(&S_cur, q1, q2, &p1, &p2);
                } else {
                    p1 = 1 + (xorshift64(&rng) % 3);
                    p2 = 1 + (xorshift64(&rng) % 3);
                    d = eval_pair_one(&S_cur, q1, p1, q2, p2);
                }
                if (d <= 0 || urand(&rng) < exp(-(double)d / temp)) {
                    apply_clifford(&S_cur, q1, p1, q2, p2);
                    acc++;
                }
            } else if (mv < 14) {
                if (mv == 13) {
                    // P_0 swap!
                    int m = xorshift64(&rng) % S_cur.M;
                    int d = eval_p0_swap(&S_cur, m);
                    if (d <= 0 || urand(&rng) < exp(-(double)d / temp)) {
                        apply_p0_swap(&S_cur, m);
                        acc++;
                    }
                    continue;
                }
                // Local or random Majorana swap (supports BOTH mode=1 and mode=2 2D grids + cross-spin!)
                int m1 = xorshift64(&rng) % S_cur.M;
                int m2;
                int sub = (r >> 4) & 3;
                if (sub == 0) {
                    m2 = m1 ^ 1;
                } else if (sub <= 2) {
                    int sites = S_cur.lx * S_cur.ly;
                    int u = (S_cur.mode == 1) ? (m1 >> 1) : (m1 >> 2);
                    int sp = (S_cur.mode == 1) ? 0 : ((m1 >> 1) & 1);
                    int x = u % S_cur.lx, y = u / S_cur.lx;
                    int dir = (r >> 6) & 3;
                    int nx = x + (dir == 0 ? 1 : (dir == 1 ? -1 : 0));
                    int ny = y + (dir == 2 ? 1 : (dir == 3 ? -1 : 0));
                    if (S_cur.mode == 2 && ((r >> 10) & 3) == 0) {
                        // Cross-spin same-site Majorana swap!
                        m2 = 4 * u + 2 * (sp ^ 1) + ((r >> 8) & 1);
                    } else if (nx >= 0 && nx < S_cur.lx && ny >= 0 && ny < S_cur.ly) {
                        int v = ny * S_cur.lx + nx;
                        m2 = (S_cur.mode == 1) ? (2 * v + ((r >> 8) & 1)) : (4 * v + 2 * sp + ((r >> 8) & 1));
                    } else {
                        m2 = m1 ^ 1;
                    }
                    (void)sites;
                } else {
                    m2 = xorshift64(&rng) % S_cur.M;
                }
                if (m1 != m2) {
                    int d = eval_maj_swap(&S_cur, m1, m2);
                    if (d <= 0 || urand(&rng) < exp(-(double)d / temp)) {
                        apply_maj_swap(&S_cur, m1, m2);
                        acc++;
                    }
                }
            } else {
                // Local neighbor site swap (BOTH mode=1 and mode=2!)
                int sites = S_cur.lx * S_cur.ly;
                int u = xorshift64(&rng) % sites;
                int x = u % S_cur.lx, y = u / S_cur.lx;
                int dir = (r >> 4) & 3;
                int nx = x + (dir == 0 ? 1 : (dir == 1 ? -1 : 0));
                int ny = y + (dir == 2 ? 1 : (dir == 3 ? -1 : 0));
                if (nx >= 0 && nx < S_cur.lx && ny >= 0 && ny < S_cur.ly) {
                    int v = ny * S_cur.lx + nx;
                    int before = S_cur.raw_total;
                    if (S_cur.mode == 1) {
                        apply_maj_swap(&S_cur, 2*u, 2*v);
                        apply_maj_swap(&S_cur, 2*u + 1, 2*v + 1);
                        int d = S_cur.raw_total - before;
                        if (d <= 0 || urand(&rng) < exp(-(double)d / temp)) { acc++; }
                        else { apply_maj_swap(&S_cur, 2*u + 1, 2*v + 1); apply_maj_swap(&S_cur, 2*u, 2*v); }
                    } else {
                        int sp = (r >> 6) & 1;
                        int pu = 2*u + sp, pv = 2*v + sp;
                        apply_maj_swap(&S_cur, 2*pu, 2*pv);
                        apply_maj_swap(&S_cur, 2*pu + 1, 2*pv + 1);
                        int d = S_cur.raw_total - before;
                        if (d <= 0 || urand(&rng) < exp(-(double)d / temp)) { acc++; }
                        else { apply_maj_swap(&S_cur, 2*pu + 1, 2*pv + 1); apply_maj_swap(&S_cur, 2*pu, 2*pv); }
                    }
                }
            }
            if (S_cur.raw_total < S_best.raw_total) {
                S_best = S_cur;
                save_json(&S_best, out_json);
                stag = 0;
            }
        }
        clifford_steepest_polish(&S_cur, 500, use_co_polish);
        majorana_polish(&S_cur);
        clifford_steepest_polish(&S_cur, 500, use_co_polish);
        if (S_cur.raw_total < S_best.raw_total) {
            S_best = S_cur;
            save_json(&S_best, out_json);
            stag = 0;
            printf("  *** [ILS %d t=%.1fs] NEW BEST weight=%d (mw=%d) [acc=%d] ***\n",
                   iter, wall_time() - t0, S_best.raw_total * S_best.mult, compute_maxweight(&S_best), acc);
        } else {
            stag++;
            if (iter % 2 == 0) {
                printf("  [ILS %d t=%.1fs] cur=%d best=%d (mw=%d) [acc=%d]\n",
                       iter, wall_time() - t0, S_cur.raw_total * S_cur.mult,
                       S_best.raw_total * S_best.mult, compute_maxweight(&S_best), acc);
            }
        }
        fflush(stdout);
    }

    int ok = verify_car(&S_best);
    printf("DONE hub%dx%d: best_weight=%d (mw=%d), CAR_OK=%d, elapsed=%.1fs -> %s\n",
           lx, ly, S_best.raw_total * S_best.mult, compute_maxweight(&S_best), ok, wall_time() - t0, out_json);
    return ok ? 0 : 2;
}
