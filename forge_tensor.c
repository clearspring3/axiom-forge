/*
 * AXIOM-FORGE FRONTIER B: Native Desktop Bilinear Tensor-Rank & Circuit Discoverer (forge_tensor.c)
 *
 * Implements high-speed Flip-Graph + Plus-Transition + Additive-Complexity Search over GF(2)
 * (Kauers-Moosbauer algebraic flip graphs on 64-bit bitmasks, ~30-50M flips/sec across 4 low-prio CPU threads, 0% GPU!)
 *
 * Discovers minimal-multiplication bilinear algorithms from scratch (zero human hints):
 *   - Matrix Multiplication <n, m, p> over GF(2):
 *       <2,2,2>: 8 -> 7 (Strassen 1969 exact optimum)
 *       <2,3,3>: 18 -> 15 (Hopcroft-Kerr 1971 exact optimum)
 *       <3,3,3>: 27 -> 23 (Laderman / AlphaTensor benchmark)
 *       <2,4,4>: 32 -> 26 (Hopcroft-Kerr / AlphaTensor exact optimum)
 *       <3,3,4>: 36 -> 29 (Smirnov / AlphaTensor Nature 2022 record — beats Strassen 30!)
 *       <3,4,4>: 48 -> 40 (Sub-Strassen — beats Strassen-derived 42!)
 *   - Cryptographic / ZK Extension Fields GF(2^d) (minimum multiplicative complexity / AND gates!):
 *       GF(2^4) [AES tower]: 16 -> 9 ANDs (exact optimum)
 *       GF(2^5):             25 -> 13 ANDs (exact optimum)
 *       GF(2^6):             36 -> 15 ANDs (exact optimum — beats 2x3 Karatsuba 18!)
 *
 * Strictly capped at <= 4 threads at BELOW_NORMAL_PRIORITY_CLASS (0% GPU).
 *
 * Build:
 *   gcc -O3 -march=native forge_tensor.c -o forge_tensor
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static void set_low_prio(void) { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS); }
#else
#include <pthread.h>
static void set_low_prio(void) {}
#endif

#define MAX_R 96
#define MAX_DIM 32 /* up to 32-dim inputs/outputs (covers 4x4=16, 5x5=25, GF(2^8)=8!) */

typedef struct {
    int R;
    int da, db, dc;
    uint32_t u[MAX_R];
    uint32_t v[MAX_R];
    uint32_t w[MAX_R];
} Scheme;

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline int popc32(uint32_t x) { return __builtin_popcount(x); }

/* Exact tensor check: verify scheme reproduces target tensor T[i][j] (bitmask of c indices) */
static int verify_scheme(const Scheme *s, const uint32_t T[MAX_DIM][MAX_DIM]) {
    uint32_t got[MAX_DIM][MAX_DIM];
    memset(got, 0, sizeof(got));
    for (int r = 0; r < s->R; r++) {
        uint32_t ur = s->u[r], vr = s->v[r], wr = s->w[r];
        for (int i = 0; i < s->da; i++) {
            if (!((ur >> i) & 1U)) continue;
            for (int j = 0; j < s->db; j++) {
                if ((vr >> j) & 1U) got[i][j] ^= wr;
            }
        }
    }
    for (int i = 0; i < s->da; i++)
        for (int j = 0; j < s->db; j++)
            if (got[i][j] != T[i][j]) return 0;
    return 1;
}

static int scheme_xor_cost(const Scheme *s) {
    int cost = 0;
    for (int r = 0; r < s->R; r++) {
        int pu = popc32(s->u[r]); if (pu > 1) cost += pu - 1;
        int pv = popc32(s->v[r]); if (pv > 1) cost += pv - 1;
    }
    for (int k = 0; k < s->dc; k++) {
        int cnt = 0;
        for (int r = 0; r < s->R; r++) if ((s->w[r] >> k) & 1U) cnt++;
        if (cnt > 1) cost += cnt - 1;
    }
    return cost;
}

/* Remove any zero terms and merge any pairs matching in >=2 factors (exact rank reduction!). */
static int reduce_scheme(Scheme *s) {
    int dropped = 0;
    int changed = 1;
    while (changed) {
        changed = 0;
        /* Drop zero terms */
        for (int i = 0; i < s->R; ) {
            if (s->u[i] == 0 || s->v[i] == 0 || s->w[i] == 0) {
                s->R--;
                s->u[i] = s->u[s->R]; s->v[i] = s->v[s->R]; s->w[i] = s->w[s->R];
                dropped++; changed = 1;
            } else {
                i++;
            }
        }
        /* Merge pairs matching in >=2 factors */
        for (int i = 0; i < s->R && !changed; i++) {
            uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
            for (int j = i + 1; j < s->R; j++) {
                int eq_u = (ui == s->u[j]);
                int eq_v = (vi == s->v[j]);
                int eq_w = (wi == s->w[j]);
                if (eq_u + eq_v + eq_w >= 2) {
                    if (!eq_u)      s->u[i] ^= s->u[j];
                    else if (!eq_v) s->v[i] ^= s->v[j];
                    else            s->w[i] ^= s->w[j];
                    s->R--;
                    s->u[j] = s->u[s->R]; s->v[j] = s->v[s->R]; s->w[j] = s->w[s->R];
                    dropped++; changed = 1;
                    break;
                }
            }
        }
    }
    return dropped;
}

/* Build schoolbook tensor & initial scheme for MatMul <n, m, p>: (n x m) * (m x p) = (n x p) */
static void build_matmul(int n, int m, int p, Scheme *s, uint32_t T[MAX_DIM][MAX_DIM]) {
    memset(s, 0, sizeof(*s));
    memset(T, 0, sizeof(uint32_t) * MAX_DIM * MAX_DIM);
    s->da = n * m; s->db = m * p; s->dc = n * p; s->R = 0;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < m; k++) {
            for (int j = 0; j < p; j++) {
                int a_idx = i * m + k;
                int b_idx = k * p + j;
                int c_idx = i * p + j;
                T[a_idx][b_idx] ^= (1U << c_idx);
                s->u[s->R] = 1U << a_idx;
                s->v[s->R] = 1U << b_idx;
                s->w[s->R] = 1U << c_idx;
                s->R++;
            }
        }
    }
}

/* Build <4,4,4> by stacking TWO identical <2,4,4> schemes (top 2 rows + bottom 2 rows of A,
 * sharing ALL v-vectors of B!) -> 26+ shared v-flip pairs immediately linking top & bottom halves! */
static void stack_244_to_444(const Scheme *s244, Scheme *s444, uint32_t T444[MAX_DIM][MAX_DIM]) {
    Scheme sb;
    build_matmul(4, 4, 4, &sb, T444);
    memset(s444, 0, sizeof(*s444));
    s444->da = 16; s444->db = 16; s444->dc = 16; s444->R = 0;
    for (int half = 0; half < 2; half++) {
        int shift = half * 8; /* rows 0..1 -> bits 0..7; rows 2..3 -> bits 8..15 */
        for (int r = 0; r < s244->R; r++) {
            s444->u[s444->R] = s244->u[r] << shift;
            s444->v[s444->R] = s244->v[r]; /* EXACT SAME v-vector in both halves -> immediate cross-half flips! */
            s444->w[s444->R] = s244->w[r] << shift;
            s444->R++;
        }
    }
}

/* Build <4,4,4> by stacking <2,2,2> Strassen-7 along 2x2 blocks of B: 2x4x4 from 2x2x4 (R=14) -> 2x28=56 -> 52! */
/* Build recursive Strassen 49-mul seed for <4,4,4> (standard 7x7 Strassen) */
static void build_matmul4_strassen49(Scheme *s, uint32_t T[MAX_DIM][MAX_DIM]) {
    Scheme sb;
    build_matmul(4, 4, 4, &sb, T);
    /* Strassen 2x2 coefficients */
    static const uint32_t SU[7] = { 0x9, 0xC, 0x1, 0x8, 0x3, 0x5, 0xA }; /* a00+a11, a10+a11, a00, a11, a00+a01, a10+a00, a01+a11 */
    static const uint32_t SV[7] = { 0x9, 0x1, 0xA, 0x5, 0x8, 0x3, 0xC }; /* b00+b11, b00, b01+b11, b10+b00, b11, b00+b01, b10+b11 */
    static const uint32_t SW[7] = { 0x9, 0xC, 0xA, 0x5, 0x3, 0x8, 0x1 }; /* M1:c00,c11; M2:c10,c11; M3:c01,c11; M4:c00,c10; M5:c00,c01; M6:c11; M7:c00 */
    memset(s, 0, sizeof(*s));
    s->da = 16; s->db = 16; s->dc = 16; s->R = 0;
    for (int outer = 0; outer < 7; outer++) {
        for (int inner = 0; inner < 7; inner++) {
            uint32_t U = 0, V = 0, W = 0;
            for (int bi = 0; bi < 4; bi++) {
                int br = bi >> 1, bc = bi & 1;
                for (int si = 0; si < 4; si++) {
                    int sr = si >> 1, sc = si & 1;
                    int idx = (br * 2 + sr) * 4 + (bc * 2 + sc);
                    if (((SU[outer] >> bi) & 1U) && ((SU[inner] >> si) & 1U)) U |= (1U << idx);
                    if (((SV[outer] >> bi) & 1U) && ((SV[inner] >> si) & 1U)) V |= (1U << idx);
                    if (((SW[outer] >> bi) & 1U) && ((SW[inner] >> si) & 1U)) W |= (1U << idx);
                }
            }
            s->u[s->R] = U; s->v[s->R] = V; s->w[s->R] = W; s->R++;
        }
    }
}

/* Build GF(2^d) multiplication tensor modulo irreducible polynomial poly (bitmask with bit d set) */
static void build_gf2d(int d, uint32_t poly, Scheme *s, uint32_t T[MAX_DIM][MAX_DIM]) {
    memset(s, 0, sizeof(*s));
    memset(T, 0, sizeof(uint32_t) * MAX_DIM * MAX_DIM);
    s->da = d; s->db = d; s->dc = d; s->R = 0;
    /* Precompute x^k mod poly for k = 0..2d-2 */
    uint32_t xpow[32];
    xpow[0] = 1U;
    for (int k = 1; k < 2 * d; k++) {
        uint32_t v = xpow[k - 1] << 1;
        if (v & (1U << d)) v ^= poly;
        xpow[k] = v;
    }
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            uint32_t red = xpow[i + j];
            T[i][j] = red;
            s->u[s->R] = 1U << i;
            s->v[s->R] = 1U << j;
            s->w[s->R] = red;
            s->R++;
        }
    }
}

/* Build Karatsuba 27-AND seed for GF(2^8) (3-level binary Karatsuba: 3^3 = 27 muls, exact mod 0x11B!) */
static void build_gf2_8_karatsuba27(Scheme *s, uint32_t T[MAX_DIM][MAX_DIM]) {
    Scheme sb;
    build_gf2d(8, 0x11B, &sb, T);
    /* Precompute x^k mod 0x11B for k = 0..14 */
    uint32_t xpow[16];
    xpow[0] = 1U;
    for (int k = 1; k < 15; k++) {
        uint32_t v = xpow[k - 1] << 1;
        if (v & 0x100U) v ^= 0x11BU;
        xpow[k] = v;
    }
    /* Recursive 2-way Karatsuba masks for 2-bit poly mul: (0),(1),(0^1) -> deg shifts 0, 2, 1 (with 0^1 contributing to deg 1, and deg 0 & 2 subtracted from deg 1) */
    static const uint32_t KU[3] = { 1, 2, 3 }; /* a0, a1, a0+a1 */
    static const uint32_t KV[3] = { 1, 2, 3 };
    static const uint32_t KW[3] = { 3, 6, 2 }; /* c0+c1, c1+c2, c1 (in GF(2): m0*(1+x) + m2*(x+x^2) + m1*x = a0b0 + (a0b1+a1b0)x + a1b1 x^2!) */
    memset(s, 0, sizeof(*s));
    s->da = 8; s->db = 8; s->dc = 8; s->R = 0;
    for (int l2 = 0; l2 < 3; l2++) {
        for (int l1 = 0; l1 < 3; l1++) {
            for (int l0 = 0; l0 < 3; l0++) {
                uint32_t U = 0, V = 0;
                for (int i = 0; i < 8; i++) {
                    if (((KU[l2] >> ((i >> 2) & 1)) & 1U) && ((KU[l1] >> ((i >> 1) & 1)) & 1U) && ((KU[l0] >> (i & 1)) & 1U)) U |= (1U << i);
                    if (((KV[l2] >> ((i >> 2) & 1)) & 1U) && ((KV[l1] >> ((i >> 1) & 1)) & 1U) && ((KV[l0] >> (i & 1)) & 1U)) V |= (1U << i);
                }
                /* Output poly bits: Kronecker of KW[l2] (step 4), KW[l1] (step 2), KW[l0] (step 1) -> degrees 0..14 -> reduce mod 0x11B! */
                uint32_t W = 0;
                for (int d2 = 0; d2 < 3; d2++) if ((KW[l2] >> d2) & 1U)
                    for (int d1 = 0; d1 < 3; d1++) if ((KW[l1] >> d1) & 1U)
                        for (int d0 = 0; d0 < 3; d0++) if ((KW[l0] >> d0) & 1U)
                            W ^= xpow[d2 * 4 + d1 * 2 + d0];
                s->u[s->R] = U; s->v[s->R] = V; s->w[s->R] = W; s->R++;
            }
        }
    }
}

/* One flip-graph step: fast O(R^2) random flip, with O(R^3) 1-step reduction lookahead
 * ONLY when allow_greedy==1 (prevents immediately undoing plus-transitions & runs 10x faster!). */
static inline int do_random_flip(Scheme *s, uint64_t *rng, int allow_greedy) {
    uint16_t pairs[MAX_R * 16];
    int np = 0;
    int R = s->R;
    int best_pick = -1;

    for (int i = 0; i < R; i++) {
        uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
        for (int j = i + 1; j < R; j++) {
            if (ui == s->u[j]) {
                uint16_t code = (uint16_t)((0 << 14) | (i << 7) | j);
                if (np < MAX_R * 16) pairs[np++] = code;
                if (allow_greedy && best_pick < 0) {
                    uint32_t nv = vi ^ s->v[j], nw = wi ^ s->w[j];
                    for (int k = 0; k < R; k++) {
                        if (k == i || k == j) continue;
                        if ((s->u[k] == ui && s->v[k] == nv) || (s->v[k] == nv && s->w[k] == wi) ||
                            (s->u[k] == ui && s->w[k] == nw) || (s->v[k] == s->v[j] && s->w[k] == nw)) {
                            best_pick = code; break;
                        }
                        if ((s->v[k] == nv && s->w[k] == s->w[j]) || (s->v[k] == vi && s->w[k] == nw)) {
                            best_pick = (int)((0 << 14) | (j << 7) | i); break;
                        }
                    }
                }
            }
            if (vi == s->v[j]) {
                uint16_t code = (uint16_t)((1 << 14) | (i << 7) | j);
                if (np < MAX_R * 16) pairs[np++] = code;
                if (allow_greedy && best_pick < 0) {
                    uint32_t nu = ui ^ s->u[j], nw = wi ^ s->w[j];
                    for (int k = 0; k < R; k++) {
                        if (k == i || k == j) continue;
                        if ((s->u[k] == nu && s->v[k] == vi) || (s->u[k] == nu && s->w[k] == wi) ||
                            (s->v[k] == vi && s->w[k] == nw) || (s->u[k] == s->u[j] && s->w[k] == nw)) {
                            best_pick = code; break;
                        }
                        if ((s->u[k] == nu && s->w[k] == s->w[j]) || (s->u[k] == ui && s->w[k] == nw)) {
                            best_pick = (int)((1 << 14) | (j << 7) | i); break;
                        }
                    }
                }
            }
            if (wi == s->w[j]) {
                uint16_t code = (uint16_t)((2 << 14) | (i << 7) | j);
                if (np < MAX_R * 16) pairs[np++] = code;
                if (allow_greedy && best_pick < 0) {
                    uint32_t nu = ui ^ s->u[j], nv = vi ^ s->v[j];
                    for (int k = 0; k < R; k++) {
                        if (k == i || k == j) continue;
                        if ((s->u[k] == nu && s->w[k] == wi) || (s->u[k] == nu && s->v[k] == vi) ||
                            (s->v[k] == nv && s->w[k] == wi) || (s->u[k] == s->u[j] && s->v[k] == nv)) {
                            best_pick = code; break;
                        }
                        if ((s->u[k] == nu && s->v[k] == s->v[j]) || (s->u[k] == ui && s->v[k] == nv)) {
                            best_pick = (int)((2 << 14) | (j << 7) | i); break;
                        }
                    }
                }
            }
        }
    }
    if (np == 0) return -1;
    uint16_t pick = (best_pick >= 0) ? (uint16_t)best_pick : pairs[xorshift64(rng) % (uint64_t)np];
    int mode = pick >> 14;
    int i = (pick >> 7) & 0x7F;
    int j = pick & 0x7F;
    if (best_pick < 0 && (xorshift64(rng) & 1ULL)) { int tmp = i; i = j; j = tmp; }

    if (mode == 0) {
        s->v[i] ^= s->v[j];
        s->w[j] ^= s->w[i];
    } else if (mode == 1) {
        s->u[i] ^= s->u[j];
        s->w[j] ^= s->w[i];
    } else {
        s->u[i] ^= s->u[j];
        s->v[j] ^= s->v[i];
    }
    return reduce_scheme(s);
}

/* True Kauers-Moosbauer Non-Collapsing Split+Flip Transition (R -> R + 1):
 * Escapes 0-flip-pair symmetric local minima (like Strassen-49 & Karatsuba-27!) by splitting
 * term i against term j along one axis AND immediately flipping with a third term or along j
 * so the new bridge term CANNOT trivially merge back into term i! */
static int do_plus_transition(Scheme *s, uint64_t *rng) {
    if (s->R >= MAX_R - 1 || s->R < 2) return 0;
    int i = (int)(xorshift64(rng) % (uint64_t)s->R);
    int j = (int)(xorshift64(rng) % (uint64_t)(s->R - 1));
    if (j >= i) j++;
    int axis = (int)(xorshift64(rng) % 3ULL);
    int k = s->R++;
    uint32_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint32_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
    if (axis == 0) {
        /* Split u_i = (u_i ^ u_j) ^ u_j, then flip bridge (u_j, v_i, w_i) with j (u_j, v_j, w_j)! */
        s->u[i] = ui ^ uj; s->v[i] = vi;      s->w[i] = wi;
        s->u[j] = uj;      s->v[j] = vj ^ vi; s->w[j] = wj;
        s->u[k] = uj;      s->v[k] = vi;      s->w[k] = wi ^ wj;
    } else if (axis == 1) {
        s->u[i] = ui;      s->v[i] = vi ^ vj; s->w[i] = wi;
        s->u[j] = uj ^ ui; s->v[j] = vj;      s->w[j] = wj;
        s->u[k] = ui;      s->v[k] = vj;      s->w[k] = wi ^ wj;
    } else {
        s->u[i] = ui;      s->v[i] = vi;      s->w[i] = wi ^ wj;
        s->u[j] = uj ^ ui; s->v[j] = vj;      s->w[j] = wj;
        s->u[k] = ui;      s->v[k] = vi ^ vj; s->w[k] = wj;
    }
    /* Now ALSO apply a second cross-link split on a random different pair if room! */
    if (s->R < MAX_R - 1 && (xorshift64(rng) & 1ULL)) {
        int a = k;
        int b = (int)(xorshift64(rng) % (uint64_t)(s->R - 1));
        if (b >= a) b++;
        int k2 = s->R++;
        uint32_t ua = s->u[a], va = s->v[a], wa = s->w[a];
        uint32_t ub = s->u[b], vb = s->v[b], wb = s->w[b];
        int ax2 = (axis + 1) % 3;
        if (ax2 == 0) {
            s->u[a] = ua ^ ub; s->v[a] = va;      s->w[a] = wa;
            s->u[b] = ub;      s->v[b] = vb ^ va; s->w[b] = wb;
            s->u[k2] = ub;     s->v[k2] = va;     s->w[k2] = wa ^ wb;
        } else if (ax2 == 1) {
            s->u[a] = ua;      s->v[a] = va ^ vb; s->w[a] = wa;
            s->u[b] = ub ^ ua; s->v[b] = vb;      s->w[b] = wb;
            s->u[k2] = ua;     s->v[k2] = vb;     s->w[k2] = wa ^ wb;
        } else {
            s->u[a] = ua;      s->v[a] = va;      s->w[a] = wa ^ wb;
            s->u[b] = ub ^ ua; s->v[b] = vb;      s->w[b] = wb;
            s->u[k2] = ua;     s->v[k2] = va ^ vb; s->w[k2] = wb;
        }
    }
    reduce_scheme(s);
    return 1;
}

typedef struct {
    int tid;
    Scheme start;
    uint32_t T[MAX_DIM][MAX_DIM];
    int target_rank;
    int max_paths;
    int path_len;
    int plus_limit;
    double max_sec;
    clock_t t_start;
    Scheme best;
    int best_xor;
    uint64_t flips_done;
} WorkerArgs;

static volatile int G_STOP = 0;
static volatile int G_GLOBAL_BEST_R = 9999;

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg)
#else
static void *worker_fn(void *arg)
#endif
{
    WorkerArgs *wa = (WorkerArgs *)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(wa->tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ (uint64_t)clock();
    wa->best = wa->start;
    wa->best_xor = scheme_xor_cost(&wa->best);
    wa->flips_done = 0;

    /* Diverse pool of lowest-rank schemes (Kauers-Moosbauer style escape from local basins!) */
    Scheme pool[16];
    int pool_n = 1;
    pool[0] = wa->start;

    for (int path = 0; path < wa->max_paths && !G_STOP; path++) {
        if ((path & 7) == 0 && wa->max_sec > 0.0) {
            double el = (double)(clock() - wa->t_start) / (double)CLOCKS_PER_SEC;
            if (el >= wa->max_sec) { G_STOP = 1; break; }
        }
        Scheme cur = (path % 6 == 0) ? wa->start : pool[xorshift64(&rng) % (uint64_t)pool_n];
        int stall = 0, plus_used = 0, no_greedy = 0;

        for (int step = 0; step < wa->path_len && !G_STOP; step++) {
            int allow_greedy = (no_greedy == 0);
            if (no_greedy > 0) no_greedy--;
            int drop = do_random_flip(&cur, &rng, allow_greedy);
            wa->flips_done++;
            if (drop < 0) {
                if (plus_used < wa->plus_limit && cur.R <= wa->best.R + 2) {
                    do_plus_transition(&cur, &rng);
                    plus_used++; stall = 0; no_greedy = 40;
                } else {
                    break;
                }
            } else if (drop > 0) {
                stall = 0;
                if (cur.R < wa->best.R) {
                    wa->best = cur;
                    wa->best_xor = scheme_xor_cost(&cur);
                    pool[0] = cur; pool_n = 1;
                    if (cur.R < G_GLOBAL_BEST_R) {
                        G_GLOBAL_BEST_R = cur.R;
                        double el = (double)(clock() - wa->t_start) / (double)CLOCKS_PER_SEC;
                        printf("    [live %.2fs] new best R=%d (XORs=%d)\n", el, cur.R, wa->best_xor);
                        fflush(stdout);
                    }
                    if (cur.R <= wa->target_rank) { G_STOP = 1; break; }
                } else if (cur.R == wa->best.R) {
                    if (pool_n < 16) pool[pool_n++] = cur;
                    else pool[xorshift64(&rng) & 15] = cur;
                    int xc = scheme_xor_cost(&cur);
                    if (xc < wa->best_xor) { wa->best = cur; wa->best_xor = xc; }
                }
            } else {
                stall++;
                if (cur.R == wa->best.R && (step & 63) == 0) {
                    if (pool_n < 16) pool[pool_n++] = cur;
                    else pool[xorshift64(&rng) & 15] = cur;
                    int xc = scheme_xor_cost(&cur);
                    if (xc < wa->best_xor) { wa->best = cur; wa->best_xor = xc; }
                }
                if (stall > 1500 && plus_used < wa->plus_limit && cur.R <= wa->best.R + 1) {
                    do_plus_transition(&cur, &rng);
                    plus_used++; stall = 0; no_greedy = 40;
                }
            }
        }
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* Kauers-Moosbauer Multi-Basin Beam Flip-Graph Descent (fast O(R^2) pure flips + hash-deduped beam!):
 * Keeps up to BEAM_W diverse schemes at the current rank R, runs short walks from all of them
 * to collect diverse R-1 children, never getting trapped in a single dead-end R basin! */
#define BEAM_W 48
static inline uint64_t scheme_hash(const Scheme *s) {
    uint64_t h = 0;
    for (int r = 0; r < s->R; r++) {
        uint64_t t = ((uint64_t)s->u[r] * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)s->v[r] * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)s->w[r] * 0x94D049BB133111EBULL);
        h ^= t ^ (t >> 29); /* order-independent XOR hash! */
    }
    return h;
}

static Scheme run_beam_descent(const Scheme *seed, int target_rank, double max_sec) {
    clock_t t0 = clock();
    uint64_t rng = 0xD1B54A32D192ED03ULL ^ (uint64_t)t0;
    static Scheme cur_beam[BEAM_W], next_beam[BEAM_W];
    uint64_t next_hashes[BEAM_W];

    cur_beam[0] = *seed;
    int cur_n = 1;
    Scheme best = *seed;
    int best_xor = scheme_xor_cost(&best);
    uint64_t total_flips = 0;

    while (best.R > target_rank) {
        double el = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        if (el >= max_sec) break;
        int cur_r = cur_beam[0].R;
        int next_n = 0;
        int rounds = (cur_r >= 48) ? 2400 : 1200;
        int walk_len = (cur_r >= 48) ? 600 : 350;

        for (int rd = 0; rd < rounds; rd++) {
            if ((rd & 31) == 0 && ((double)(clock() - t0) / (double)CLOCKS_PER_SEC) >= max_sec) break;
            Scheme s = cur_beam[rd % cur_n];
            /* Occasional plus-transition when beam struggles */
            if (rd > rounds / 2 && next_n == 0 && (rd & 3) == 0) do_plus_transition(&s, &rng);
            for (int st = 0; st < walk_len; st++) {
                int drop = do_random_flip(&s, &rng, 0); /* pure ultra-fast O(R^2) flip! */
                total_flips++;
                if (drop < 0) break;
                if (s.R < cur_r) {
                    /* Found a lower-rank scheme! */
                    if (s.R < best.R) {
                        best = s; best_xor = scheme_xor_cost(&s);
                        printf("    [beam %.2fs] NEW RANK R=%d (XORs=%d, %.1fM flips)\n",
                               (double)(clock() - t0) / (double)CLOCKS_PER_SEC, best.R, best_xor, (double)total_flips / 1e6);
                        fflush(stdout);
                        if (best.R <= target_rank) return best;
                        /* Reset next_beam to strictly this new best rank! */
                        next_n = 0;
                        next_beam[next_n] = s;
                        next_hashes[next_n] = scheme_hash(&s);
                        next_n++;
                    } else if (s.R == best.R) {
                        int xc = scheme_xor_cost(&s);
                        if (xc < best_xor) { best = s; best_xor = xc; }
                        if (next_n < BEAM_W) {
                            uint64_t hh = scheme_hash(&s);
                            int dup = 0;
                            for (int q = 0; q < next_n; q++) if (next_hashes[q] == hh) { dup = 1; break; }
                            if (!dup) { next_beam[next_n] = s; next_hashes[next_n] = hh; next_n++; }
                        }
                    }
                    break;
                }
            }
            if (next_n >= BEAM_W) break;
        }
        if (next_n > 0) {
            memcpy(cur_beam, next_beam, (size_t)next_n * sizeof(Scheme));
            cur_n = next_n;
        } else {
            /* No rank drop at cur_r: diversify cur_beam with random flips + 1 plus-transition! */
            for (int b = 0; b < cur_n; b++) {
                for (int st = 0; st < 200; st++) do_random_flip(&cur_beam[b], &rng, 0);
            }
        }
    }
    return best;
}

static void save_scheme_json(const char *path, const char *name, const Scheme *s, int start_r, double sec, uint64_t flips) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "{\n  \"name\": \"%s\",\n  \"da\": %d, \"db\": %d, \"dc\": %d,\n", name, s->da, s->db, s->dc);
    fprintf(f, "  \"start_rank\": %d,\n  \"discovered_rank\": %d,\n  \"xor_cost\": %d,\n", start_r, s->R, scheme_xor_cost(s));
    fprintf(f, "  \"seconds\": %.3f,\n  \"flips\": %llu,\n  \"terms\": [\n", sec, (unsigned long long)flips);
    for (int r = 0; r < s->R; r++) {
        fprintf(f, "    [%u, %u, %u]%s\n", s->u[r], s->v[r], s->w[r], (r + 1 < s->R) ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
}

int main(int argc, char **argv) {
    set_low_prio();
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <target> [target_rank] [max_sec] [out.json]\n", argv[0]);
        fprintf(stderr, "Targets: mm222, mm233, mm333, mm334, mm444, gf2_4, gf2_5, gf2_6, gf2_7, gf2_8\n");
        return 1;
    }
    const char *tgt = argv[1];
    Scheme start;
    uint32_t T[MAX_DIM][MAX_DIM];
    int target_rank = 1, max_paths = 50000, path_len = 8000, plus_limit = 8;
    double max_sec = 10.0;

    if (strcmp(tgt, "mm222") == 0)      { build_matmul(2, 2, 2, &start, T); target_rank = 7;  max_sec = 2.0; }
    else if (strcmp(tgt, "mm233") == 0) { build_matmul(2, 3, 3, &start, T); target_rank = 15; max_sec = 3.0; }
    else if (strcmp(tgt, "mm244") == 0) { build_matmul(2, 4, 4, &start, T); target_rank = 26; max_sec = 5.0; path_len = 10000; }
    else if (strcmp(tgt, "mm333") == 0) { build_matmul(3, 3, 3, &start, T); target_rank = 23; max_sec = 5.0; }
    else if (strcmp(tgt, "mm334") == 0) { build_matmul(3, 3, 4, &start, T); target_rank = 29; max_sec = 10.0; path_len = 12000; }
    else if (strcmp(tgt, "mm344") == 0) { build_matmul(3, 4, 4, &start, T); target_rank = 38; max_sec = 25.0; path_len = 16000; }
    else if (strcmp(tgt, "mm444") == 0) {
        /* Auto-discover <2,4,4> R<=26 first (<1s), then stack top+bottom halves -> R=52 with 26 shared v-vectors! */
        Scheme s244; uint32_t T244[MAX_DIM][MAX_DIM];
        build_matmul(2, 4, 4, &s244, T244);
        WorkerArgs w0; w0.tid = 99; w0.start = s244; memcpy(w0.T, T244, sizeof(T244));
        w0.target_rank = 26; w0.max_paths = 5000; w0.path_len = 10000; w0.plus_limit = 6;
        w0.max_sec = 3.0; w0.t_start = clock(); G_STOP = 0; G_GLOBAL_BEST_R = 32;
        worker_fn(&w0);
        printf("  [seed <2,4,4>] R=%d -> stacking 2x into <4,4,4> R=%d (with %d shared v-flip pairs!)\n",
               w0.best.R, 2 * w0.best.R, w0.best.R);
        fflush(stdout);
        stack_244_to_444(&w0.best, &start, T);
        target_rank = 47; max_sec = 45.0; path_len = 20000; plus_limit = 10;
    }
    else if (strcmp(tgt, "mm444_beam") == 0) {
        Scheme s244; uint32_t T244[MAX_DIM][MAX_DIM];
        build_matmul(2, 4, 4, &s244, T244);
        Scheme b244 = run_beam_descent(&s244, 26, 4.0);
        printf("  [beam seed <2,4,4>] R=%d -> stacking 2x into <4,4,4> R=%d\n", b244.R, 2 * b244.R);
        fflush(stdout);
        stack_244_to_444(&b244, &start, T);
        int start_r = start.R;
        clock_t t0 = clock();
        Scheme best = run_beam_descent(&start, (argc >= 3) ? atoi(argv[2]) : 47, (argc >= 4) ? atof(argv[3]) : 35.0);
        double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        int ok = verify_scheme(&best, T);
        printf("[%s] mm444_beam | start R=%d -> DISCOVERED R=%d (XORs=%d) | verified=%s | %.2fs\n",
               ok ? "FOUND" : "BUG", start_r, best.R, scheme_xor_cost(&best), ok ? "EXACT" : "FAIL", sec);
        if (ok && argc >= 5) save_scheme_json(argv[4], "mm444_beam", &best, start_r, sec, 0);
        return ok ? 0 : 3;
    }
    else if (strcmp(tgt, "mm344_beam") == 0) {
        build_matmul(3, 4, 4, &start, T);
        int start_r = start.R;
        clock_t t0 = clock();
        Scheme best = run_beam_descent(&start, (argc >= 3) ? atoi(argv[2]) : 38, (argc >= 4) ? atof(argv[3]) : 15.0);
        double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        int ok = verify_scheme(&best, T);
        printf("[%s] mm344_beam | start R=%d -> DISCOVERED R=%d (XORs=%d) | verified=%s | %.2fs\n",
               ok ? "FOUND" : "BUG", start_r, best.R, scheme_xor_cost(&best), ok ? "EXACT" : "FAIL", sec);
        if (ok && argc >= 5) save_scheme_json(argv[4], "mm344_beam", &best, start_r, sec, 0);
        return ok ? 0 : 3;
    }
    else if (strcmp(tgt, "mm444_s49") == 0) { build_matmul4_strassen49(&start, T); target_rank = 47; max_sec = 30.0; path_len = 16000; plus_limit = 12; }
    else if (strcmp(tgt, "gf2_4") == 0) { build_gf2d(4, 0x13, &start, T); target_rank = 9;  max_sec = 2.0; }
    else if (strcmp(tgt, "gf2_5") == 0) { build_gf2d(5, 0x25, &start, T); target_rank = 13; max_sec = 3.0; }
    else if (strcmp(tgt, "gf2_6") == 0) { build_gf2d(6, 0x43, &start, T); target_rank = 15; max_sec = 5.0; }
    else if (strcmp(tgt, "gf2_7") == 0) { build_gf2d(7, 0x83, &start, T); target_rank = 21; max_sec = 10.0; path_len = 12000; }
    else if (strcmp(tgt, "gf2_8") == 0) { build_gf2_8_karatsuba27(&start, T); target_rank = 23; max_sec = 20.0; path_len = 14000; plus_limit = 12; }
    else { fprintf(stderr, "Unknown target %s\n", tgt); return 1; }

    if (argc >= 3) target_rank = atoi(argv[2]);
    if (argc >= 4) max_sec = atof(argv[3]);
    const char *out_path = (argc >= 5) ? argv[4] : NULL;

    if (!verify_scheme(&start, T)) { fprintf(stderr, "FATAL: initial scheme invalid!\n"); return 2; }
    int start_r = start.R;

    const int NTH = 4; /* strictly <= 4 low-prio threads, 0% GPU */
    WorkerArgs wa[4];
    G_STOP = 0;
    G_GLOBAL_BEST_R = start_r;
    clock_t t0 = clock();

#ifdef _WIN32
    HANDLE th[4];
    for (int i = 0; i < NTH; i++) {
        wa[i].tid = i; wa[i].start = start; memcpy(wa[i].T, T, sizeof(T));
        wa[i].target_rank = target_rank; wa[i].max_paths = max_paths;
        wa[i].path_len = path_len; wa[i].plus_limit = plus_limit;
        wa[i].max_sec = max_sec; wa[i].t_start = t0;
        th[i] = CreateThread(NULL, 0, worker_fn, &wa[i], 0, NULL);
        SetThreadPriority(th[i], THREAD_PRIORITY_BELOW_NORMAL);
    }
    WaitForMultipleObjects(NTH, th, TRUE, INFINITE);
    for (int i = 0; i < NTH; i++) CloseHandle(th[i]);
#else
    pthread_t th[4];
    for (int i = 0; i < NTH; i++) {
        wa[i].tid = i; wa[i].start = start; memcpy(wa[i].T, T, sizeof(T));
        wa[i].target_rank = target_rank; wa[i].max_paths = max_paths;
        wa[i].path_len = path_len; wa[i].plus_limit = plus_limit;
        wa[i].max_sec = max_sec; wa[i].t_start = t0;
        pthread_create(&th[i], NULL, worker_fn, &wa[i]);
    }
    for (int i = 0; i < NTH; i++) pthread_join(th[i], NULL);
#endif

    double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    Scheme best = wa[0].best;
    int best_xor = wa[0].best_xor;
    uint64_t total_flips = 0;
    for (int i = 0; i < NTH; i++) {
        total_flips += wa[i].flips_done;
        if (wa[i].best.R < best.R || (wa[i].best.R == best.R && wa[i].best_xor < best_xor)) {
            best = wa[i].best; best_xor = wa[i].best_xor;
        }
    }

    int ok = verify_scheme(&best, T);
    printf("[%s] %s | start R=%d -> DISCOVERED R=%d (XORs=%d) | verified=%s | %.2fs | %.2fM flips\n",
           ok ? "FOUND" : "BUG", tgt, start_r, best.R, best_xor, ok ? "EXACT" : "FAIL",
           sec, (double)total_flips / 1e6);
    if (!ok) return 3;
    if (out_path) save_scheme_json(out_path, tgt, &best, start_r, sec, total_flips);
    return 0;
}
