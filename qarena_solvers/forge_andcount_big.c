#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>

/* forge_andcount_big.c — High-Speed F_2 Tensor Flip-Graph + Plus-Move + Reduce + XOR Optimizer
   for QArena andcount/mult-163, mult-233, mult-283 (m <= 320, r <= 2048).
   - 5 uint64_t words per vector (320 bits) -> O(1) XOR, equality, popcount!
   - Exact O(1) hash tables for U, V, Wt rows to enumerate ALL flip edges & detect instant rank reductions!
   - Phase A: Kauers-Moosbauer Flip-Graph + Plus-Move Rank Reduction (r -> r-1!) + XOR SA!
   - Phase B: Dedicated Flip-Graph + Plus-and-Reduce XOR Minimization at best r!
   - Strictly <= 4 BELOW_NORMAL threads, 0% GPU. */

#define NW 5
#define MAX_R 2048
#define HT_SIZE 8192
#define HT_MASK (HT_SIZE - 1)

typedef struct { uint64_t w[NW]; } Vec;

static inline int v_eq(const Vec *a, const Vec *b) {
    return ((a->w[0] ^ b->w[0]) | (a->w[1] ^ b->w[1]) | (a->w[2] ^ b->w[2]) |
            (a->w[3] ^ b->w[3]) | (a->w[4] ^ b->w[4])) == 0ULL;
}
static inline int v_zero(const Vec *a) {
    return (a->w[0] | a->w[1] | a->w[2] | a->w[3] | a->w[4]) == 0ULL;
}
static inline void v_xor_into(Vec *dst, const Vec *src) {
    dst->w[0] ^= src->w[0]; dst->w[1] ^= src->w[1]; dst->w[2] ^= src->w[2];
    dst->w[3] ^= src->w[3]; dst->w[4] ^= src->w[4];
}
static inline Vec v_xor(const Vec *a, const Vec *b) {
    Vec c;
    c.w[0] = a->w[0] ^ b->w[0]; c.w[1] = a->w[1] ^ b->w[1]; c.w[2] = a->w[2] ^ b->w[2];
    c.w[3] = a->w[3] ^ b->w[3]; c.w[4] = a->w[4] ^ b->w[4];
    return c;
}
static inline int v_pop(const Vec *a) {
    return __builtin_popcountll(a->w[0]) + __builtin_popcountll(a->w[1]) +
           __builtin_popcountll(a->w[2]) + __builtin_popcountll(a->w[3]) +
           __builtin_popcountll(a->w[4]);
}
static inline uint32_t v_hash(const Vec *a) {
    uint64_t h = a->w[0] * 0x9e3779b97f4a7c15ULL;
    h ^= a->w[1] * 0xbf58476d1ce4e5b9ULL;
    h ^= a->w[2] * 0x94d049bb133111ebULL;
    h ^= a->w[3] * 0x2545f4914f6cdd1dULL;
    h ^= a->w[4] * 0xd1b54a32d192ed03ULL;
    h ^= h >> 32;
    return (uint32_t)(h & HT_MASK);
}
static inline uint64_t xr64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}

/* State for a single worker thread */
typedef struct {
    int m, r;
    Vec M[3][MAX_R]; /* 0=U, 1=V, 2=Wt */
    int wt[3][MAX_R];
    int row_sum_W[320]; /* popcount of each row l of W (0..m-1) */
    int64_t xor_val;

    /* Chained hash tables for each of the 3 modes (U, V, Wt) */
    int head[3][HT_SIZE];
    int next[3][MAX_R];
    uint32_t bucket[3][MAX_R];
} State;

static void recompute_xor_and_ht(State *S) {
    memset(S->head, -1, sizeof(S->head));
    memset(S->row_sum_W, 0, sizeof(S->row_sum_W));
    int64_t x = 0;
    for (int k = 0; k < S->r; k++) {
        for (int mode = 0; mode < 3; mode++) {
            int w = v_pop(&S->M[mode][k]);
            S->wt[mode][k] = w;
            if (mode < 2 && w > 0) x += (w - 1);
            uint32_t h = v_hash(&S->M[mode][k]);
            S->bucket[mode][k] = h;
            S->next[mode][k] = S->head[mode][h];
            S->head[mode][h] = k;
        }
        /* Accumulate W row sums */
        for (int l = 0; l < S->m; l++) {
            if ((S->M[2][k].w[l >> 6] >> (l & 63)) & 1ULL) S->row_sum_W[l]++;
        }
    }
    for (int l = 0; l < S->m; l++) {
        if (S->row_sum_W[l] > 0) x += (S->row_sum_W[l] - 1);
    }
    S->xor_val = x;
}

static inline void ht_remove(State *S, int mode, int k) {
    uint32_t h = S->bucket[mode][k];
    int *p = &S->head[mode][h];
    while (*p != -1) {
        if (*p == k) { *p = S->next[mode][k]; return; }
        p = &S->next[mode][*p];
    }
}
static inline void ht_insert(State *S, int mode, int k) {
    uint32_t h = v_hash(&S->M[mode][k]);
    S->bucket[mode][k] = h;
    S->next[mode][k] = S->head[mode][h];
    S->head[mode][h] = k;
}

/* Compute exact XOR delta if we XOR M[mode][k] with delta_v (without mutating yet).
   NOTE: For mode==2 (Wt), exact delta equals pop(new) - pop(old) unless a W row hits 0,
   which NEVER happens for valid GF(2^m) mult (every output bit is nonzero)! */
static inline int fast_xor_delta(const State *S, int mode, int k, const Vec *src) {
    Vec nv = v_xor(&S->M[mode][k], src);
    int nw = v_pop(&nv);
    int ow = S->wt[mode][k];
    if (mode < 2) {
        int oc = (ow > 0) ? (ow - 1) : 0;
        int nc = (nw > 0) ? (nw - 1) : 0;
        return nc - oc;
    } else {
        return nw - ow; /* exact whenever all W rows remain nonzero (always true for full-rank mult) */
    }
}

/* Apply M[mode][k] ^= src and update hash table & xor_val */
static inline void apply_xor_vec(State *S, int mode, int k, const Vec *src) {
    ht_remove(S, mode, k);
    int ow = S->wt[mode][k];
    v_xor_into(&S->M[mode][k], src);
    int nw = v_pop(&S->M[mode][k]);
    S->wt[mode][k] = nw;
    if (mode < 2) {
        S->xor_val += ((nw > 0) ? (nw - 1) : 0) - ((ow > 0) ? (ow - 1) : 0);
    } else {
        S->xor_val += (nw - ow);
    }
    ht_insert(S, mode, k);
}

/* Delete term idx by swapping with last term r-1, rebuilding HT entries cleanly */
static void delete_term(State *S, int idx) {
    int last = S->r - 1;
    for (int mode = 0; mode < 3; mode++) ht_remove(S, mode, idx);
    if (idx != last) {
        for (int mode = 0; mode < 3; mode++) {
            ht_remove(S, mode, last);
            S->M[mode][idx] = S->M[mode][last];
            S->wt[mode][idx] = S->wt[mode][last];
            ht_insert(S, mode, idx);
        }
    }
    S->r--;
    /* Recompute exact xor_val after rare deletion */
    int64_t x = 0;
    for (int k = 0; k < S->r; k++) {
        if (S->wt[0][k] > 0) x += S->wt[0][k] - 1;
        if (S->wt[1][k] > 0) x += S->wt[1][k] - 1;
        x += S->wt[2][k];
    }
    x -= S->m; /* all m rows of W are nonzero */
    S->xor_val = x;
}

/* Try to reduce term k (zero vector or duplicate pair on 2 of 3 modes). Returns 1 if reduced! */
static int try_reduce_at(State *S, int k) {
    if (k >= S->r) return 0;
    if (S->wt[0][k] == 0 || S->wt[1][k] == 0 || S->wt[2][k] == 0) {
        delete_term(S, k);
        return 1;
    }
    /* Check all 3 pairs of modes: (0,1)->merge 2; (0,2)->merge 1; (1,2)->merge 0 */
    const int pairs[3][3] = { {0, 1, 2}, {0, 2, 1}, {1, 2, 0} };
    for (int p = 0; p < 3; p++) {
        int m1 = pairs[p][0], m2 = pairs[p][1], m3 = pairs[p][2];
        uint32_t h = S->bucket[m1][k];
        for (int j = S->head[m1][h]; j != -1; j = S->next[m1][j]) {
            if (j == k) continue;
            if (v_eq(&S->M[m1][j], &S->M[m1][k]) && v_eq(&S->M[m2][j], &S->M[m2][k])) {
                Vec add = S->M[m3][k];
                apply_xor_vec(S, m3, j, &add);
                delete_term(S, k);
                /* Check if j became reducible too! */
                if (j == S->r) j = k; /* j was swapped into k */
                try_reduce_at(S, j);
                return 1;
            }
        }
    }
    return 0;
}

static int full_reduce(State *S) {
    int tot = 0;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int k = 0; k < S->r; k++) {
            if (try_reduce_at(S, k)) { tot++; changed = 1; break; }
        }
    }
    return tot;
}

/* Collect all active flip pairs (mode, k1, k2) where M[mode][k1] == M[mode][k2] */
typedef struct { uint8_t mode; uint16_t k1, k2; } FlipPair;

static int collect_flips(const State *S, FlipPair *out, int max_out) {
    int cnt = 0;
    for (int mode = 0; mode < 3; mode++) {
        for (int h = 0; h < HT_SIZE; h++) {
            int first = S->head[mode][h];
            if (first == -1 || S->next[mode][first] == -1) continue;
            for (int k1 = first; k1 != -1; k1 = S->next[mode][k1]) {
                for (int k2 = S->next[mode][k1]; k2 != -1; k2 = S->next[mode][k2]) {
                    if (v_eq(&S->M[mode][k1], &S->M[mode][k2])) {
                        if (cnt < max_out) out[cnt++] = (FlipPair){(uint8_t)mode, (uint16_t)k1, (uint16_t)k2};
                    }
                }
            }
        }
    }
    return cnt;
}

/* Perform flip on (mode, k1, k2) in direction dir (0 or 1), then check reductions at k1, k2 */
static int do_flip(State *S, int mode, int k1, int k2, int dir) {
    int mb = (mode == 0) ? 1 : 0;
    int mc = (mode == 2) ? 1 : 2;
    if (dir == 1) { int t = k1; k1 = k2; k2 = t; }
    /* M[mb][k1] ^= M[mb][k2]; M[mc][k2] ^= M[mc][k1]; */
    Vec b2 = S->M[mb][k2];
    Vec c1 = S->M[mc][k1];
    apply_xor_vec(S, mb, k1, &b2);
    apply_xor_vec(S, mc, k2, &c1);
    int red = 0;
    if (try_reduce_at(S, k1)) red++;
    if (k2 < S->r && try_reduce_at(S, k2)) red++;
    return red;
}

/* Kauers-Moosbauer Plus move on (k1, k2) with axis permutation (m0, m1, m2):
   (a1, b1, c1) + (a2, b2, c2) ->
     k1: (a1, b1^b2, c1)
     k2: (a1^a2, b2, c2)
     k3: (a1, b2, c1^c2)
   Guarantees exact tensor invariance! Increases r by 1 and creates 2 new flip edges (a1, b2)! */
static int do_plus(State *S, int k1, int k2, int m0, int m1, int m2) {
    if (S->r >= MAX_R - 2 || k1 == k2) return 0;
    int k3 = S->r++;
    Vec a1 = S->M[m0][k1], a2 = S->M[m0][k2];
    Vec b1 = S->M[m1][k1], b2 = S->M[m1][k2];
    Vec c1 = S->M[m2][k1], c2 = S->M[m2][k2];

    /* New term k3 = (a1, b2, c1^c2) */
    S->M[m0][k3] = a1; S->wt[m0][k3] = v_pop(&a1);
    S->M[m1][k3] = b2; S->wt[m1][k3] = v_pop(&b2);
    Vec c12 = v_xor(&c1, &c2);
    S->M[m2][k3] = c12; S->wt[m2][k3] = v_pop(&c12);
    for (int mo = 0; mo < 3; mo++) ht_insert(S, mo, k3);
    /* Update xor_val for added k3 */
    if (S->wt[0][k3] > 0) S->xor_val += S->wt[0][k3] - 1;
    if (S->wt[1][k3] > 0) S->xor_val += S->wt[1][k3] - 1;
    S->xor_val += S->wt[2][k3];

    /* Mutate k1: M[m1][k1] ^= b2 */
    apply_xor_vec(S, m1, k1, &b2);
    /* Mutate k2: M[m0][k2] ^= a1 */
    apply_xor_vec(S, m0, k2, &a1);

    int red = 0;
    if (try_reduce_at(S, k3)) red++;
    if (k2 < S->r && try_reduce_at(S, k2)) red++;
    if (k1 < S->r && try_reduce_at(S, k1)) red++;
    return red;
}

/* Greedy steepest XOR descent over all active flips */
static void greedy_xor_polish(State *S) {
    FlipPair fl[4096];
    for (int iter = 0; iter < 5000; iter++) {
        int nf = collect_flips(S, fl, 4096);
        if (nf == 0) break;
        int best_d = 0, best_i = -1, best_dir = 0;
        for (int i = 0; i < nf; i++) {
            int mo = fl[i].mode, k1 = fl[i].k1, k2 = fl[i].k2;
            int mb = (mo == 0) ? 1 : 0;
            int mc = (mo == 2) ? 1 : 2;
            int d0 = fast_xor_delta(S, mb, k1, &S->M[mb][k2]) + fast_xor_delta(S, mc, k2, &S->M[mc][k1]);
            if (d0 < best_d) { best_d = d0; best_i = i; best_dir = 0; }
            int d1 = fast_xor_delta(S, mb, k2, &S->M[mb][k1]) + fast_xor_delta(S, mc, k1, &S->M[mc][k2]);
            if (d1 < best_d) { best_d = d1; best_i = i; best_dir = 1; }
        }
        if (best_i < 0) break;
        do_flip(S, fl[best_i].mode, fl[best_i].k1, fl[best_i].k2, best_dir);
    }
}

/* Shared global best across threads */
static State g_init;
static State g_best;
static CRITICAL_SECTION g_cs;
static volatile LONG g_stop = 0;
static int g_seconds = 60;
static int g_mode_flag = 0; /* 0 = hybrid rank+xor, 1 = pure rank hunt, 2 = pure xor hunt */
static char g_out_path[512];

static void save_state_bin(const char *path, const State *S) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%d %d %lld\n", S->m, S->r, (long long)S->xor_val);
    for (int mo = 0; mo < 3; mo++) {
        for (int k = 0; k < S->r; k++) {
            fprintf(f, "%016llx %016llx %016llx %016llx %016llx\n",
                    (unsigned long long)S->M[mo][k].w[0],
                    (unsigned long long)S->M[mo][k].w[1],
                    (unsigned long long)S->M[mo][k].w[2],
                    (unsigned long long)S->M[mo][k].w[3],
                    (unsigned long long)S->M[mo][k].w[4]);
        }
    }
    fclose(f);
}

static void maybe_update_best(const State *S, int tid, const char *tag) {
    EnterCriticalSection(&g_cs);
    if (S->r < g_best.r || (S->r == g_best.r && S->xor_val < g_best.xor_val)) {
        g_best = *S;
        save_state_bin(g_out_path, &g_best);
        printf("[T%d %s] NEW GLOBAL BEST: r=%d, xor=%lld (saved %lld xor, %d rank!)\n",
               tid, tag, g_best.r, (long long)g_best.xor_val,
               (long long)(g_init.xor_val - g_best.xor_val), g_init.r - g_best.r);
        fflush(stdout);
    }
    LeaveCriticalSection(&g_cs);
}

static DWORD WINAPI worker_fn(LPVOID arg) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    int tid = (int)(intptr_t)arg;
    uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)GetTickCount64();

    State *cur = (State *)malloc(sizeof(State));
    State *snap = (State *)malloc(sizeof(State));
    FlipPair *fl = (FlipPair *)malloc(4096 * sizeof(FlipPair));

    EnterCriticalSection(&g_cs);
    *cur = g_best;
    LeaveCriticalSection(&g_cs);

    greedy_xor_polish(cur);
    maybe_update_best(cur, tid, "init-polish");

    const int perms[6][3] = {
        {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
    };

    uint64_t iter = 0;
    while (!g_stop) {
        iter++;
        EnterCriticalSection(&g_cs);
        *cur = g_best;
        LeaveCriticalSection(&g_cs);

        int base_r = cur->r;

        /* Strategy split across threads:
           T0, T1: Pure Flip-Graph SA + Tabu walk (stays at base_r, explores deep flip basins, seeks BOTH r-1 and huge XOR drops!)
           T2, T3: Kauers-Moosbauer Plus-Move (r -> r+1) + Targeted Flip Walk (seeks r+1 -> r-1 rank reduction OR r with lower XOR!) */
        int use_plus = (g_mode_flag == 1) ? 1 : ((g_mode_flag == 2) ? 0 : (tid >= 2));

        if (!use_plus) {
            /* Deep Flip-Graph SA walk at cur->r */
            double T = (tid == 0) ? 18.0 : 45.0;
            double T_end = 1.0;
            int steps = 2500;
            for (int st = 0; st < steps && !g_stop; st++) {
                int nf = collect_flips(cur, fl, 4096);
                if (nf == 0) break;
                double temp = T * pow(T_end / T, (double)st / (double)steps);
                /* Evaluate up to 16 random flips (or all if nf <= 16) and pick via Metropolis/softmax! */
                int pick_i = (int)(xr64(&rng) % nf);
                int pick_dir = (int)(xr64(&rng) & 1);
                if (nf <= 32 && (xr64(&rng) & 3) != 0) {
                    /* Biased sample of best among 4 random flips */
                    int best_d = 1000000;
                    for (int tr = 0; tr < 4; tr++) {
                        int i = (int)(xr64(&rng) % nf);
                        int dir = (int)(xr64(&rng) & 1);
                        int mo = fl[i].mode, k1 = fl[i].k1, k2 = fl[i].k2;
                        int mb = (mo == 0) ? 1 : 0, mc = (mo == 2) ? 1 : 2;
                        if (dir) { int t = k1; k1 = k2; k2 = t; }
                        int d = fast_xor_delta(cur, mb, k1, &cur->M[mb][k2]) + fast_xor_delta(cur, mc, k2, &cur->M[mc][k1]);
                        if (d < best_d) { best_d = d; pick_i = i; pick_dir = dir; }
                    }
                }
                int mo = fl[pick_i].mode, k1 = fl[pick_i].k1, k2 = fl[pick_i].k2;
                int mb = (mo == 0) ? 1 : 0, mc = (mo == 2) ? 1 : 2;
                int ak1 = pick_dir ? k2 : k1, ak2 = pick_dir ? k1 : k2;
                int d = fast_xor_delta(cur, mb, ak1, &cur->M[mb][ak2]) + fast_xor_delta(cur, mc, ak2, &cur->M[mc][ak1]);
                if (d <= 0 || ((double)(xr64(&rng) & 0xFFFF) * (1.0 / 65536.0)) < exp(-(double)d / temp)) {
                    int red = do_flip(cur, mo, k1, k2, pick_dir);
                    if (red > 0 || cur->xor_val < g_best.xor_val) {
                        *snap = *cur;
                        greedy_xor_polish(snap);
                        maybe_update_best(snap, tid, red ? "FLIP-RANK-DROP" : "flip-sa");
                        if (cur->r < base_r) break;
                    }
                }
            }
            greedy_xor_polish(cur);
            maybe_update_best(cur, tid, "flip-end");
        } else {
            /* Kauers-Moosbauer Plus-Move + Flip Walk:
               Do 1 plus move (r -> r+1), optionally targeted at high-XOR or colliding pairs, then walk up to 400 flips! */
            int k1 = (int)(xr64(&rng) % cur->r);
            int k2 = (int)(xr64(&rng) % cur->r);
            if (k1 == k2) k2 = (k2 + 1) % cur->r;
            int p = (int)(xr64(&rng) % 6);
            do_plus(cur, k1, k2, perms[p][0], perms[p][1], perms[p][2]);

            /* Now walk in flip graph trying to reduce r back to base_r or base_r - 1! */
            int walk_len = 250 + (int)(xr64(&rng) % 600);
            for (int st = 0; st < walk_len && !g_stop; st++) {
                int nf = collect_flips(cur, fl, 4096);
                if (nf == 0) break;
                int pick_i = (int)(xr64(&rng) % nf);
                int pick_dir = (int)(xr64(&rng) & 1);
                /* 50% of the time, bias slightly toward lower XOR flips so we also find lower-XOR reductions */
                if ((xr64(&rng) & 1) && nf > 1) {
                    int best_d = 1000000;
                    for (int tr = 0; tr < 3; tr++) {
                        int i = (int)(xr64(&rng) % nf);
                        int dir = (int)(xr64(&rng) & 1);
                        int mo = fl[i].mode, a = fl[i].k1, b = fl[i].k2;
                        int mb = (mo == 0) ? 1 : 0, mc = (mo == 2) ? 1 : 2;
                        if (dir) { int t = a; a = b; b = t; }
                        int d = fast_xor_delta(cur, mb, a, &cur->M[mb][b]) + fast_xor_delta(cur, mc, b, &cur->M[mc][a]);
                        if (d < best_d) { best_d = d; pick_i = i; pick_dir = dir; }
                    }
                }
                int red = do_flip(cur, fl[pick_i].mode, fl[pick_i].k1, fl[pick_i].k2, pick_dir);
                if (red > 0) {
                    if (cur->r < base_r) {
                        *snap = *cur;
                        greedy_xor_polish(snap);
                        maybe_update_best(snap, tid, "PLUS-RANK-DROP!!");
                        break;
                    } else if (cur->r == base_r && cur->xor_val < g_best.xor_val + 400) {
                        *snap = *cur;
                        greedy_xor_polish(snap);
                        maybe_update_best(snap, tid, "plus-xor");
                    }
                }
            }
        }
    }

    free(fl); free(snap); free(cur);
    return 0;
}

int main(int argc, char **argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    if (argc < 4) {
        printf("Usage: forge_andcount_big <in.txt> <out.txt> <seconds> [mode:0=hybrid,1=rank,2=xor]\n");
        return 1;
    }
    strncpy(g_out_path, argv[2], sizeof(g_out_path) - 1);
    g_seconds = atoi(argv[3]);
    if (argc >= 5) g_mode_flag = atoi(argv[4]);

    FILE *f = fopen(argv[1], "r");
    if (!f) { printf("Cannot open %s\n", argv[1]); return 1; }
    memset(&g_init, 0, sizeof(g_init));
    int64_t dummy_xor = 0;
    fscanf(f, "%d %d %lld", &g_init.m, &g_init.r, &dummy_xor);
    for (int mo = 0; mo < 3; mo++) {
        for (int k = 0; k < g_init.r; k++) {
            unsigned long long w0, w1, w2, w3, w4;
            fscanf(f, "%llx %llx %llx %llx %llx", &w0, &w1, &w2, &w3, &w4);
            g_init.M[mo][k].w[0] = w0; g_init.M[mo][k].w[1] = w1;
            g_init.M[mo][k].w[2] = w2; g_init.M[mo][k].w[3] = w3;
            g_init.M[mo][k].w[4] = w4;
        }
    }
    fclose(f);
    recompute_xor_and_ht(&g_init);
    int r0 = full_reduce(&g_init);
    FlipPair fl[4096];
    int nf0 = collect_flips(&g_init, fl, 4096);
    printf("Loaded m=%d, r=%d, xor=%lld (pre-red=%d, active_flips=%d) | running %ds (4 BELOW_NORMAL threads)\n",
           g_init.m, g_init.r, (long long)g_init.xor_val, r0, nf0, g_seconds);
    fflush(stdout);

    g_best = g_init;
    save_state_bin(g_out_path, &g_best);

    InitializeCriticalSection(&g_cs);
    HANDLE th[4];
    for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, worker_fn, (LPVOID)(intptr_t)t, 0, NULL);
    Sleep(g_seconds * 1000);
    g_stop = 1;
    WaitForMultipleObjects(4, th, TRUE, INFINITE);
    for (int t = 0; t < 4; t++) CloseHandle(th[t]);
    DeleteCriticalSection(&g_cs);

    printf("FINAL: m=%d, r=%d (was %d), xor=%lld (was %lld, SAVED %lld!!)\n",
           g_best.m, g_best.r, g_init.r, (long long)g_best.xor_val, (long long)g_init.xor_val,
           (long long)(g_init.xor_val - g_best.xor_val));
    return 0;
}
