#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* forge_mld_order_v3.c — Exact Dynamic-Frontier Voxel-Schedule SA for QArena mldplan!
   Directly simulates `order_voxels_dynamic` (eager active-voxel absorption + min-delta_w
   within each bucket) and evaluates the EXACT contraction mults:
       sum_v 2^{w_v + k_stay(v) + k_open(v)}
   where w_v = |active| before voxel v, k_stay = |U_v & active & (rem_after > 0)|,
   k_open = |U_v \ active & (rem_after > 0)|!
   Uses flat arrays + active-check adjacency for ultra-fast exact evaluation! */

#define MAX_V 8192
#define MAX_D 512

static int V, D;
static int v_deg[MAX_V];
static int v_chk[MAX_V][16];

/* Adjacency: for each check c (0..D), list of voxels touching c */
static int chk_off[MAX_D + 2];
static int chk_adj[MAX_V * 16];

static int ord[MAX_D];
static int pos[MAX_D + 1];
static int best_ord[MAX_D];
static int init_rem[MAX_D + 1];

static uint64_t rng_s = 0xfeedfacecafebeefULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_s = x;
}
static inline int rand_i(int n) { return (int)(xorshift64() % (uint64_t)n); }
static inline double rdouble(void) { return (xorshift64() >> 11) * (1.0 / 9007199254740992.0); }

/* Reusable scratch buffers for zero-alloc eval */
static int b_head[MAX_D + 1];
static int b_next[MAX_V];
static int rem_cnt[MAX_D + 1];
static uint8_t is_act[MAX_D + 1];
static uint8_t v_done[MAX_V];
static int v_unact[MAX_V]; /* # of checks in voxel v that are NOT active and have rem_cnt > 1 */
static int ready_q[MAX_V];
static int ready_cnt;

static inline void emit_voxel(int g, int *w_ptr, double *cost_ptr, int *maxw_ptr) {
    v_done[g] = 1;
    int w = *w_ptr;
    int deg = v_deg[g];
    int ks = 0, ko = 0;
    for (int j = 0; j < deg; j++) {
        int c = v_chk[g][j];
        int ra = rem_cnt[c] - 1;
        if (ra > 0) {
            if (is_act[c]) ks++;
            else ko++;
        }
    }
    if (w > *maxw_ptr) *maxw_ptr = w;
    if (w > 0) {
        *cost_ptr += ldexp(1.0, w + ks + ko);
    }

    /* Update active set & rem_cnt, and push newly-ready (n_new == 0) voxels! */
    for (int j = 0; j < deg; j++) {
        int c = v_chk[g][j];
        int was_act = is_act[c];
        int prev_rem = rem_cnt[c];
        int ra = prev_rem - 1;
        rem_cnt[c] = ra;

        if (ra == 0) {
            if (was_act) { is_act[c] = 0; w--; }
        } else {
            if (!was_act) {
                is_act[c] = 1; w++;
                /* Every undone voxel touching c now has 1 fewer unactive check! */
                int st = chk_off[c], en = chk_off[c + 1];
                for (int e = st; e < en; e++) {
                    int u = chk_adj[e];
                    if (!v_done[u]) {
                        v_unact[u]--;
                        if (v_unact[u] == 0) ready_q[ready_cnt++] = u;
                    }
                }
            }
            /* Also if ra == 1 and !was_act (impossible since we just set is_act=1) */
        }
        /* If check c just dropped to rem_cnt == 1 and was NOT active (impossible since g touched c,
           unless prev_rem == 2 -> ra == 1 and is_act[c] is now 1, already decremented above!) */
    }
    if (w > *maxw_ptr) *maxw_ptr = w;
    *w_ptr = w;
}

static double eval_dynamic(int *out_maxw) {
    for (int i = 0; i < D; i++) pos[ord[i]] = i;
    pos[D] = D;

    for (int b = 0; b <= D; b++) b_head[b] = -1;
    memcpy(rem_cnt, init_rem, (D + 1) * sizeof(int));
    memset(is_act, 0, (D + 1) * sizeof(uint8_t));
    memset(v_done, 0, V * sizeof(uint8_t));

    for (int g = 0; g < V; g++) {
        int b = D;
        int deg = v_deg[g];
        int unact = 0;
        for (int j = 0; j < deg; j++) {
            int c = v_chk[g][j];
            int p = pos[c];
            if (p < b) b = p;
            if (init_rem[c] > 1) unact++;
        }
        v_unact[g] = unact;
        b_next[g] = b_head[b];
        b_head[b] = g;
    }

    int w = 0, maxw = 0;
    double cost = 0.0;
    ready_cnt = 0;

    for (int b = 0; b <= D; b++) {
        while (1) {
            /* Drain all eager ready voxels (n_new == 0), picking max closing / min deg! */
            while (ready_cnt > 0) {
                int best_idx = -1, best_cls = -1, best_deg = 999;
                int write = 0;
                for (int r = 0; r < ready_cnt; r++) {
                    int g = ready_q[r];
                    if (v_done[g]) continue;
                    ready_q[write++] = g;
                    int deg = v_deg[g];
                    int cls = 0;
                    for (int j = 0; j < deg; j++) {
                        int c = v_chk[g][j];
                        if (is_act[c] && rem_cnt[c] == 1) cls++;
                    }
                    if (cls > best_cls || (cls == best_cls && deg < best_deg)) {
                        best_cls = cls; best_deg = deg; best_idx = write - 1;
                    }
                }
                ready_cnt = write;
                if (best_idx < 0) break;
                int g = ready_q[best_idx];
                ready_q[best_idx] = ready_q[--ready_cnt];
                emit_voxel(g, &w, &cost, &maxw);
            }

            /* Pick best remaining voxel in bucket b */
            int best_g = -1;
            int best_dw = 999, best_nn = 999, best_deg = 999;
            for (int g = b_head[b]; g != -1; g = b_next[g]) {
                if (v_done[g]) continue;
                int deg = v_deg[g];
                int nn = 0, nc = 0;
                for (int j = 0; j < deg; j++) {
                    int c = v_chk[g][j];
                    if (is_act[c]) { if (rem_cnt[c] == 1) nc++; }
                    else           { if (rem_cnt[c] > 1) nn++; }
                }
                int dw = nn - nc;
                if (dw < best_dw || (dw == best_dw && (nn < best_nn || (nn == best_nn && deg < best_deg)))) {
                    best_dw = dw; best_nn = nn; best_deg = deg; best_g = g;
                }
            }
            if (best_g < 0) break;
            emit_voxel(best_g, &w, &cost, &maxw);
        }
    }

    *out_maxw = maxw;
    return cost;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Usage: forge_mld_order_v3 <voxel_hg.txt> <out_order.txt> <iters> [seed] [init_ord.txt|RAND]\n");
        return 1;
    }
    int iters = atoi(argv[3]);
    if (argc >= 5) rng_s ^= (uint64_t)atoll(argv[4]) * 0x9e3779b97f4a7c15ULL;

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open hg"); return 1; }
    if (fscanf(f, "%d %d", &V, &D) != 2) return 1;
    memset(init_rem, 0, sizeof(init_rem));
    for (int g = 0; g < V; g++) {
        if (fscanf(f, "%d", &v_deg[g]) != 1) return 1;
        for (int j = 0; j < v_deg[g]; j++) {
            if (fscanf(f, "%d", &v_chk[g][j]) != 1) return 1;
            init_rem[v_chk[g][j]]++;
        }
    }
    fclose(f);
    init_rem[D]++; /* open bond L stays alive */

    /* Build CSR check -> voxel adjacency */
    chk_off[0] = 0;
    for (int c = 0; c <= D; c++) chk_off[c + 1] = chk_off[c] + init_rem[c];
    int cur_off[MAX_D + 2];
    memcpy(cur_off, chk_off, (D + 2) * sizeof(int));
    for (int g = 0; g < V; g++) {
        for (int j = 0; j < v_deg[g]; j++) {
            int c = v_chk[g][j];
            chk_adj[cur_off[c]++] = g;
        }
    }

    for (int i = 0; i < D; i++) ord[i] = i;
    int is_rand = (argc >= 6 && strcmp(argv[5], "RAND") == 0);
    if (is_rand) {
        for (int i = D - 1; i > 0; i--) {
            int j = rand_i(i + 1);
            int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
        }
    } else if (argc >= 6) {
        FILE *fi = fopen(argv[5], "r");
        if (fi) { for (int i = 0; i < D; i++) if (fscanf(fi, "%d", &ord[i]) != 1) break; fclose(fi); }
    }

    int mw0 = 0;
    double cur = eval_dynamic(&mw0);
    double best = cur;
    int best_mw = mw0;
    memcpy(best_ord, ord, D * sizeof(int));
    printf("START DYNAMIC: max_w=%d EXACT_mults=%.0f (log2=%.4f)\n", mw0, cur, log2(cur));
    fflush(stdout);

    double t_start = is_rand ? 0.12 : 0.0035;
    double t_end = 0.00001;
    int saved_ord[MAX_D];

    for (int it = 1; it <= iters; it++) {
        double frac = (double)it / (double)iters;
        double temp = t_start * pow(t_end / t_start, frac);
        if (!is_rand && (it % (iters / 5) == 0) && cur > best * 1.01) {
            memcpy(ord, best_ord, D * sizeof(int));
            cur = best;
        }

        int mv_type = rand_i(4);
        int i = rand_i(D), j = rand_i(D);
        if (i == j) continue;
        if (!is_rand || frac > 0.30) {
            if (rand_i(100) < 85) {
                int span = (rand_i(100) < 60) ? 10 : 28;
                int lo = i - span; if (lo < 0) lo = 0;
                int hi = i + span; if (hi >= D) hi = D - 1;
                j = lo + rand_i(hi - lo + 1);
                if (i == j) continue;
            }
        }

        if (mv_type == 0) {
            int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
        } else if (mv_type == 1) {
            memcpy(saved_ord, ord, D * sizeof(int));
            int val = ord[i];
            if (i < j) { for (int k = i; k < j; k++) ord[k] = ord[k + 1]; ord[j] = val; }
            else       { for (int k = i; k > j; k--) ord[k] = ord[k - 1]; ord[j] = val; }
        } else if (mv_type == 2) {
            int a = i < j ? i : j, b = i < j ? j : i;
            if (b - a > 25) b = a + 25;
            memcpy(saved_ord, ord, D * sizeof(int));
            while (a < b) { int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; a++; b--; }
        } else {
            int len = 2 + rand_i(6);
            if (i + len > D) len = D - i;
            if (len < 2 || len >= D) continue;
            int dst = rand_i(D - len + 1);
            if (dst == i) continue;
            memcpy(saved_ord, ord, D * sizeof(int));
            int blk[16], tmp_arr[MAX_D];
            memcpy(blk, ord + i, len * sizeof(int));
            int idx = 0;
            for (int k = 0; k < D; k++) {
                if (k >= i && k < i + len) continue;
                tmp_arr[idx++] = ord[k];
            }
            for (int k = 0; k < dst; k++) ord[k] = tmp_arr[k];
            for (int k = 0; k < len; k++) ord[dst + k] = blk[k];
            for (int k = dst; k < D - len; k++) ord[dst + len + (k - dst)] = tmp_arr[k];
        }

        int mw = 0;
        double nxt = eval_dynamic(&mw);
        double dlog = log(nxt) - log(cur);
        if (dlog <= 0.0 || rdouble() < exp(-dlog / temp)) {
            cur = nxt;
            if (cur < best) {
                best = cur; best_mw = mw;
                memcpy(best_ord, ord, D * sizeof(int));
            }
        } else {
            if (mv_type == 0) { int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp; }
            else memcpy(ord, saved_ord, D * sizeof(int));
        }
        if (it % (iters / 10) == 0) {
            printf("  [it=%7d/%d T=%.5f] cur=%.4e best=%.4e (log2=%.4f, max_w=%d)\n",
                   it, iters, temp, cur, best, log2(best), best_mw);
            fflush(stdout);
        }
    }

    FILE *fo = fopen(argv[2], "w");
    for (int i = 0; i < D; i++) fprintf(fo, "%d%c", best_ord[i], (i + 1 == D) ? '\n' : ' ');
    fclose(fo);
    printf("DONE: best_cost=%.4e (log2=%.4f, max_w=%d)\n", best, log2(best), best_mw);
    return 0;
}
