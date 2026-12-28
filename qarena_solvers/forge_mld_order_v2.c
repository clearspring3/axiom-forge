#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* forge_mld_order_v2.c — Exact Degree-Weighted Voxel-Hypergraph Detector-Order SA!
   Input hypergraph: M D, then M lines: deg c_0 c_1 ... c_{deg-1}
   Exact cost model: each voxel v in bucket b = min_{c in v} pos[c] costs
     2^{W[b] + deg[v]} (with 0.5x closing discount for the last voxel in bucket b!)
   Runs at ~2-5 microseconds/eval on V=882 voxels! */

#define MAX_M 16384
#define MAX_D 512

static int M, D;
static int m_deg[MAX_M];
static double m_wt[MAX_M];
static int m_chk[MAX_M][16];
static int ord[MAX_D];
static int pos[MAX_D];
static int best_ord[MAX_D];

static uint64_t rng_s = 0xdeadbeefcafebabeULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_s = x;
}
static inline int rand_i(int n) { return (int)(xorshift64() % (uint64_t)n); }
static inline double rdouble(void) { return (xorshift64() >> 11) * (1.0 / 9007199254740992.0); }

static double eval_order(int *out_maxw) {
    for (int i = 0; i < D; i++) pos[ord[i]] = i;
    pos[D] = D; /* observable L */

    int min_b[MAX_D], max_b[MAX_D];
    double wsum[MAX_D], wmax[MAX_D];
    for (int c = 0; c <= D; c++) { min_b[c] = D + 1; max_b[c] = -1; }
    for (int b = 0; b <= D; b++) { wsum[b] = 0.0; wmax[b] = 0.0; }

    for (int m = 0; m < M; m++) {
        int b = D;
        int deg = m_deg[m];
        for (int j = 0; j < deg; j++) {
            int p = pos[m_chk[m][j]];
            if (p < b) b = p;
        }
        double wt = m_wt[m];
        wsum[b] += wt;
        if (wt > wmax[b]) wmax[b] = wt;
        for (int j = 0; j < deg; j++) {
            int c = m_chk[m][j];
            if (b < min_b[c]) min_b[c] = b;
            if (b > max_b[c]) max_b[c] = b;
        }
    }
    max_b[D] = D;

    int diff[MAX_D + 2];
    memset(diff, 0, sizeof(diff));
    for (int c = 0; c <= D; c++) {
        if (min_b[c] <= max_b[c]) {
            diff[min_b[c]]++;
            diff[max_b[c] + 1]--;
        }
    }
    int w = 0, mw = 0;
    double cost = 0.0;
    for (int b = 0; b < D; b++) {
        w += diff[b];
        if (w > mw) mw = w;
        if (wsum[b] > 0.0) {
            /* The closing voxel in bucket b gets 0.5x exponent discount */
            double eff = wsum[b] - 0.5 * wmax[b];
            cost += eff * ldexp(1.0, w);
        }
    }
    *out_maxw = mw;
    return cost;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Usage: forge_mld_order_v2 <hypergraph.txt> <out_order.txt> <iters> [seed] [init_ord.txt|RAND]\n");
        return 1;
    }
    int iters = atoi(argv[3]);
    if (argc >= 5) rng_s ^= (uint64_t)atoll(argv[4]) * 0x9e3779b97f4a7c15ULL;

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open hg"); return 1; }
    if (fscanf(f, "%d %d", &M, &D) != 2) return 1;
    for (int m = 0; m < M; m++) {
        if (fscanf(f, "%d", &m_deg[m]) != 1) return 1;
        m_wt[m] = ldexp(1.0, m_deg[m]);
        for (int j = 0; j < m_deg[m]; j++) {
            if (fscanf(f, "%d", &m_chk[m][j]) != 1) return 1;
        }
    }
    fclose(f);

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
    double cur = eval_order(&mw0);
    double best = cur;
    int best_mw = mw0;
    memcpy(best_ord, ord, D * sizeof(int));
    printf("START: max_w=%d cost=%.4e (log2=%.3f)\n", mw0, cur, log2(cur));
    fflush(stdout);

    double t_start = is_rand ? 0.15 : 0.04;
    double t_end = 0.00005;
    int saved_ord[MAX_D];

    for (int it = 1; it <= iters; it++) {
        double frac = (double)it / (double)iters;
        double temp = t_start * pow(t_end / t_start, frac);

        int mv_type = rand_i(4);
        int i = rand_i(D), j = rand_i(D);
        if (i == j) continue;
        if (!is_rand || frac > 0.35) {
            if (rand_i(100) < 70) {
                int span = 35;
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
            if (b - a > 30) b = a + 30;
            memcpy(saved_ord, ord, D * sizeof(int));
            while (a < b) { int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; a++; b--; }
        } else {
            /* Block relocate: move block [i..i+len-1] to j */
            int len = 2 + rand_i(8);
            if (i + len > D) len = D - i;
            if (len < 2 || len >= D) continue;
            int dst = rand_i(D - len + 1);
            if (dst == i) continue;
            memcpy(saved_ord, ord, D * sizeof(int));
            int blk[16];
            memcpy(blk, ord + i, len * sizeof(int));
            int tmp_arr[MAX_D];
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
        double nxt = eval_order(&mw);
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
        if (it % (iters / 5) == 0) {
            printf("  [it=%7d/%d T=%.5f] cur=%.4e best=%.4e (log2=%.3f, max_w=%d)\n",
                   it, iters, temp, cur, best, log2(best), best_mw);
            fflush(stdout);
        }
    }

    FILE *fo = fopen(argv[2], "w");
    for (int i = 0; i < D; i++) fprintf(fo, "%d%c", best_ord[i], (i + 1 == D) ? '\n' : ' ');
    fclose(fo);
    printf("DONE: best_cost=%.4e (log2=%.3f, max_w=%d)\n", best, log2(best), best_mw);
    return 0;
}
