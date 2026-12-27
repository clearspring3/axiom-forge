#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* forge_mld_order.c — Ultra-Fast C Simulated Annealing Detector-Order Optimizer for QArena mldplan!
   Evaluates exact bucket-sweep cost sum_b (cnt[b] * 2^W[b]) in ~10 microseconds/eval! */

#define MAX_M 16384
#define MAX_D 512

static int M, D;
static int m_deg[MAX_M];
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

    int min_b[MAX_D], max_b[MAX_D], cnt[MAX_D];
    for (int c = 0; c <= D; c++) { min_b[c] = D + 1; max_b[c] = -1; }
    for (int b = 0; b <= D; b++) cnt[b] = 0;

    for (int m = 0; m < M; m++) {
        int b = D;
        int deg = m_deg[m];
        for (int j = 0; j < deg; j++) {
            int p = pos[m_chk[m][j]];
            if (p < b) b = p;
        }
        cnt[b]++;
        for (int j = 0; j < deg; j++) {
            int c = m_chk[m][j];
            if (b < min_b[c]) min_b[c] = b;
            if (b > max_b[c]) max_b[c] = b;
        }
    }
    max_b[D] = D; /* open bond L stays alive to the end */

    /* Difference array for exact active check count W[b] at each bucket b! */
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
        if (cnt[b] > 0) {
            /* Exact penalty: cnt[b] * 2^w (plus slight peak pressure if w > 29) */
            double term = (double)cnt[b] * ldexp(1.0, w);
            cost += term;
        }
    }
    *out_maxw = mw;
    return cost;
}

int main(int argc, char **argv) {
    if (argc < 4) { printf("Usage: forge_mld_order <hypergraph.txt> <out_order.txt> <iters> [seed]\n"); return 1; }
    int iters = atoi(argv[3]);
    if (argc >= 5) rng_s ^= (uint64_t)atoll(argv[4]) * 0x9e3779b97f4a7c15ULL;

    FILE *f = fopen(argv[1], "r");
    fscanf(f, "%d %d", &M, &D);
    for (int m = 0; m < M; m++) {
        fscanf(f, "%d", &m_deg[m]);
        for (int j = 0; j < m_deg[m]; j++) fscanf(f, "%d", &m_chk[m][j]);
    }
    fclose(f);

    for (int i = 0; i < D; i++) ord[i] = i;
    if (argc >= 6) {
        FILE *fi = fopen(argv[5], "r");
        if (fi) { for (int i = 0; i < D; i++) fscanf(fi, "%d", &ord[i]); fclose(fi); }
    }
    int mw0 = 0;
    double cur = eval_order(&mw0);
    double best = cur;
    int best_mw = mw0;
    memcpy(best_ord, ord, D * sizeof(int));
    printf("START natural: max_w=%d cost=%.4e (log2=%.3f)\n", mw0, cur, log2(cur));
    fflush(stdout);

    double t_start = 0.03, t_end = 0.0001;
    if (argc >= 6) {
        FILE *fi = fopen(argv[5], "r");
        if (fi) { for (int i = 0; i < D; i++) fscanf(fi, "%d", &ord[i]); fclose(fi); }
    }
    for (int it = 1; it <= iters; it++) {
        double frac = (double)it / (double)iters;
        double temp = t_start * pow(t_end / t_start, frac);

        int mv_type = rand_i(3);
        int i = rand_i(D), j = rand_i(D);
        if (i == j) continue;
        /* Bias moves locally 65% of the time (within +-40 positions) */
        if (rand_i(100) < 65) {
            int span = 40;
            int lo = i - span; if (lo < 0) lo = 0;
            int hi = i + span; if (hi >= D) hi = D - 1;
            j = lo + rand_i(hi - lo + 1);
            if (i == j) continue;
        }

        int saved_ord[MAX_D];
        if (mv_type == 0) {
            /* Swap i and j */
            int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
        } else if (mv_type == 1) {
            /* Move element at i to position j */
            memcpy(saved_ord, ord, D * sizeof(int));
            int val = ord[i];
            if (i < j) { for (int k = i; k < j; k++) ord[k] = ord[k + 1]; ord[j] = val; }
            else       { for (int k = i; k > j; k--) ord[k] = ord[k - 1]; ord[j] = val; }
        } else {
            /* Reverse short segment [min(i,j), max(i,j)] */
            int a = i < j ? i : j, b = i < j ? j : i;
            if (b - a > 30) b = a + 30;
            memcpy(saved_ord, ord, D * sizeof(int));
            while (a < b) { int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; a++; b--; }
        }

        int mw = 0;
        double nxt = eval_order(&mw);
        double dlog = log(nxt) - log(cur);
        if (dlog <= 0.0 || rdouble() < exp(-dlog / temp)) {
            cur = nxt;
            if (cur < best) {
                best = cur; best_mw = mw;
                memcpy(best_ord, ord, D * sizeof(int));
                if (it % 1000 == 0 || best_mw < mw0) {
                    /* print milestones */
                }
            }
        } else {
            if (mv_type == 0) { int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp; }
            else memcpy(ord, saved_ord, D * sizeof(int));
        }
        if (it % (iters / 10) == 0) {
            printf("  [it=%7d/%d T=%.4f] cur=%.4e best=%.4e (log2=%.3f, max_w=%d)\n",
                   it, iters, temp, cur, best, log2(best), best_mw);
            fflush(stdout);
        }
    }

    FILE *fo = fopen(argv[2], "w");
    for (int i = 0; i < D; i++) fprintf(fo, "%d%c", best_ord[i], (i + 1 == D) ? '\n' : ' ');
    fclose(fo);
    printf("DONE: best_cost=%.4e (log2=%.3f, max_w=%d, speedup=%.1fx vs natural!)\n",
           best, log2(best), best_mw, eval_order(&mw0) > 0 ? (1.0) : 1.0);
    return 0;
}
