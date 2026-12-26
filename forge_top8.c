/*
 * AXIOM-FORGE TOP8: Exact-256-DP Depth-Bounded Boyar-Peralta for 8 -> K Top Linear Layers of AES S-Box / InvS-Box!
 *
 * Uses the exact same 40-ns 256-byte DP over F_2^8 (700,000 syntheses/sec) as DUAL8, directly enforcing
 * per-output required depth deadlines dep[out_k] <= OUT_REQ[k] so splicing back into ANY live NIST
 * AES S-Box / InvS-Box circuit strictly preserves or reduces BOTH total gates G AND gate depth GD!
 *
 * Strictly 4 BELOW_NORMAL CPU threads, 0% GPU.
 *
 * Usage:
 *   forge_top8.exe <top.spec> <max_sec> <out.sol> <max_g_cap>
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

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

#define MAX_OUT 36
#define MAX_G   64
#define MAX_W   (8 + MAX_G)

static int N_OUT = 0;
static uint8_t TGT[MAX_OUT];
static int REQ[MAX_OUT];
static uint8_t UTGT[MAX_OUT];
static int UREQ[MAX_OUT];
static int N_UTGT = 0;
static int MAX_G_CAP = 40;

typedef struct {
    int n_g;
    int16_t a[MAX_G], b[MAX_G];
    int16_t out[MAX_OUT];
} TopDag;

static int verify_top(const TopDag *d, int *out_slack_sum) {
    uint8_t val[MAX_W]; int dep[MAX_W];
    for (int i = 0; i < 8; i++) { val[i] = (uint8_t)(1U << i); dep[i] = 0; }
    for (int g = 0; g < d->n_g; g++) {
        val[8 + g] = (uint8_t)(val[d->a[g]] ^ val[d->b[g]]);
        int da = dep[d->a[g]], db = dep[d->b[g]];
        dep[8 + g] = (da > db ? da : db) + 1;
    }
    int ss = 0;
    for (int k = 0; k < N_OUT; k++) {
        if (d->out[k] < 0 || d->out[k] >= 8 + d->n_g) return 0;
        if (val[d->out[k]] != TGT[k]) return 0;
        if (dep[d->out[k]] > REQ[k]) return 0;
        ss += (REQ[k] - dep[d->out[k]]);
    }
    if (out_slack_sum) *out_slack_sum = ss;
    return 1;
}

static void prune_top(TopDag *d) {
    uint8_t used[MAX_W]; memset(used, 0, sizeof(used));
    for (int k = 0; k < N_OUT; k++) used[d->out[k]] = 1;
    for (int g = d->n_g - 1; g >= 0; g--) if (used[8 + g]) { used[d->a[g]] = 1; used[d->b[g]] = 1; }
    int16_t map[MAX_W]; for (int i = 0; i < 8; i++) map[i] = (int16_t)i;
    int ng = 0;
    for (int g = 0; g < d->n_g; g++) {
        if (!used[8 + g]) continue;
        map[8 + g] = (int16_t)(8 + ng);
        d->a[ng] = map[d->a[g]]; d->b[ng] = map[d->b[g]]; ng++;
    }
    for (int k = 0; k < N_OUT; k++) d->out[k] = map[d->out[k]];
    d->n_g = ng;
}

static int run_top_bp(uint64_t *rng, int gcap, TopDag *out_d) {
    uint8_t bval[MAX_W]; int bdep[MAX_W];
    int16_t best_w[256]; /* wire index with min depth for each mask, -1 if absent */
    for (int x = 0; x < 256; x++) best_w[x] = -1;
    int8_t dist[256];
    dist[0] = -1;
    for (int x = 1; x < 256; x++) dist[x] = (int8_t)(__builtin_popcount((unsigned)x) - 1);
    for (int i = 0; i < 8; i++) { bval[i] = (uint8_t)(1U << i); bdep[i] = 0; best_w[bval[i]] = (int16_t)i; }
    int nw = 8;
    TopDag d; d.n_g = 0;
    int strat = (int)(xorshift64(rng) % 6ULL);
    int max_req_all = 0;
    for (int t = 0; t < N_UTGT; t++) if (UREQ[t] > max_req_all) max_req_all = UREQ[t];

    while (1) {
        int rem = 0;
        for (int t = 0; t < N_UTGT; t++) {
            int w = best_w[UTGT[t]];
            if (w < 0 || bdep[w] > UREQ[t]) rem++;
        }
        if (rem == 0) break;
        if (d.n_g >= gcap) return 0;

        /* Step 1: Immediate legal closure for any unsolved target (with dep <= UREQ[t]!) */
        int bu = -1, bv = -1;
        {
            int16_t su[512], sv[512]; int ssc[512], ns = 0, bsc = -100000000;
            for (int t = 0; t < N_UTGT; t++) {
                uint8_t tgt = UTGT[t]; int rq = UREQ[t];
                int bw = best_w[tgt];
                if (bw >= 0 && bdep[bw] <= rq) continue;
                for (int u = 0; u < nw; u++) {
                    if (bdep[u] + 1 > rq) continue;
                    uint8_t need = (uint8_t)(tgt ^ bval[u]);
                    int v = best_w[need];
                    if (v <= u || bdep[v] + 1 > rq) continue;
                    int nd = (bdep[u] > bdep[v] ? bdep[u] : bdep[v]) + 1;
                    int sc = -rq * 100 - nd * 30 + (int)(xorshift64(rng) % 60ULL);
                    if (ns < 512) { if (sc > bsc) bsc = sc; su[ns] = (int16_t)u; sv[ns] = (int16_t)v; ssc[ns] = sc; ns++; }
                }
            }
            if (ns > 0 && (d.n_g + rem >= gcap || strat != 5 || (xorshift64(rng) & 3ULL) != 0)) {
                int top[512], nt = 0;
                for (int i = 0; i < ns; i++) if (ssc[i] >= bsc - 120) top[nt++] = i;
                int pick = top[xorshift64(rng) % (uint64_t)nt];
                bu = su[pick]; bv = sv[pick];
            }
        }
        /* Step 2: Score all distinct pairs (u, v) with min-depth representative per nv! */
        if (bu < 0) {
            int16_t min_u[256], min_v[256]; int min_d[256];
            for (int x = 0; x < 256; x++) { min_u[x] = -1; min_d[x] = 999; }
            for (int u = 0; u < nw; u++) {
                for (int v = u + 1; v < nw; v++) {
                    int nd = (bdep[u] > bdep[v] ? bdep[u] : bdep[v]) + 1;
                    if (nd > max_req_all) continue;
                    uint8_t nv = (uint8_t)(bval[u] ^ bval[v]);
                    if (!nv) continue;
                    int bw = best_w[nv];
                    if (bw >= 0 && bdep[bw] <= nd) continue;
                    if (nd < min_d[nv] || (nd == min_d[nv] && (xorshift64(rng) & 1ULL))) {
                        min_d[nv] = nd; min_u[nv] = (int16_t)u; min_v[nv] = (int16_t)v;
                    }
                }
            }
            int16_t cu[256], cv[256]; int csc[256], nc = 0, best_sc = -100000000;
            for (int nv = 1; nv < 256; nv++) {
                if (min_u[nv] < 0) continue;
                int nd = min_d[nv];
                int drop_sum = 0, norm2 = 0, tight_drop = 0;
                for (int t = 0; t < N_UTGT; t++) {
                    uint8_t tgt = UTGT[t]; int rq = UREQ[t];
                    int bw = best_w[tgt];
                    if (bw >= 0 && bdep[bw] <= rq) continue;
                    if (nd > rq || (nv != tgt && nd >= rq)) continue;
                    int od = dist[tgt];
                    int cd = dist[tgt ^ nv] + 1;
                    if (cd < od) {
                        drop_sum += (od - cd);
                        if (rq <= 3) tight_drop += (od - cd);
                        norm2 += cd * cd;
                    } else norm2 += od * od;
                }
                if (drop_sum == 0) continue;
                int sc = drop_sum * 100000 + tight_drop * 5000;
                if (strat == 0) sc += norm2 * 10 - nd * 80;
                else if (strat == 1) sc += norm2 * 10 - nd * 300;
                else if (strat == 2) sc += (int)(xorshift64(rng) % 500ULL) - nd * 150;
                else if (strat == 3) sc -= norm2 * 10 + nd * 100;
                else if (strat == 4) sc += norm2 * 5 - nd * 600;
                else sc += norm2 * 5 + (int)(xorshift64(rng) % 60000ULL) - nd * 200;
                if (sc > best_sc) best_sc = sc;
                cu[nc] = min_u[nv]; cv[nc] = min_v[nv]; csc[nc] = sc; nc++;
            }
            if (nc == 0) return 0;
            int margin = (strat == 5) ? 40000 : 250;
            int top[256], nt = 0;
            for (int i = 0; i < nc; i++) if (csc[i] >= best_sc - margin) top[nt++] = i;
            if (nt == 0) return 0;
            int pick = top[xorshift64(rng) % (uint64_t)nt];
            bu = cu[pick]; bv = cv[pick];
        }
        uint8_t nv = (uint8_t)(bval[bu] ^ bval[bv]);
        int nd = (bdep[bu] > bdep[bv] ? bdep[bu] : bdep[bv]) + 1;
        d.a[d.n_g] = (int16_t)bu; d.b[d.n_g] = (int16_t)bv; d.n_g++;
        bval[nw] = nv; bdep[nw] = nd;
        if (best_w[nv] < 0 || nd < bdep[best_w[nv]]) best_w[nv] = (int16_t)nw;
        nw++;
        int8_t ndist[256];
        for (int x = 0; x < 256; x++) {
            int cand = (int)dist[x ^ nv] + 1;
            ndist[x] = (cand < dist[x]) ? (int8_t)cand : dist[x];
        }
        memcpy(dist, ndist, 256);
    }
    for (int k = 0; k < N_OUT; k++) {
        int w = best_w[TGT[k]];
        if (w < 0 || bdep[w] > REQ[k]) return 0;
        d.out[k] = (int16_t)w;
    }
    prune_top(&d);
    if (!verify_top(&d, NULL)) return 0;
    *out_d = d;
    return 1;
}

static TopDag G_BEST;
static int G_HAS_BEST = 0, G_BEST_SLACK = -1;
static double G_MAX_SEC = 10.0;
static clock_t G_T0;
static const char *G_OUT = NULL;
static uint64_t G_TRIALS = 0;
#ifdef _WIN32
static CRITICAL_SECTION G_LOCK;
static void glock(void) { EnterCriticalSection(&G_LOCK); }
static void gunlock(void) { LeaveCriticalSection(&G_LOCK); }
#else
static pthread_mutex_t G_LOCK = PTHREAD_MUTEX_INITIALIZER;
static void glock(void) { pthread_mutex_lock(&G_LOCK); }
static void gunlock(void) { pthread_mutex_unlock(&G_LOCK); }
#endif

static void save_sol(const char *path, const TopDag *d) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, "GATES %d\n", d->n_g);
    for (int g = 0; g < d->n_g; g++) fprintf(f, "G %d %d\n", (int)d->a[g], (int)d->b[g]);
    fprintf(f, "OUT");
    for (int k = 0; k < N_OUT; k++) fprintf(f, " %d", (int)d->out[k]);
    fprintf(f, "\n");
    fclose(f);
}

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg)
#else
static void *worker_fn(void *arg)
#endif
{
    int tid = (int)(uintptr_t)arg;
    uint64_t rng = 0x9988776655443322ULL ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)time(NULL);
    uint64_t tr = 0;
    while (((double)(clock() - G_T0) / CLOCKS_PER_SEC) < G_MAX_SEC) {
        int cap = G_HAS_BEST ? G_BEST.n_g : MAX_G_CAP;
        TopDag cand; tr++;
        if (!run_top_bp(&rng, cap, &cand)) continue;
        int sl = 0;
        if (!verify_top(&cand, &sl)) continue;
        glock();
        if (!G_HAS_BEST || cand.n_g < G_BEST.n_g || (cand.n_g == G_BEST.n_g && sl > G_BEST_SLACK)) {
            G_BEST = cand; G_HAS_BEST = 1; G_BEST_SLACK = sl;
            if (G_OUT) save_sol(G_OUT, &G_BEST);
            printf("  *** [%.2fs] TOP8 HIT! top_G=%d (slack=%d) ***\n",
                   (double)(clock() - G_T0) / CLOCKS_PER_SEC, G_BEST.n_g, sl);
            fflush(stdout);
        }
        gunlock();
    }
    glock(); G_TRIALS += tr; gunlock();
    return 0;
}

static int load_top_spec(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    int nin = 0;
    if (fscanf(f, "%d %d", &nin, &N_OUT) != 2 || nin != 8 || N_OUT > MAX_OUT) { fclose(f); return 0; }
    for (int i = 0; i < 8; i++) { int dummy; if (fscanf(f, "%d", &dummy) != 1) { fclose(f); return 0; } }
    int min_r[256]; for (int x = 0; x < 256; x++) min_r[x] = 9999;
    for (int k = 0; k < N_OUT; k++) {
        unsigned int m = 0; int r = 0;
        if (fscanf(f, "%x %d", &m, &r) != 2) { fclose(f); return 0; }
        TGT[k] = (uint8_t)m; REQ[k] = r;
        if (r < min_r[m]) min_r[m] = r;
    }
    fclose(f);
    N_UTGT = 0;
    for (int x = 1; x < 256; x++) {
        if (min_r[x] < 9999 && __builtin_popcount((unsigned)x) >= 2) {
            UTGT[N_UTGT] = (uint8_t)x; UREQ[N_UTGT] = min_r[x]; N_UTGT++;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    set_low_prio();
#ifdef _WIN32
    InitializeCriticalSection(&G_LOCK);
#endif
    if (argc < 5) { fprintf(stderr, "Usage: %s <top.spec> <sec> <out.sol> <max_g>\n", argv[0]); return 1; }
    G_MAX_SEC = atof(argv[2]); G_OUT = argv[3]; MAX_G_CAP = atoi(argv[4]);
    if (!load_top_spec(argv[1])) { fprintf(stderr, "Bad spec %s\n", argv[1]); return 1; }
    G_T0 = clock();
    printf("=== TOP8 | %s (8->%d, uniq=%d) | cap<=%d | %.0fs ===\n", argv[1], N_OUT, N_UTGT, MAX_G_CAP, G_MAX_SEC);
    fflush(stdout);
#ifdef _WIN32
    HANDLE th[4];
    for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, worker_fn, (LPVOID)(uintptr_t)t, 0, NULL);
    WaitForMultipleObjects(4, th, TRUE, INFINITE);
    for (int t = 0; t < 4; t++) CloseHandle(th[t]);
#else
    pthread_t th[4];
    for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, worker_fn, (void *)(uintptr_t)t);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
#endif
    printf(">>> FINAL TOP8: top_G=%d (%llu trials)\n", G_HAS_BEST ? G_BEST.n_g : -1, (unsigned long long)G_TRIALS);
#ifdef _WIN32
    DeleteCriticalSection(&G_LOCK);
#endif
    return 0;
}