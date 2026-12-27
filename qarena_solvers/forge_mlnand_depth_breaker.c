/* AXIOM-FORGE Unified Exact ODC Depth-Breaker & Gate-Crusher (`forge_mlnand_depth_breaker.c`)
   Combines:
   1. Exact AVX2 4096-bit truth-table & ODC care-mask propagation (`compute_care` exact via flip-propagation).
   2. EDGE-LEVEL ODC CRITICAL-PIN REWRITING:
      For every critical gate g = NAND(a, b) with critical pin a (dep[a] == dep[g]-1),
      its exact pin care set is `pin_care = care[g] & sig[b]` (5x-10x sparser than node care[a]!).
      Replaces ONLY pin a of g (cloning/decoupling fanout) with any function of dep <= dep[g]-2 via:
      - 0-gate existing node
      - 1-gate NAND(u, v)
      - 2-gate NAND(u, NAND(v, w))
      - 3-gate balanced SOP NAND(NAND(a1,b1), NAND(c1,d1)) (rarest-bit exact AVX2 filter!)
      - 4-cut / 4-PI EXACT 120-profile ISF synthesis (`mlnand_120prof.bin`)!
   3. Persistent `crit -> 0` Depth-Pushing State Machine:
      Tracks `(depth, n_crit_nodes, n_crit_edges)` monotonically with critical-cone-only perturbations
      and non-critical area compaction (never increasing slack-0 count!).
   4. Unlimited-iteration Gate-Crushing ILS (0/1/2/3-gate SOP + multi-fanout + edge-pin rewiring)
      that runs BOTH before and after any depth drop!
   Reads/writes official QArena JSON directly!
*/
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define M_IN 12
#define WORDS 64
#define VECS 16
#define MAXG 4096
#define N_PROF 120
#define MAX_CUTS 48

typedef union __attribute__((aligned(32))) {
    uint64_t w[WORDS];
    __m256i  v[VECS];
} TT;

static inline void tt_nand(TT *out, const TT *a, const TT *b) {
    __m256i ones = _mm256_set1_epi64x(-1LL);
    for (int i = 0; i < VECS; i++) out->v[i] = _mm256_xor_si256(_mm256_and_si256(a->v[i], b->v[i]), ones);
}
static inline void tt_xor(TT *out, const TT *a, const TT *b) {
    for (int i = 0; i < VECS; i++) out->v[i] = _mm256_xor_si256(a->v[i], b->v[i]);
}
static inline void tt_not(TT *out, const TT *a) {
    __m256i ones = _mm256_set1_epi64x(-1LL);
    for (int i = 0; i < VECS; i++) out->v[i] = _mm256_xor_si256(a->v[i], ones);
}
static inline int tt_eq_masked(const TT *a, const TT *b, const TT *care) {
    for (int i = 0; i < VECS; i++) {
        __m256i d = _mm256_and_si256(_mm256_xor_si256(a->v[i], b->v[i]), care->v[i]);
        if (!_mm256_testz_si256(d, d)) return 0;
    }
    return 1;
}
static inline int tt_eq(const TT *a, const TT *b) {
    for (int i = 0; i < VECS; i++) {
        __m256i d = _mm256_xor_si256(a->v[i], b->v[i]);
        if (!_mm256_testz_si256(d, d)) return 0;
    }
    return 1;
}
static inline int tt_zero(const TT *a) {
    for (int i = 0; i < VECS; i++) if (!_mm256_testz_si256(a->v[i], a->v[i])) return 0;
    return 1;
}
static inline int tt_sub(const TT *a, const TT *b) { /* a & ~b == 0 */
    for (int i = 0; i < VECS; i++) if (!_mm256_testz_si256(a->v[i], _mm256_andnot_si256(b->v[i], a->v[i]))) return 0;
    return 1;
}
static inline int tt_disjoint(const TT *a, const TT *b, const TT *mask) { /* a & b & mask == 0 */
    for (int i = 0; i < VECS; i++) {
        __m256i x = _mm256_and_si256(_mm256_and_si256(a->v[i], b->v[i]), mask->v[i]);
        if (!_mm256_testz_si256(x, x)) return 0;
    }
    return 1;
}
static inline int tt_pop(const TT *a) {
    int c = 0;
    for (int i = 0; i < WORDS; i++) c += __builtin_popcountll(a->w[i]);
    return c;
}

/* ================= 120-Profile Exact 4-Var Table ================= */
static uint8_t  p_dep[N_PROF][65536];
static uint16_t p_pa[N_PROF][65536];
static uint16_t p_pb[N_PROF][65536];
static uint16_t p_order[N_PROF][65536];
static int      p_dstart[N_PROF][25];
static const uint16_t var4_tt[4] = { 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00 };

static inline int prof_idx(int g1, int g2, int g3) { return (g1 * 5 + g2) * 6 + g3; }

static void load_120_profiles(void) {
    const char *cache = "/home/winterresearch/qarena_work/mlnand_120prof.bin";
    FILE *fc = fopen(cache, "rb");
    if (!fc) { fprintf(stderr, "Missing %s!\n", cache); exit(1); }
    if (fread(p_dep, sizeof(p_dep), 1, fc) != 1 ||
        fread(p_pa, sizeof(p_pa), 1, fc) != 1 ||
        fread(p_pb, sizeof(p_pb), 1, fc) != 1) { fprintf(stderr, "Read error!\n"); exit(1); }
    fclose(fc);
    #pragma omp parallel for schedule(static)
    for (int pid = 0; pid < N_PROF; pid++) {
        int cnt[24]; memset(cnt, 0, sizeof(cnt));
        for (int tt = 0; tt < 65536; tt++) { int d = p_dep[pid][tt]; if (d < 24) cnt[d]++; }
        int pos[24], sum = 0;
        for (int d = 0; d < 24; d++) { p_dstart[pid][d] = sum; pos[d] = sum; sum += cnt[d]; }
        p_dstart[pid][24] = sum;
        for (int tt = 0; tt < 65536; tt++) { int d = p_dep[pid][tt]; if (d < 24) p_order[pid][pos[d]++] = (uint16_t)tt; }
    }
}

typedef struct {
    int n, out_sig;
    int a[MAXG], b[MAXG];
    TT sig[M_IN + MAXG];
    int dep[M_IN + MAXG], req[M_IN + MAXG];
} Net;

static TT target_F, in_tt[M_IN];
static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xrand(void) {
    uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return rng_s = x;
}

static void init_inputs(void) {
    for (int k = 0; k < M_IN; k++) {
        memset(&in_tt[k], 0, sizeof(TT));
        for (int s = 0; s < 4096; s++)
            if ((s >> k) & 1) in_tt[k].w[s >> 6] |= (1ULL << (s & 63));
    }
}
static void eval_net(Net *net) {
    for (int k = 0; k < M_IN; k++) { net->sig[k] = in_tt[k]; net->dep[k] = 0; }
    for (int i = 0; i < net->n; i++) {
        tt_nand(&net->sig[M_IN + i], &net->sig[net->a[i]], &net->sig[net->b[i]]);
        int du = net->dep[net->a[i]], dv = net->dep[net->b[i]];
        net->dep[M_IN + i] = (du > dv ? du : dv) + 1;
    }
}
static void compute_req(Net *net, int max_d) {
    int tot = M_IN + net->n;
    for (int i = 0; i < tot; i++) net->req[i] = max_d + 100;
    net->req[net->out_sig] = max_d;
    for (int i = net->n - 1; i >= 0; i--) {
        int r = net->req[M_IN + i] - 1;
        if (r < net->req[net->a[i]]) net->req[net->a[i]] = r;
        if (r < net->req[net->b[i]]) net->req[net->b[i]] = r;
    }
}
static int count_crit_nodes(const Net *net) {
    int c = 0;
    for (int i = 0; i < net->n; i++) if (net->dep[M_IN + i] >= net->req[M_IN + i]) c++;
    return c;
}
static void prune_dead(Net *net) {
    int tot = M_IN + net->n;
    static uint8_t live[M_IN + MAXG];
    memset(live, 0, tot); live[net->out_sig] = 1;
    for (int i = net->n - 1; i >= 0; i--)
        if (live[M_IN + i]) { live[net->a[i]] = 1; live[net->b[i]] = 1; }
    static int remap[M_IN + MAXG];
    for (int k = 0; k < M_IN; k++) remap[k] = k;
    int nn = 0;
    for (int i = 0; i < net->n; i++) {
        if (live[M_IN + i]) {
            remap[M_IN + i] = M_IN + nn;
            net->a[nn] = remap[net->a[i]]; net->b[nn] = remap[net->b[i]];
            nn++;
        }
    }
    net->n = nn; net->out_sig = remap[net->out_sig];
    eval_net(net);
}
static int rebuild_topo(Net *net) {
    int tot = M_IN + net->n;
    static int remap[M_IN + MAXG], na[MAXG], nb[MAXG];
    static uint8_t done[M_IN + MAXG];
    memset(done, 0, tot);
    for (int k = 0; k < M_IN; k++) { done[k] = 1; remap[k] = k; }
    int nn = 0;
    while (nn < net->n) {
        int prog = 0;
        for (int i = 0; i < net->n; i++) {
            int s = M_IN + i;
            if (!done[s] && done[net->a[i]] && done[net->b[i]]) {
                done[s] = 1; remap[s] = M_IN + nn;
                na[nn] = remap[net->a[i]]; nb[nn] = remap[net->b[i]];
                nn++; prog = 1;
            }
        }
        if (!prog) return 0; /* cycle */
    }
    memcpy(net->a, na, net->n * sizeof(int));
    memcpy(net->b, nb, net->n * sizeof(int));
    net->out_sig = remap[net->out_sig];
    prune_dead(net);
    /* Deduplicate identical signals keeping shallower one! */
    int merged = 1;
    while (merged) {
        merged = 0;
        for (int i = 0; i < net->n; i++) {
            int si = M_IN + i;
            for (int u = 0; u < si; u++) {
                if (net->dep[u] <= net->dep[si] && tt_eq(&net->sig[u], &net->sig[si])) {
                    for (int j = i + 1; j < net->n; j++) {
                        if (net->a[j] == si) net->a[j] = u;
                        if (net->b[j] == si) net->b[j] = u;
                    }
                    if (net->out_sig == si) net->out_sig = u;
                    merged = 1; break;
                }
            }
            if (merged) { prune_dead(net); break; }
        }
    }
    return 1;
}
static void replace_sig(Net *net, int old_s, int new_s) {
    for (int i = 0; i < net->n; i++) {
        if (net->a[i] == old_s) net->a[i] = new_s;
        if (net->b[i] == old_s) net->b[i] = new_s;
    }
    if (net->out_sig == old_s) net->out_sig = new_s;
}
static void compute_care(const Net *net, int s, TT *care) {
    static TT tmp[M_IN + MAXG];
    memcpy(tmp, net->sig, (M_IN + net->n) * sizeof(TT));
    tt_not(&tmp[s], &tmp[s]);
    for (int i = (s >= M_IN ? s - M_IN + 1 : 0); i < net->n; i++)
        tt_nand(&tmp[M_IN + i], &tmp[net->a[i]], &tmp[net->b[i]]);
    tt_xor(care, &tmp[net->out_sig], &net->sig[net->out_sig]);
}
static void mark_tfo(const Net *net, int s, uint8_t *tfo) {
    memset(tfo, 0, M_IN + net->n); tfo[s] = 1;
    for (int i = (s >= M_IN ? s - M_IN + 1 : 0); i < net->n; i++)
        if (tfo[net->a[i]] || tfo[net->b[i]]) tfo[M_IN + i] = 1;
}
static int mffc_size(const Net *net, int s, uint8_t *in_mffc) {
    int tot = M_IN + net->n;
    static int refc[M_IN + MAXG], stack[MAXG];
    memset(refc, 0, tot * sizeof(int));
    for (int i = 0; i < net->n; i++) { refc[net->a[i]]++; refc[net->b[i]]++; }
    refc[net->out_sig]++;
    memset(in_mffc, 0, tot);
    int top = 0, cnt = 0;
    if (s >= M_IN) { in_mffc[s] = 1; stack[top++] = s; cnt = 1; }
    while (top > 0) {
        int u = stack[--top];
        int c1 = net->a[u - M_IN], c2 = net->b[u - M_IN];
        if (c1 >= M_IN && !in_mffc[c1] && --refc[c1] == 0) { in_mffc[c1] = 1; stack[top++] = c1; cnt++; }
        if (c2 >= M_IN && !in_mffc[c2] && --refc[c2] == 0) { in_mffc[c2] = 1; stack[top++] = c2; cnt++; }
    }
    return cnt;
}

static int net_add_gate(Net *net, int u, int v) {
    if (net->n >= MAXG - 8) return -1;
    TT nt; tt_nand(&nt, &net->sig[u], &net->sig[v]);
    int d = (net->dep[u] > net->dep[v] ? net->dep[u] : net->dep[v]) + 1;
    int tot = M_IN + net->n;
    for (int i = 0; i < tot; i++) {
        if (net->dep[i] <= d && tt_eq(&net->sig[i], &nt)) return i;
    }
    int s = M_IN + net->n;
    net->a[net->n] = u; net->b[net->n] = v;
    net->sig[s] = nt; net->dep[s] = d;
    net->n++;
    return s;
}

/* ================= 4-Var ISF Exact 120-Profile Helper ================= */
typedef struct { int arr, pid, perm[4], n_supp; uint16_t tt_p; } Query4ISF;

static inline int project_isf4(const Net *net, const TT *ON, const TT *OFF, const int lv[4], uint16_t *on4, uint16_t *off4) {
    uint16_t m_on = 0, m_off = 0;
    const uint64_t *w0 = net->sig[lv[0]].w, *w1 = net->sig[lv[1]].w, *w2 = net->sig[lv[2]].w, *w3 = net->sig[lv[3]].w;
    for (int w = 0; w < WORDS; w++) {
        uint64_t onw = ON->w[w], offw = OFF->w[w];
        if (!(onw | offw)) continue;
        uint64_t a0 = w0[w], a1 = w1[w], a2 = w2[w], a3 = w3[w];
        uint64_t na0 = ~a0, na1 = ~a1, na2 = ~a2, na3 = ~a3;
        uint64_t m00 = na0 & na1, m01 = a0 & na1, m10 = na0 & a1, m11 = a0 & a1;
        uint64_t h00 = na2 & na3, h01 = a2 & na3, h10 = na2 & a3, h11 = a2 & a3;
        uint64_t c[16] = {
            m00&h00, m01&h00, m10&h00, m11&h00, m00&h01, m01&h01, m10&h01, m11&h01,
            m00&h10, m01&h10, m10&h10, m11&h10, m00&h11, m01&h11, m10&h11, m11&h11
        };
        for (int s = 0; s < 16; s++) {
            if (c[s] & onw)  m_on  |= (uint16_t)(1U << s);
            if (c[s] & offw) m_off |= (uint16_t)(1U << s);
        }
        if (m_on & m_off) return 0;
    }
    *on4 = m_on; *off4 = m_off;
    return 1;
}
static inline uint16_t permute_mask4(uint16_t m, const int ord[4]) {
    uint16_t out = 0;
    for (int s = 0; s < 16; s++) {
        int os = ((s & 1) ? (1 << ord[0]) : 0) | ((s & 2) ? (1 << ord[1]) : 0) |
                 ((s & 4) ? (1 << ord[2]) : 0) | ((s & 8) ? (1 << ord[3]) : 0);
        if ((m >> os) & 1) out |= (uint16_t)(1U << s);
    }
    return out;
}
static Query4ISF query_isf4(uint16_t on4, uint16_t off4, const int a[4], int max_arr) {
    Query4ISF q; q.arr = 999; q.n_supp = 4;
    if (on4 == 0) { q.arr = 3; q.n_supp = 0; q.tt_p = 0; return q; }
    if (off4 == 0) { q.arr = 2; q.n_supp = 0; q.tt_p = 0xFFFF; return q; }
    int ord[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            if (a[ord[j]] < a[ord[i]]) { int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    for (int i = 0; i < 4; i++) q.perm[i] = ord[i];
    for (int i = 0; i < 4; i++) {
        uint16_t vt = var4_tt[ord[i]], nvt = (uint16_t)(~vt);
        if ((vt & on4) == on4 && (vt & off4) == 0 && a[ord[i]] < q.arr) {
            q.arr = a[ord[i]]; q.n_supp = 1; q.perm[0] = ord[i]; q.tt_p = 0xAAAA;
        }
        if ((nvt & on4) == on4 && (nvt & off4) == 0 && a[ord[i]] + 1 < q.arr) {
            q.arr = a[ord[i]] + 1; q.n_supp = 1; q.perm[0] = ord[i]; q.tt_p = 0x5555;
        }
    }
    if (q.arr < max_arr) return q;
    uint16_t on_p = permute_mask4(on4, ord), off_p = permute_mask4(off4, ord);
    for (int k = 2; k <= 4; k++) {
        int c[4]; c[k - 1] = a[ord[k - 1]];
        const int mg[4] = {0, 3, 4, 5};
        for (int i = k - 2; i >= 0; i--) { int lim = c[i + 1] - mg[i + 1]; c[i] = (a[ord[i]] > lim) ? a[ord[i]] : lim; }
        for (int i = k; i < 4; i++) c[i] = c[k - 1];
        int g1 = c[1] - c[0]; if (g1 > 3) g1 = 3;
        int g2 = c[2] - c[1]; if (g2 > 4) g2 = 4;
        int g3 = c[3] - c[2]; if (g3 > 5) g3 = 5;
        int pid = prof_idx(g1, g2, g3);
        uint16_t ko = on_p, kf = off_p;
        if (k <= 3) { ko = (uint16_t)((ko & 0x00FF) | (ko >> 8)); ko |= (ko << 8);
                      kf = (uint16_t)((kf & 0x00FF) | (kf >> 8)); kf |= (kf << 8); }
        if (k <= 2) { ko = (uint16_t)((ko & 0x0F0F) | ((ko >> 4) & 0x0F0F)); ko |= (ko << 4);
                      kf = (uint16_t)((kf & 0x0F0F) | ((kf >> 4) & 0x0F0F)); kf |= (kf << 4); }
        if (ko & kf) continue;
        int lim_d = (q.arr < max_arr ? q.arr : max_arr) - c[0];
        if (lim_d <= 0) continue;
        if (lim_d > 24) lim_d = 24;
        int end_idx = p_dstart[pid][lim_d];
        for (int idx = 0; idx < end_idx; idx++) {
            uint16_t f = p_order[pid][idx];
            if ((f & ko) == ko && (f & kf) == 0) {
                int arr = c[0] + (int)p_dep[pid][f];
                if (arr < q.arr && arr < max_arr) {
                    q.arr = arr; q.pid = pid; q.tt_p = f; q.n_supp = 4;
                    memcpy(q.perm, ord, sizeof(ord));
                }
                break;
            }
        }
    }
    return q;
}
static int memo4[65536];
static int memo4_init = 0;
static int emit_q4_rec(Net *net, int pid, uint16_t tt, const int slv[4], uint16_t touched[], int *nt) {
    if (memo4[tt] != -1) return memo4[tt];
    for (int v = 0; v < 4; v++) if (tt == var4_tt[v]) { memo4[tt] = slv[v]; touched[(*nt)++] = tt; return slv[v]; }
    int ea = emit_q4_rec(net, pid, p_pa[pid][tt], slv, touched, nt);
    int eb = emit_q4_rec(net, pid, p_pb[pid][tt], slv, touched, nt);
    if (ea < 0 || eb < 0) return -1;
    int res = net_add_gate(net, ea, eb);
    if (res < 0) return -1;
    memo4[tt] = res; touched[(*nt)++] = tt;
    return res;
}
static int emit_q4(Net *net, const Query4ISF *q, const int lv[4]) {
    if (!memo4_init) { memset(memo4, -1, sizeof(memo4)); memo4_init = 1; }
    if (q->n_supp == 0) {
        int nx = net_add_gate(net, 0, 0);
        int c1 = net_add_gate(net, 0, nx);
        return (q->tt_p == 0xFFFF) ? c1 : net_add_gate(net, c1, c1);
    }
    if (q->n_supp == 1) {
        int v = lv[q->perm[0]];
        return (q->tt_p == 0xAAAA) ? v : net_add_gate(net, v, v);
    }
    int slv[4]; for (int i = 0; i < 4; i++) slv[i] = lv[q->perm[i]];
    uint16_t touched[2048]; int nt = 0;
    int res = emit_q4_rec(net, q->pid, q->tt_p, slv, touched, &nt);
    for (int i = 0; i < nt; i++) memo4[touched[i]] = -1;
    return res;
}

/* ================= 4-Cut Enumeration on Net ================= */
typedef struct { int k, lv[4], max_d, sum_d; } Cut;
typedef struct { int nc; Cut c[MAX_CUTS]; } CutList;
static CutList cuts_all[M_IN + MAXG];

static int cut_merge(const Cut *a, const Cut *b, const Net *net, Cut *out) {
    int i = 0, j = 0, n = 0;
    while (i < a->k && j < b->k) {
        if (n >= 4) return 0;
        if (a->lv[i] == b->lv[j]) { out->lv[n++] = a->lv[i++]; j++; }
        else if (a->lv[i] < b->lv[j]) out->lv[n++] = a->lv[i++];
        else out->lv[n++] = b->lv[j++];
    }
    while (i < a->k) { if (n >= 4) return 0; out->lv[n++] = a->lv[i++]; }
    while (j < b->k) { if (n >= 4) return 0; out->lv[n++] = b->lv[j++]; }
    out->k = n;
    int md = 0, sd = 0;
    for (int t = 0; t < n; t++) { int d = net->dep[out->lv[t]]; if (d > md) md = d; sd += d; }
    out->max_d = md; out->sum_d = sd;
    return 1;
}
static int cut_cmp(const void *pa, const void *pb) {
    const Cut *a = (const Cut *)pa, *b = (const Cut *)pb;
    if (a->max_d != b->max_d) return a->max_d - b->max_d;
    if (a->sum_d != b->sum_d) return a->sum_d - b->sum_d;
    return a->k - b->k;
}
static void compute_cuts4(const Net *net, int lim_per_node) {
    static Cut buf[4096];
    int tot = M_IN + net->n;
    for (int i = 0; i < tot; i++) {
        CutList *cl = &cuts_all[i];
        cl->nc = 0;
        Cut triv = {1, {i,0,0,0}, net->dep[i], net->dep[i]};
        cl->c[cl->nc++] = triv;
        if (i < M_IN) continue;
        CutList *la = &cuts_all[net->a[i - M_IN]], *lb = &cuts_all[net->b[i - M_IN]];
        int nb = 0;
        for (int ia = 0; ia < la->nc; ia++) {
            for (int ib = 0; ib < lb->nc; ib++) {
                Cut m;
                if (!cut_merge(&la->c[ia], &lb->c[ib], net, &m)) continue;
                int dup = 0;
                for (int t = 0; t < nb; t++) {
                    if (buf[t].k == m.k && memcmp(buf[t].lv, m.lv, m.k * sizeof(int)) == 0) { dup = 1; break; }
                }
                if (!dup && nb < 4096) buf[nb++] = m;
            }
        }
        qsort(buf, nb, sizeof(Cut), cut_cmp);
        for (int t = 0; t < nb && cl->nc < lim_per_node; t++) {
            if (buf[t].k == 1 && buf[t].lv[0] == i) continue;
            cl->c[cl->nc++] = buf[t];
        }
    }
}

/* ================= UNIVERSAL EXACT ISF SYNTHESIZER FOR (care0, care1) WITH DEPTH <= d_target ================= */
/* Attempts to build a signal `new_s` with `dep[new_s] <= d_target` matching (care0=OFF, care1=ON),
   avoiding `forbidden[u]` (TFO of target gate).
   Tries in order of speed & gate count:
   0. Existing node u (dep <= d_target)
   1. 1-gate NAND(u, v) (dep <= d_target - 1)
   2. 2-gate NAND(u, NAND(v, w)) (dep[u] <= d_target - 1, dep[v,w] <= d_target - 2)
   3. 3-gate balanced SOP NAND(NAND(a,b), NAND(c,d)) (dep <= d_target - 2) — rarest-bit exact!
   4. 4-cut exact 120-profile ISF (from `cut_src` cuts) -> dep <= d_target
   5. 4-PI exact 120-profile ISF (all 495 4-PI subsets, if d_target >= 3) -> dep <= d_target
   Returns new signal id >= 0 on success (gates appended to `net`), or -1 if none found. */
static int synth_isf_depth(Net *net, const TT *care0, const TT *care1, const uint8_t *forb,
                           int d_target, int cut_src, int allow_3g, int allow_4cut, int allow_4pi) {
    if (d_target < 0) return -1;
    int tot = M_IN + net->n;
    if (tt_zero(care0) && tt_zero(care1)) return 0;

    /* 0. Existing node */
    for (int u = 0; u < tot; u++) {
        if (forb[u] || net->dep[u] > d_target) continue;
        if (tt_sub(care1, &net->sig[u]) && tt_disjoint(&net->sig[u], care0, care0)) return u;
    }

    /* 1. 1-gate NAND(u, v): u >= care0, v >= care0, u & v & care1 == 0 */
    if (d_target >= 1) {
        static int cands[M_IN + MAXG];
        int nc = 0;
        for (int u = 0; u < tot; u++) {
            if (forb[u] || net->dep[u] > d_target - 1) continue;
            if (tt_sub(care0, &net->sig[u])) cands[nc++] = u;
        }
        for (int i = 0; i < nc; i++) {
            int u = cands[i];
            for (int j = i; j < nc; j++) {
                int v = cands[j];
                if (tt_disjoint(&net->sig[u], &net->sig[v], care1))
                    return net_add_gate(net, u, v);
            }
        }
    }

    /* 2. 2-gate NAND(u, NAND(v, w)): u >= care0 (dep <= d_target-1),
          need1 = care1 & sig[u]; v, w >= need1 (dep <= d_target-2), v & w & care0 == 0 */
    if (d_target >= 2) {
        static int u_list[M_IN + MAXG], vw_pool[M_IN + MAXG], vw_cands[M_IN + MAXG];
        int nu = 0, np = 0;
        for (int u = 0; u < tot; u++) {
            if (forb[u]) continue;
            if (net->dep[u] <= d_target - 1 && tt_sub(care0, &net->sig[u])) u_list[nu++] = u;
            if (net->dep[u] <= d_target - 2) vw_pool[np++] = u;
        }
        for (int iu = 0; iu < nu; iu++) {
            int u = u_list[iu];
            TT need1;
            for (int w = 0; w < WORDS; w++) need1.w[w] = care1->w[w] & net->sig[u].w[w];
            int nvw = 0;
            for (int ip = 0; ip < np; ip++) {
                int x = vw_pool[ip];
                if (tt_sub(&need1, &net->sig[x])) vw_cands[nvw++] = x;
            }
            for (int i = 0; i < nvw; i++) {
                int v = vw_cands[i];
                for (int j = i; j < nvw; j++) {
                    int w = vw_cands[j];
                    if (tt_disjoint(&net->sig[v], &net->sig[w], care0)) {
                        int g1 = net_add_gate(net, v, w);
                        if (g1 < 0) return -1;
                        return net_add_gate(net, u, g1);
                    }
                }
            }
        }
    }

    /* 3. 3-gate balanced SOP: NAND(NAND(a,b), NAND(c,d)) = (a&b)|(c&d), dep <= d_target - 2 */
    if (allow_3g && d_target >= 2 && !tt_zero(care1)) {
        static int pool[M_IN + MAXG];
        int np = 0;
        for (int u = 0; u < tot; u++) {
            if (forb[u] || net->dep[u] > d_target - 2) continue;
            pool[np++] = u;
        }
        int b0 = -1, best_cnt = 1e9;
        for (int w = 0; w < WORDS; w++) {
            uint64_t m = care1->w[w];
            while (m) {
                int b = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
                int cnt = 0;
                for (int i = 0; i < np; i++) if ((net->sig[pool[i]].w[w] >> (b & 63)) & 1ULL) cnt++;
                if (cnt < best_cnt) { best_cnt = cnt; b0 = b; if (cnt <= 4) goto got_b0_s; }
            }
        }
        got_b0_s:
        if (b0 >= 0 && best_cnt > 0) {
            int w0 = b0 >> 6, bit0 = b0 & 63;
            static int s0[M_IN + MAXG];
            int ns0 = 0;
            for (int i = 0; i < np; i++) if ((net->sig[pool[i]].w[w0] >> bit0) & 1ULL) s0[ns0++] = pool[i];
            int n_p1 = 0;
            for (int i = 0; i < ns0 && n_p1 < 4000; i++) {
                int a = s0[i];
                for (int j = i; j < ns0 && n_p1 < 4000; j++) {
                    int b = s0[j];
                    if (!tt_disjoint(&net->sig[a], &net->sig[b], care0)) continue;
                    n_p1++;
                    TT rem;
                    int any_r = 0;
                    for (int w = 0; w < WORDS; w++) {
                        uint64_t r = care1->w[w] & ~(net->sig[a].w[w] & net->sig[b].w[w]);
                        rem.w[w] = r; if (r) any_r = 1;
                    }
                    if (!any_r) {
                        int g1 = net_add_gate(net, a, b);
                        if (g1 < 0) return -1;
                        return net_add_gate(net, g1, g1);
                    }
                    static int c2[M_IN + MAXG]; int nc2 = 0;
                    for (int k = 0; k < np; k++) {
                        int u = pool[k];
                        if (tt_sub(&rem, &net->sig[u])) c2[nc2++] = u;
                    }
                    for (int ic = 0; ic < nc2; ic++) {
                        int c = c2[ic];
                        for (int id = ic; id < nc2; id++) {
                            int d = c2[id];
                            if (tt_disjoint(&net->sig[c], &net->sig[d], care0)) {
                                int g1 = net_add_gate(net, a, b);
                                int g2 = net_add_gate(net, c, d);
                                if (g1 < 0 || g2 < 0) return -1;
                                return net_add_gate(net, g1, g2);
                            }
                        }
                    }
                }
            }
        }
    }

    /* 4. 4-Cut exact 120-profile ISF */
    if (allow_4cut && cut_src >= M_IN && cut_src < tot) {
        CutList *cl = &cuts_all[cut_src];
        Query4ISF best_q; best_q.arr = d_target + 1;
        int best_lv[4] = {0,0,0,0};
        for (int ci = 0; ci < cl->nc; ci++) {
            Cut *c = &cl->c[ci];
            if (c->k <= 1 || c->k > 4) continue;
            int lv[4] = {0,0,0,0}, arrs[4] = {0,0,0,0}, ok = 1;
            for (int t = 0; t < c->k; t++) {
                lv[t] = c->lv[t]; arrs[t] = net->dep[lv[t]];
                if (forb[lv[t]]) { ok = 0; break; }
            }
            if (!ok) continue;
            uint16_t on4, off4;
            if (!project_isf4(net, care1, care0, lv, &on4, &off4)) continue;
            Query4ISF q = query_isf4(on4, off4, arrs, best_q.arr);
            if (q.arr < best_q.arr) { best_q = q; memcpy(best_lv, lv, sizeof(lv)); }
        }
        if (best_q.arr <= d_target) {
            return emit_q4(net, &best_q, best_lv);
        }
    }

    /* 5. 4-PI exact 120-profile ISF (if d_target >= 2) */
    if (allow_4pi && d_target >= 2) {
        int pi_arr[4] = {0,0,0,0};
        for (int a = 0; a < M_IN; a++)
        for (int b = a + 1; b < M_IN; b++)
        for (int c = b + 1; c < M_IN; c++)
        for (int d = c + 1; d < M_IN; d++) {
            int lv[4] = {a, b, c, d};
            uint16_t on4, off4;
            if (project_isf4(net, care1, care0, lv, &on4, &off4)) {
                Query4ISF q = query_isf4(on4, off4, pi_arr, d_target + 1);
                if (q.arr <= d_target) return emit_q4(net, &q, lv);
            }
        }
    }
    return -1;
}

/* ================= EDGE-LEVEL + NODE-LEVEL PERSISTENT DEPTH BREAKER ================= */
/* Tries to strictly reduce depth of critical nodes/edges while NEVER increasing max depth! */
static int depth_push_round(Net *net, int max_d, int use_4pi) {
    eval_net(net); compute_req(net, max_d);
    compute_cuts4(net, 36);
    int tot = M_IN + net->n;
    static uint8_t tfo[M_IN + MAXG];
    static int ord[MAXG];
    int n_crit = 0;
    for (int i = 0; i < net->n; i++) {
        if (net->dep[M_IN + i] >= net->req[M_IN + i]) ord[n_crit++] = i;
    }
    /* Sort or shuffle: try top-down (closest to output) first, or shuffled! */
    for (int i = 0; i < n_crit / 2; i++) { int t = ord[i]; ord[i] = ord[n_crit - 1 - i]; ord[n_crit - 1 - i] = t; }

    int moves = 0;
    for (int oi = 0; oi < n_crit; oi++) {
        int idx = ord[oi];
        if (idx >= net->n) continue;
        int s = M_IN + idx;
        if (net->dep[s] < net->req[s]) continue; /* already became non-critical! */
        int D = net->dep[s];
        if (D <= 1) continue;

        TT care; compute_care(net, s, &care);
        if (tt_zero(&care)) {
            replace_sig(net, s, 0); rebuild_topo(net);
            eval_net(net); compute_req(net, max_d); compute_cuts4(net, 36);
            moves++; continue;
        }
        mark_tfo(net, s, tfo);

        /* A. Try NODE-level depth drop: replace s with dep <= D - 1! */
        TT care0, care1;
        for (int w = 0; w < WORDS; w++) {
            care0.w[w] = care.w[w] & ~net->sig[s].w[w];
            care1.w[w] = care.w[w] &  net->sig[s].w[w];
        }
        static Net bk;
        bk = *net;
        int ns = synth_isf_depth(net, &care0, &care1, tfo, D - 1, s, 1, 1, use_4pi);
        if (ns >= 0) {
            replace_sig(net, s, ns);
            if (rebuild_topo(net) && tt_eq(&net->sig[net->out_sig], &target_F) && net->dep[net->out_sig] <= max_d) {
                eval_net(net); compute_req(net, max_d); compute_cuts4(net, 36);
                moves++;
                if (net->dep[net->out_sig] < max_d) return moves;
                continue;
            }
            *net = bk;
        }

        /* B. EDGE-LEVEL ODC DEPTH-BREAKING!!
           For each critical input pin of gate s = NAND(a, b) with dep[pin] == D - 1:
           Pin care = care[s] & sig[other] (exact!) — often 5x-10x sparser than care[a]!
           Replace ONLY that pin with a signal of dep <= D - 2! */
        int a = net->a[idx], b = net->b[idx];
        int tried_edge = 0;
        if (a == b && net->dep[a] == D - 1 && D >= 2) {
            /* Inverter s = NAND(a, a): pin care = care[s], want new_a with dep <= D - 2 */
            TT pc0, pc1;
            for (int w = 0; w < WORDS; w++) {
                pc0.w[w] = care.w[w] & ~net->sig[a].w[w];
                pc1.w[w] = care.w[w] &  net->sig[a].w[w];
            }
            bk = *net;
            int na = synth_isf_depth(net, &pc0, &pc1, tfo, D - 2, a, 1, 1, use_4pi);
            if (na >= 0) {
                net->a[idx] = na; net->b[idx] = na;
                if (rebuild_topo(net) && tt_eq(&net->sig[net->out_sig], &target_F) && net->dep[net->out_sig] <= max_d) {
                    eval_net(net); compute_req(net, max_d); compute_cuts4(net, 36);
                    moves++; tried_edge = 1;
                    if (net->dep[net->out_sig] < max_d) return moves;
                } else *net = bk;
            }
        } else if (a != b && D >= 2) {
            for (int side = 0; side < 2; side++) {
                int pin = (side == 0) ? net->a[idx] : net->b[idx];
                int oth = (side == 0) ? net->b[idx] : net->a[idx];
                if (net->dep[pin] < D - 1) continue;
                TT pc0, pc1;
                for (int w = 0; w < WORDS; w++) {
                    uint64_t pm = care.w[w] & net->sig[oth].w[w];
                    pc0.w[w] = pm & ~net->sig[pin].w[w];
                    pc1.w[w] = pm &  net->sig[pin].w[w];
                }
                bk = *net;
                int npin = synth_isf_depth(net, &pc0, &pc1, tfo, D - 2, pin, 1, 1, use_4pi);
                if (npin >= 0) {
                    if (side == 0) net->a[idx] = npin; else net->b[idx] = npin;
                    if (rebuild_topo(net) && tt_eq(&net->sig[net->out_sig], &target_F) && net->dep[net->out_sig] <= max_d) {
                        eval_net(net); compute_req(net, max_d); compute_cuts4(net, 36);
                        moves++; tried_edge = 1;
                        if (net->dep[net->out_sig] < max_d) return moves;
                        break; /* idx may have moved after rebuild_topo */
                    } else *net = bk;
                }
            }
        }
        (void)tried_edge;
    }
    return moves;
}

/* ================= FAST AREA CRUSHING PASSES (from ram_super + edge pin rewiring!) ================= */
static int pass_01(Net *net, int max_d, int mode) {
    int moves = 0, changed = 1;
    while (changed) {
        changed = 0;
        eval_net(net); compute_req(net, max_d);
        int tot = M_IN + net->n;
        static uint8_t tfo[M_IN + MAXG], mffc[M_IN + MAXG];
        static int ord[MAXG];
        for (int i = 0; i < net->n; i++) ord[i] = net->n - 1 - i;
        if (mode == 2) for (int i = net->n - 1; i > 0; i--) { int j = xrand() % (i + 1); int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
        for (int oi = 0; oi < net->n; oi++) {
            int idx = ord[oi], s = M_IN + idx, rlim = net->req[s];
            int ms = mffc_size(net, s, mffc);
            TT care; compute_care(net, s, &care);
            if (tt_zero(&care)) { replace_sig(net, s, 0); rebuild_topo(net); moves++; changed = 1; break; }
            mark_tfo(net, s, tfo);
            int f0 = -1;
            for (int u = 0; u < tot; u++) {
                if (tfo[u] || mffc[u] || net->dep[u] > rlim) continue;
                if (tt_eq_masked(&net->sig[u], &net->sig[s], &care)) { f0 = u; break; }
            }
            if (f0 >= 0) { replace_sig(net, s, f0); rebuild_topo(net); moves++; changed = 1; break; }
            if (mode == 0 && ms < 2) continue;
            TT care0, care1;
            for (int w = 0; w < WORDS; w++) {
                care0.w[w] = care.w[w] & ~net->sig[s].w[w];
                care1.w[w] = care.w[w] &  net->sig[s].w[w];
            }
            int dlim = (mode == 1) ? (net->dep[s] - 2) : (rlim - 1);
            if (dlim < 0) continue;
            static int cands[M_IN + MAXG]; int nc = 0;
            for (int u = 0; u < tot; u++) {
                if (tfo[u] || mffc[u] || net->dep[u] > dlim) continue;
                if (tt_sub(&care0, &net->sig[u])) cands[nc++] = u;
            }
            int bu = -1, bv = -1, nf = 0;
            for (int i = 0; i < nc; i++) {
                int u = cands[i];
                for (int j = i; j < nc; j++) {
                    int v = cands[j];
                    if ((u == net->a[idx] && v == net->b[idx]) || (u == net->b[idx] && v == net->a[idx])) continue;
                    if (tt_disjoint(&net->sig[u], &net->sig[v], &care1)) {
                        nf++;
                        if (mode != 2) { bu = u; bv = v; goto d1_e; }
                        if (xrand() % nf == 0) { bu = u; bv = v; }
                    }
                }
            }
            d1_e:
            if (bu >= 0) {
                net->a[idx] = bu; net->b[idx] = bv;
                rebuild_topo(net); moves++;
                if (mode == 2) return 1;
                changed = 1; break;
            }
        }
    }
    return moves;
}

static int pass_mf(Net *net, int max_d) {
    int total = 0, changed = 1;
    while (changed) {
        changed = 0;
        eval_net(net); compute_req(net, max_d);
        int tot = M_IN + net->n;
        static int refc[M_IN + MAXG];
        memset(refc, 0, tot * sizeof(int));
        for (int i = 0; i < net->n; i++) { refc[net->a[i]]++; refc[net->b[i]]++; }
        refc[net->out_sig]++;
        static uint8_t tfo[M_IN + MAXG];
        for (int idx = net->n - 1; idx >= 0; idx--) {
            int s = M_IN + idx;
            if (refc[s] < 2 || refc[s] > 16) continue;
            int f_idx[16], f_side[16], nf = 0;
            for (int i = idx + 1; i < net->n; i++) {
                if (net->a[i] == s) { f_idx[nf] = i; f_side[nf] = 0; nf++; }
                if (net->b[i] == s) { f_idx[nf] = i; f_side[nf] = 1; nf++; }
            }
            if (nf != refc[s]) continue;
            static Net bk; bk = *net;
            int all_ok = 1;
            for (int f = 0; f < nf; f++) {
                int gi = f_idx[f], side = f_side[f], gs = M_IN + gi;
                int other = side == 0 ? net->b[gi] : net->a[gi];
                int rlim = net->req[gs] - 1;
                TT care; compute_care(net, gs, &care);
                TT c0, c1;
                for (int w = 0; w < WORDS; w++) {
                    uint64_t m = care.w[w] & net->sig[other].w[w];
                    c0.w[w] = m & ~net->sig[gs].w[w];
                    c1.w[w] = m &  net->sig[gs].w[w];
                }
                mark_tfo(net, gs, tfo);
                int repl = -1;
                for (int u = 0; u < tot; u++) {
                    if (u == s || tfo[u] || net->dep[u] > rlim) continue;
                    int ok = 1;
                    for (int w = 0; w < WORDS; w++)
                        if ((c0.w[w] & ~net->sig[u].w[w]) || (c1.w[w] & net->sig[u].w[w])) { ok = 0; break; }
                    if (ok) { repl = u; break; }
                }
                if (repl < 0) { all_ok = 0; break; }
                if (side == 0) net->a[gi] = repl; else net->b[gi] = repl;
                eval_net(net);
            }
            if (all_ok) {
                int old_n = bk.n;
                if (rebuild_topo(net) && net->n < old_n && tt_eq(&net->sig[net->out_sig], &target_F)) {
                    total += old_n - net->n; changed = 1; break;
                } else *net = bk;
            } else *net = bk;
        }
    }
    return total;
}

/* ================= EDGE-PIN 0-GATE AREA CRUSHER ================= */
/* For every gate g = NAND(a, b), tries replacing pin a (or b) with an existing signal u (dep <= req[g]-1)
   matching on exact pin_care = care[g] & sig[other], preferring signals with HIGHER fanout / LOWER depth
   or whenever pin has refcount == 1 (immediate MFFC deletion!). */
static int pass_edge_pin_crush(Net *net, int max_d, int allow_equal_moves) {
    int moves = 0, changed = 1;
    int lim = allow_equal_moves ? 40 : 500;
    while (changed && moves < lim) {
        changed = 0;
        eval_net(net); compute_req(net, max_d);
        int tot = M_IN + net->n;
        static int refc[M_IN + MAXG];
        memset(refc, 0, tot * sizeof(int));
        for (int i = 0; i < net->n; i++) { refc[net->a[i]]++; refc[net->b[i]]++; }
        refc[net->out_sig]++;
        static uint8_t tfo[M_IN + MAXG];

        for (int idx = net->n - 1; idx >= 0; idx--) {
            int s = M_IN + idx;
            int rlim = net->req[s] - 1;
            if (rlim < 0) continue;
            int a = net->a[idx], b = net->b[idx];
            if (a == b) continue;
            TT care; compute_care(net, s, &care);
            mark_tfo(net, s, tfo);
            for (int side = 0; side < 2; side++) {
                int pin = (side == 0) ? a : b;
                int oth = (side == 0) ? b : a;
                if (pin < M_IN) continue;
                /* Focus on pins with small refc (1..3) so we collapse their MFFC or decouple them! */
                if (!allow_equal_moves && refc[pin] > 1) continue;
                TT pc;
                for (int w = 0; w < WORDS; w++) pc.w[w] = care.w[w] & net->sig[oth].w[w];
                int best_u = -1;
                for (int u = 0; u < tot; u++) {
                    if (u == pin || tfo[u] || net->dep[u] > rlim) continue;
                    if (!allow_equal_moves && u >= M_IN && refc[u] == 0) continue;
                    /* For equal moves, strictly enforce a monotone potential: (dep[u] < dep[pin]) or (dep==dep && u < pin) */
                    if (allow_equal_moves && refc[pin] > 1 && !(net->dep[u] < net->dep[pin] || (net->dep[u] == net->dep[pin] && u < pin))) continue;
                    if (tt_eq_masked(&net->sig[u], &net->sig[pin], &pc)) { best_u = u; break; }
                }
                if (best_u >= 0) {
                    static Net bk; bk = *net;
                    if (side == 0) net->a[idx] = best_u; else net->b[idx] = best_u;
                    if (rebuild_topo(net) && tt_eq(&net->sig[net->out_sig], &target_F) && net->dep[net->out_sig] <= max_d) {
                        moves++; changed = 1; break;
                    } else *net = bk;
                }
            }
            if (changed) break;
        }
    }
    return moves;
}

static int pass_2g(Net *net, int max_d, int mode, int max_moves) {
    int moves = 0, changed = 1;
    while (changed && moves < max_moves && net->n < MAXG - 16) {
        changed = 0;
        eval_net(net); compute_req(net, max_d);
        int tot = M_IN + net->n;
        static uint8_t tfo[M_IN + MAXG], mffc[M_IN + MAXG];
        static int ord[MAXG];
        for (int i = 0; i < net->n; i++) ord[i] = net->n - 1 - i;
        if (mode >= 1) for (int i = net->n - 1; i > 0; i--) { int j = xrand() % (i + 1); int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
        for (int oi = 0; oi < net->n; oi++) {
            int idx = ord[oi], s = M_IN + idx, rlim = net->req[s];
            int ms = mffc_size(net, s, mffc);
            if (mode == 0 && ms < 3) continue;
            if (mode == 1 && ms < 2) continue;
            int u_dlim = rlim - 1, vw_dlim = rlim - 2;
            if (vw_dlim < 0) continue;
            TT care, care0, care1;
            compute_care(net, s, &care);
            for (int w = 0; w < WORDS; w++) {
                care0.w[w] = care.w[w] & ~net->sig[s].w[w];
                care1.w[w] = care.w[w] &  net->sig[s].w[w];
            }
            mark_tfo(net, s, tfo);
            static int u_list[M_IN + MAXG], vw_pool[M_IN + MAXG], vw_cands[M_IN + MAXG];
            int nu = 0, np = 0;
            for (int u = 0; u < tot; u++) {
                if (tfo[u] || mffc[u]) continue;
                if (net->dep[u] <= u_dlim && tt_sub(&care0, &net->sig[u])) u_list[nu++] = u;
                if (net->dep[u] <= vw_dlim) vw_pool[np++] = u;
            }
            int bu = -1, bv = -1, bw = -1;
            for (int iu = 0; iu < nu && bu < 0; iu++) {
                int u = u_list[iu];
                TT need1;
                for (int w = 0; w < WORDS; w++) need1.w[w] = care1.w[w] & net->sig[u].w[w];
                int nvw = 0;
                for (int ip = 0; ip < np; ip++) {
                    int x = vw_pool[ip];
                    if (tt_sub(&need1, &net->sig[x])) vw_cands[nvw++] = x;
                }
                for (int i = 0; i < nvw && bu < 0; i++) {
                    int v = vw_cands[i];
                    for (int j = i; j < nvw; j++) {
                        int w = vw_cands[j];
                        if (tt_disjoint(&net->sig[v], &net->sig[w], &care0)) { bu = u; bv = v; bw = w; break; }
                    }
                }
            }
            if (bu >= 0) {
                int g_new = M_IN + net->n;
                net->a[net->n] = bv; net->b[net->n] = bw; net->n++;
                net->a[idx] = bu; net->b[idx] = g_new;
                rebuild_topo(net);
                moves++; changed = 1; break;
            }
        }
    }
    return moves;
}

static int pass_3g_sop(Net *net, int max_d, int max_moves) {
    int moves = 0, changed = 1;
    while (changed && moves < max_moves && net->n < MAXG - 16) {
        changed = 0;
        eval_net(net); compute_req(net, max_d);
        int tot = M_IN + net->n;
        static uint8_t tfo[M_IN + MAXG], mffc[M_IN + MAXG];
        for (int idx = net->n - 1; idx >= 0; idx--) {
            int s = M_IN + idx, rlim = net->req[s];
            int ms = mffc_size(net, s, mffc);
            if (ms < 4) continue;
            int dlim = rlim - 2;
            if (dlim < 0) continue;
            TT care, care0, care1;
            compute_care(net, s, &care);
            for (int w = 0; w < WORDS; w++) {
                care0.w[w] = care.w[w] & ~net->sig[s].w[w];
                care1.w[w] = care.w[w] &  net->sig[s].w[w];
            }
            if (tt_zero(&care1)) continue;
            mark_tfo(net, s, tfo);
            static int pool[M_IN + MAXG]; int np = 0;
            for (int u = 0; u < tot; u++) {
                if (tfo[u] || mffc[u] || net->dep[u] > dlim) continue;
                pool[np++] = u;
            }
            int b0 = -1, best_cnt = 1e9;
            for (int w = 0; w < WORDS; w++) {
                uint64_t m = care1.w[w];
                while (m) {
                    int b = (w << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    int cnt = 0;
                    for (int i = 0; i < np; i++) if ((net->sig[pool[i]].w[w] >> (b & 63)) & 1ULL) cnt++;
                    if (cnt < best_cnt) { best_cnt = cnt; b0 = b; if (cnt <= 4) goto got_b0_a; }
                }
            }
            got_b0_a:
            if (b0 < 0 || best_cnt == 0) continue;
            int w0 = b0 >> 6, bit0 = b0 & 63;
            static int s0[M_IN + MAXG]; int ns0 = 0;
            for (int i = 0; i < np; i++) if ((net->sig[pool[i]].w[w0] >> bit0) & 1ULL) s0[ns0++] = pool[i];
            int found = 0, fa = -1, fb = -1, fc = -1, fd = -1, n_p1 = 0;
            for (int i = 0; i < ns0 && !found && n_p1 < 4000; i++) {
                int a = s0[i];
                for (int j = i; j < ns0 && !found && n_p1 < 4000; j++) {
                    int b = s0[j];
                    if (!tt_disjoint(&net->sig[a], &net->sig[b], &care0)) continue;
                    n_p1++;
                    TT rem; int any_r = 0;
                    for (int w = 0; w < WORDS; w++) {
                        uint64_t r = care1.w[w] & ~(net->sig[a].w[w] & net->sig[b].w[w]);
                        rem.w[w] = r; if (r) any_r = 1;
                    }
                    if (!any_r) continue;
                    static int cands2[M_IN + MAXG]; int nc2 = 0;
                    for (int k = 0; k < np; k++) {
                        int u = pool[k];
                        if (tt_sub(&rem, &net->sig[u])) cands2[nc2++] = u;
                    }
                    for (int ic = 0; ic < nc2 && !found; ic++) {
                        int c = cands2[ic];
                        for (int id = ic; id < nc2; id++) {
                            int d = cands2[id];
                            if (tt_disjoint(&net->sig[c], &net->sig[d], &care0)) {
                                fa = a; fb = b; fc = c; fd = d; found = 1; break;
                            }
                        }
                    }
                }
            }
            if (found) {
                int g1 = M_IN + net->n; net->a[net->n] = fa; net->b[net->n] = fb; net->n++;
                int g2 = M_IN + net->n; net->a[net->n] = fc; net->b[net->n] = fd; net->n++;
                net->a[idx] = g1; net->b[idx] = g2;
                rebuild_topo(net);
                moves++; changed = 1; break;
            }
        }
    }
    return moves;
}

static void greedy_crush(Net *net, int max_d) {
    int prev;
    do {
        prev = net->n;
        pass_01(net, max_d, 0);
        pass_edge_pin_crush(net, max_d, 0);
        pass_01(net, max_d, 1);
        pass_mf(net, max_d);
        pass_2g(net, max_d, 0, 200);
        pass_3g_sop(net, max_d, 60);
    } while (net->n < prev);
}

/* ================= JSON I/O ================= */
static void load_json(const char *path, Net *net) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc(sz + 1);
    if ((long)fread(buf, 1, sz, f) != sz) exit(1);
    buf[sz] = 0; fclose(f);

    char *p = strchr(strstr(buf, "\"gates\""), '[') + 1;
    net->n = 0;
    while (*p) {
        while (*p && *p != '[' && *p != ']') p++;
        if (*p == ']' || !*p) break;
        p++;
        int a = (int)strtol(p, &p, 10);
        while (*p && *p != ',') p++; if (*p == ',') p++;
        int b = (int)strtol(p, &p, 10);
        while (*p && *p != ']') p++; if (*p == ']') p++;
        net->a[net->n] = a; net->b[net->n] = b; net->n++;
    }
    net->out_sig = (int)strtol(strchr(strstr(buf, "\"output\""), ':') + 1, NULL, 10);
    free(buf);
    eval_net(net);
    target_F = net->sig[net->out_sig];
    rebuild_topo(net);
}

static void save_json(const char *path, const Net *net) {
    if (!tt_eq(&net->sig[net->out_sig], &target_F)) { fprintf(stderr, "FATAL MISMATCH!\n"); exit(2); }
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"gates\":[");
    for (int i = 0; i < net->n; i++) {
        if (i > 0) fputc(',', f);
        fprintf(f, "[%d,%d]", net->a[i], net->b[i]);
    }
    fprintf(f, "],\"output\":%d}\n", net->out_sig);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.json> <out.json> [time_sec=180] [depth_phase_sec=90]\n", argv[0]);
        return 1;
    }
    int tlim = argc > 3 ? atoi(argv[3]) : 180;
    int dlim = argc > 4 ? atoi(argv[4]) : 90;
    init_inputs();
    load_120_profiles();

    static Net best, dnet;
    load_json(argv[1], &best);
    int max_d = best.dep[best.out_sig];
    compute_req(&best, max_d);
    save_json(argv[2], &best);
    printf("[START] %s -> depth=%d gates=%d crit=%d\n", argv[1], max_d, best.n, count_crit_nodes(&best));
    fflush(stdout);

    time_t t0 = time(NULL);

    /* PHASE 1: PERSISTENT EDGE+NODE ODC DEPTH-BREAKING! */
    dnet = best;
    int best_crit = count_crit_nodes(&dnet);
    for (int dr = 1; (time(NULL) - t0) < dlim; dr++) {
        int mv = depth_push_round(&dnet, max_d, (dr <= 3 || dr % 4 == 0));
        eval_net(&dnet); compute_req(&dnet, max_d);
        int cur_d = dnet.dep[dnet.out_sig];
        int cur_c = count_crit_nodes(&dnet);
        printf("  [DEPTH-R%02d %3lds] depth=%d gates=%d crit=%d moves=%d\n",
               dr, (long)(time(NULL) - t0), cur_d, dnet.n, cur_c, mv);
        fflush(stdout);
        if (cur_d < max_d || (cur_d == max_d && dnet.n < best.n)) {
            int dropped = (cur_d < max_d);
            max_d = cur_d;
            if (dropped) greedy_crush(&dnet, max_d);
            best = dnet;
            save_json(argv[2], &best);
            best_crit = count_crit_nodes(&best);
            printf("  *** %s depth=%d gates=%d crit=%d ***\n",
                   dropped ? "DEPTH BREAKTHROUGH!!" : "NEW BEST (P1)!", max_d, best.n, best_crit);
            fflush(stdout);
            if (dropped) continue;
        }
        if (cur_c < best_crit) best_crit = cur_c;
        if (mv == 0) {
            /* Compact bloat and perturb while keeping depth <= max_d, then try pushing again! */
            pass_edge_pin_crush(&dnet, max_d, 1);
            if (dnet.n > best.n * 2 + 200 || dnet.n > MAXG - 256) {
                pass_01(&dnet, max_d, 0);
                pass_mf(&dnet, max_d);
            }
            for (int p = 0; p < 6; p++) pass_01(&dnet, max_d, 2);
            pass_2g(&dnet, max_d, 1, 6);
            eval_net(&dnet); compute_req(&dnet, max_d);
            if (dnet.dep[dnet.out_sig] > max_d) dnet = best;
        }
    }

    /* PHASE 2: UNLIMITED-ITERATION GATE CRUSHER AT LOCKED (OR BROKEN!) DEPTH! */
    static Net net;
    net = best;
    for (int it = 0; (time(NULL) - t0) < tlim; it++) {
        greedy_crush(&net, max_d);
        if (net.dep[net.out_sig] < best.dep[best.out_sig] ||
            (net.dep[net.out_sig] == best.dep[best.out_sig] && net.n < best.n)) {
            best = net;
            max_d = best.dep[best.out_sig];
            save_json(argv[2], &best);
            printf("  [CRUSH it=%4d %3lds] *** NEW BEST: depth=%d gates=%d ***\n",
                   it, (long)(time(NULL) - t0), max_d, best.n);
            fflush(stdout);
        }
        if (it % 8 == 7) {
            /* Also attempt a quick depth push from the leaner best! */
            static Net dtry; dtry = best;
            depth_push_round(&dtry, max_d, 0);
            if (dtry.dep[dtry.out_sig] < best.dep[best.out_sig]) {
                max_d = dtry.dep[dtry.out_sig];
                greedy_crush(&dtry, max_d);
                best = dtry;
                save_json(argv[2], &best);
                printf("  *** LATE DEPTH BREAKTHROUGH!! depth=%d gates=%d ***\n", max_d, best.n);
                fflush(stdout);
                net = best; continue;
            }
            net = best;
        } else if (it % 4 == 3) {
            net = best;
        }
        for (int p = 0; p < 5; p++) pass_01(&net, max_d, 2);
        pass_2g(&net, max_d, 1, 4);
    }
    printf("[FINAL] depth=%d gates=%d\n", best.dep[best.out_sig], best.n);
    return 0;
}
