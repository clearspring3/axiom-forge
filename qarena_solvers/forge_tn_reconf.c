#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>

/* forge_tn_reconf.c — Exact k<=14 Subtree Dynamic Programming + Tree-Rotation Reconfigurer
   for QArena tnc (syc-20-b21-cap32) and mldplan (mld-surface5-si1000-p2e-3)!
   - Exact binary contraction tree over T leaves (up to 32768) and T-1 internal nodes.
   - Exact O(3^k) subset DP over arbitrary k-leaf subtrees (k = 10..14) rooted at high-cost nodes!
   - Exact Sethi-Ullman minimum-peak DFS post-order path emission + full peak <= 2^cap verification!
   - Strictly single-threaded BELOW_NORMAL, 0% GPU. */

#define MAX_NODES 65536
#define MAX_BONDS 48
#define MAX_K 14

typedef struct {
    int left, right, parent;
    int nb;
    int b[MAX_BONDS]; /* sorted open bond IDs */
    uint64_t cost;    /* 1ULL << ((|L| + |R| + |C|)/2) for internal nodes, 0 for leaves */
} Node;

static int T, B, CAP, NSLICES;
static Node *N;
static int g_root;

static inline int xor_sorted(const int *a, int na, const int *b, int nb, int *out) {
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) out[k++] = a[i++];
        else if (b[j] < a[i]) out[k++] = b[j++];
        else { i++; j++; }
    }
    while (i < na) out[k++] = a[i++];
    while (j < nb) out[k++] = b[j++];
    return k;
}

static inline int count_shared(const int *a, int na, const int *b, int nb) {
    int i = 0, j = 0, c = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) i++;
        else if (b[j] < a[i]) j++;
        else { c++; i++; j++; }
    }
    return c;
}

static void recompute_node(int u) {
    if (u < T) { N[u].cost = 0; return; }
    int l = N[u].left, r = N[u].right;
    int nc = xor_sorted(N[l].b, N[l].nb, N[r].b, N[r].nb, N[u].b);
    N[u].nb = nc;
    int sh = (N[l].nb + N[r].nb + nc) >> 1;
    N[u].cost = (sh < 63) ? (1ULL << sh) : (1ULL << 62);
}

static uint64_t total_cost(void) {
    uint64_t s = 0;
    for (int u = T; u < 2 * T - 1; u++) s += N[u].cost;
    return s;
}

/* Sethi-Ullman minimum-peak DFS post-order schedule emission & exact peak calculation!
   peak_req[u] = minimum extra live elements above the inputs of subtree u needed to contract u.
   Wait: inputs are ALREADY live at start!
   Exact verifier rule:
     start with live_total = sum_{i < T} 2^|I_i|.
     At step (l, r) -> u:
       step_peak = live_total + 2^|u|;
       live_total += 2^|u| - 2^|l| - 2^|r|.
   Let delta[u] = 2^|u| - sum_{leaves i in u} 2^|i| (net change in live_total after contracting u!).
   To minimize peak over subtree u = (l, r), we want to contract the child with SMALLER (peak_need - delta),
   or specifically:
   Let mem_need[u] = max peak ABOVE initial live_total of subtree u during contracting u!
   Wait: if we contract l first, max above start is max(mem_need[l], delta[l] + mem_need[r], delta[l] + delta[r] + 2^|u| + 2^|l|? Wait:
   before contracting (l, r), live_total increased by delta[l] + delta[r], and step_peak adds 2^|u|!).
   So:
     order (l, r): need_lr = max(mem_need[l], delta[l] + mem_need[r], delta[l] + delta[r] + (1ULL << N[u].nb))
     order (r, l): need_rl = max(mem_need[r], delta[r] + mem_need[l], delta[l] + delta[r] + (1ULL << N[u].nb))
   We simply pick whichever of need_lr vs need_rl is smaller! 100% EXACT OPTIMAL PEAK ORDERING FOR ANY BINARY TREE!! */
static int64_t g_delta[MAX_NODES];
static int64_t g_need[MAX_NODES];
static uint8_t g_swap_ord[MAX_NODES];

static void compute_sethi_ullman(int u) {
    if (u < T) {
        g_delta[u] = 0;
        g_need[u] = 0;
        g_swap_ord[u] = 0;
        return;
    }
    int l = N[u].left, r = N[u].right;
    compute_sethi_ullman(l);
    compute_sethi_ullman(r);
    int64_t sz_l = 1LL << N[l].nb;
    int64_t sz_r = 1LL << N[r].nb;
    int64_t sz_u = 1LL << N[u].nb;
    int64_t fin = g_delta[l] + g_delta[r] + sz_u;
    int64_t need_lr = g_need[l];
    if (g_delta[l] + g_need[r] > need_lr) need_lr = g_delta[l] + g_need[r];
    if (fin > need_lr) need_lr = fin;

    int64_t need_rl = g_need[r];
    if (g_delta[r] + g_need[l] > need_rl) need_rl = g_delta[r] + g_need[l];
    if (fin > need_rl) need_rl = fin;

    if (need_rl < need_lr) {
        g_swap_ord[u] = 1;
        g_need[u] = need_rl;
    } else {
        g_swap_ord[u] = 0;
        g_need[u] = need_lr;
    }
    g_delta[u] = g_delta[l] + g_delta[r] + sz_u - sz_l - sz_r;
}

static uint64_t exact_tree_peak(void) {
    compute_sethi_ullman(g_root);
    int64_t init_live = 0;
    for (int i = 0; i < T; i++) init_live += (1LL << N[i].nb);
    return (uint64_t)(init_live + g_need[g_root]);
}

/* Emit SSA path in exact optimal Sethi-Ullman post-order */
static int g_emit_id[MAX_NODES];
static int g_path_a[MAX_NODES], g_path_b[MAX_NODES], g_nsteps;

static void emit_dfs(int u) {
    if (u < T) { g_emit_id[u] = u; return; }
    int first = g_swap_ord[u] ? N[u].right : N[u].left;
    int second = g_swap_ord[u] ? N[u].left : N[u].right;
    emit_dfs(first);
    emit_dfs(second);
    g_path_a[g_nsteps] = g_emit_id[first];
    g_path_b[g_nsteps] = g_emit_id[second];
    g_emit_id[u] = T + g_nsteps;
    g_nsteps++;
}

static void save_path(const char *out_path) {
    compute_sethi_ullman(g_root);
    g_nsteps = 0;
    emit_dfs(g_root);
    FILE *f = fopen(out_path, "w");
    for (int s = 0; s < g_nsteps; s++) fprintf(f, "%d %d\n", g_path_a[s], g_path_b[s]);
    fclose(f);
}

/* Exact k<=14 Subtree DP!
   Given root node `r` and its `k` frontier leaves `leaves[0..k-1]` plus `k-1` internal node IDs `internals[0..k-2]`
   (with internals[k-2] == r):
   Finds the GLOBALLY OPTIMAL binary contraction tree over `leaves[0..k-1]`! */
static uint64_t dp_cost[1 << MAX_K];
static uint16_t dp_split[1 << MAX_K];
static int dp_deg[1 << MAX_K];
static int sh_mat[MAX_K][MAX_K];

static int g_rebuilt_ptr;
static int rebuild_dp_tree(int mask, const int *leaves, const int *internals, int root_id) {
    if ((mask & (mask - 1)) == 0) {
        int bit = __builtin_ctz(mask);
        return leaves[bit];
    }
    int u = (root_id >= 0) ? root_id : internals[g_rebuilt_ptr++];
    int a = dp_split[mask];
    int b = mask ^ a;
    int cl = rebuild_dp_tree(a, leaves, internals, -1);
    int cr = rebuild_dp_tree(b, leaves, internals, -1);
    N[u].left = cl; N[u].right = cr;
    N[cl].parent = u; N[cr].parent = u;
    recompute_node(u);
    return u;
}

static inline uint64_t xr64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

/* Extract a subtree of size k rooted at `r` using strategy `strat`:
   0 = always split highest-cost frontier node
   1 = split highest-degree frontier node
   2 = weighted-random / randomized frontier expansion */
static int optimize_subtree(int r, int k_target, int strat, uint64_t *rng, uint64_t *io_tot_cost, uint64_t cap_limit) {
    if (r < T) return 0;
    int leaves[MAX_K], internals[MAX_K];
    int nl = 1, ni = 0;
    leaves[0] = r;

    while (nl < k_target) {
        /* Pick an internal node among leaves[0..nl-1] to expand */
        int pick = -1;
        uint64_t best_sc = 0;
        for (int i = 0; i < nl; i++) {
            int u = leaves[i];
            if (u < T) continue;
            uint64_t sc = 0;
            if (strat == 0) sc = N[u].cost + 1;
            else if (strat == 1) sc = (uint64_t)N[u].nb * 1000000ULL + (N[u].cost >> 10) + 1;
            else sc = (xr64(rng) & 0xFFFFF) + (N[u].cost > 1000 ? 0x80000 : 1);
            if (sc > best_sc) { best_sc = sc; pick = i; }
        }
        if (pick < 0) break;
        int u = leaves[pick];
        internals[ni++] = u;
        leaves[pick] = N[u].left;
        leaves[nl++] = N[u].right;
    }
    if (nl < 4) return 0;

    /* Compute current subtree cost */
    uint64_t old_sub_cost = 0;
    for (int i = 0; i < ni; i++) old_sub_cost += N[internals[i]].cost;

    /* Precompute shared-bond matrix sh_mat[i][j] */
    for (int i = 0; i < nl; i++) {
        sh_mat[i][i] = 0;
        for (int j = i + 1; j < nl; j++) {
            int c = count_shared(N[leaves[i]].b, N[leaves[i]].nb, N[leaves[j]].b, N[leaves[j]].nb);
            sh_mat[i][j] = sh_mat[j][i] = c;
        }
    }

    int full = (1 << nl) - 1;
    dp_deg[0] = 0;
    for (int m = 1; m <= full; m++) {
        int b = __builtin_ctz(m);
        int prev = m ^ (1 << b);
        int sh = 0;
        int tmp = prev;
        while (tmp) {
            int j = __builtin_ctz(tmp);
            sh += sh_mat[b][j];
            tmp &= tmp - 1;
        }
        dp_deg[m] = dp_deg[prev] + N[leaves[b]].nb - 2 * sh;
    }

    const uint64_t INF = 1ULL << 62;
    for (int m = 1; m <= full; m++) dp_cost[m] = INF;
    for (int i = 0; i < nl; i++) dp_cost[1 << i] = 0;

    for (int m = 3; m <= full; m++) {
        if ((m & (m - 1)) == 0) continue;
        if (dp_deg[m] >= CAP) continue; /* cannot exceed peak cap */
        int lsb = m & -m;
        uint64_t best = INF;
        uint16_t best_a = 0;
        int deg_m = dp_deg[m];
        /* Iterate proper non-empty subsets a of m containing lsb (cuts iterations in half!) */
        int rest = m ^ lsb;
        for (int sub = rest; sub > 0; sub = (sub - 1) & rest) {
            int a = lsb | (rest ^ sub); /* contains lsb, proper subset of m */
            int b = m ^ a;
            uint64_t ca = dp_cost[a], cb = dp_cost[b];
            if (ca >= best || cb >= best) continue;
            int sh = (dp_deg[a] + dp_deg[b] + deg_m) >> 1;
            uint64_t step = (sh < 62) ? (1ULL << sh) : INF;
            uint64_t tot = ca + cb + step;
            if (tot < best) { best = tot; best_a = (uint16_t)a; }
        }
        /* Also sub == 0 -> a = lsb, b = rest */
        {
            int a = lsb, b = rest;
            uint64_t cb = dp_cost[b];
            if (cb < best) {
                int sh = (dp_deg[a] + dp_deg[b] + deg_m) >> 1;
                uint64_t step = (sh < 62) ? (1ULL << sh) : INF;
                uint64_t tot = cb + step;
                if (tot < best) { best = tot; best_a = (uint16_t)a; }
            }
        }
        dp_cost[m] = best;
        dp_split[m] = best_a;
    }

    if (dp_cost[full] >= old_sub_cost) return 0;

    /* Save backup of internals & leaf parents in case peak exceeds cap! */
    Node bak_int[MAX_K];
    int bak_lpar[MAX_K];
    for (int i = 0; i < ni; i++) bak_int[i] = N[internals[i]];
    for (int i = 0; i < nl; i++) bak_lpar[i] = N[leaves[i]].parent;
    int r_parent = N[r].parent;

    /* Build list of non-root internals */
    int nonroot[MAX_K], nr = 0;
    for (int i = 0; i < ni; i++) if (internals[i] != r) nonroot[nr++] = internals[i];
    g_rebuilt_ptr = 0;
    rebuild_dp_tree(full, leaves, nonroot, r);
    N[r].parent = r_parent;

    uint64_t pk = exact_tree_peak();
    if (pk > cap_limit) {
        /* Roll back! */
        for (int i = 0; i < ni; i++) N[internals[i]] = bak_int[i];
        for (int i = 0; i < nl; i++) N[leaves[i]].parent = bak_lpar[i];
        return 0;
    }

    *io_tot_cost -= (old_sub_cost - dp_cost[full]);
    return 1;
}

typedef struct { int u; uint64_t cost; } NodeCost;
static int cmp_nc(const void *a, const void *b) {
    uint64_t ca = ((const NodeCost *)a)->cost, cb = ((const NodeCost *)b)->cost;
    return (cb > ca) ? 1 : (cb < ca ? -1 : 0);
}

int main(int argc, char **argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    if (argc < 4) { printf("Usage: forge_tn_reconf <in.txt> <out.txt> <seconds>\n"); return 1; }
    int secs = atoi(argv[3]);
    FILE *f = fopen(argv[1], "r");
    if (!f) { printf("Cannot open %s\n", argv[1]); return 1; }
    fscanf(f, "%d %d %d %d", &T, &B, &CAP, &NSLICES);
    N = (Node *)calloc((size_t)(2 * T), sizeof(Node));
    for (int i = 0; i < T; i++) {
        int nb; fscanf(f, "%d", &nb);
        N[i].nb = nb; N[i].left = N[i].right = N[i].parent = -1;
        for (int j = 0; j < nb; j++) fscanf(f, "%d", &N[i].b[j]);
        /* Insertion sort bonds */
        for (int j = 1; j < nb; j++) {
            int v = N[i].b[j], k = j - 1;
            while (k >= 0 && N[i].b[k] > v) { N[i].b[k+1] = N[i].b[k]; k--; }
            N[i].b[k+1] = v;
        }
    }
    for (int s = 0; s < T - 1; s++) {
        int a, b; fscanf(f, "%d %d", &a, &b);
        int u = T + s;
        N[u].left = a; N[u].right = b; N[u].parent = -1;
        N[a].parent = u; N[b].parent = u;
        recompute_node(u);
    }
    fclose(f);
    g_root = 2 * T - 2;
    uint64_t cap_limit = 1ULL << CAP;
    uint64_t cur_cost = total_cost();
    uint64_t init_cost = cur_cost;
    uint64_t cur_peak = exact_tree_peak();
    printf("Loaded T=%d B=%d CAP=2^%d slices=%d | START per_slice=%llu (total=%llu) peak=%llu (2^%.4f)\n",
           T, B, CAP, NSLICES, (unsigned long long)cur_cost, (unsigned long long)(cur_cost << NSLICES),
           (unsigned long long)cur_peak, log2((double)cur_peak));
    fflush(stdout);
    save_path(argv[2]);

    uint64_t rng = 0x517cc1b727220a95ULL ^ (uint64_t)GetTickCount64();
    NodeCost *nc = (NodeCost *)malloc((size_t)T * sizeof(NodeCost));
    DWORD t_start = GetTickCount();

    int round = 0;
    while ((int)(GetTickCount() - t_start) < secs * 1000) {
        round++;
        int m = 0;
        for (int u = T; u < 2 * T - 1; u++) nc[m++] = (NodeCost){u, N[u].cost};
        qsort(nc, m, sizeof(NodeCost), cmp_nc);

        int hits = 0;
        int topN = m < 350 ? m : 350;
        /* Pass 1: exact k=12, 13, 14 DP on top high-cost nodes! */
        int k_use = (round == 1) ? 12 : ((round % 3 == 0) ? 14 : 13);
        int strat = (round - 1) % 3;
        for (int i = 0; i < topN; i++) {
            if ((int)(GetTickCount() - t_start) >= secs * 1000) break;
            if (optimize_subtree(nc[i].u, k_use, strat, &rng, &cur_cost, cap_limit)) {
                hits++;
            }
        }
        /* Pass 2: random nodes across the entire tree (catches medium-cost regions!) */
        for (int i = 0; i < 400; i++) {
            if ((int)(GetTickCount() - t_start) >= secs * 1000) break;
            int u = T + (int)(xr64(&rng) % (T - 1));
            if (optimize_subtree(u, 12, 2, &rng, &cur_cost, cap_limit)) hits++;
        }
        if (hits > 0) {
            uint64_t pk = exact_tree_peak();
            double pct = 100.0 * (double)(init_cost - cur_cost) / (double)init_cost;
            printf("Round %2d (k=%d s=%d): hits=%3d | per_slice=%llu (SAVED %.4f%%!!) peak=2^%.4f\n",
                   round, k_use, strat, hits, (unsigned long long)cur_cost, pct, log2((double)pk));
            fflush(stdout);
            save_path(argv[2]);
        }
    }
    uint64_t final_pk = exact_tree_peak();
    printf("FINAL: per_slice=%llu (was %llu, SAVED %llu = %.4f%%!!) peak=%llu\n",
           (unsigned long long)cur_cost, (unsigned long long)init_cost,
           (unsigned long long)(init_cost - cur_cost),
           100.0 * (double)(init_cost - cur_cost) / (double)init_cost,
           (unsigned long long)final_pk);
    free(nc); free(N);
    return 0;
}
