// forge_fermion_tt_v3.c
// AXIOM-FORGE Height-Balanced 2D Minimum-Perimeter + Maxweight-Penalized Ternary-Tree Optimizer
// + Exact 2-Spin CAR-Valid Exporter (tensors spin-0 dummy_pauli onto every spin-1 Majorana!)
// for QArena `fermion` board (hub8x8, hub16x16, hub32x32)!
//
// Compile: gcc -O3 -march=native -fopenmp -o forge_fermion_tt_v3 forge_fermion_tt_v3.c -lm
// Usage:
//   ./forge_fermion_tt_v3 <lx> <ly> <seconds> <out_prefix> [threads=2] [target_mw=0] [init:rect|hilbert|<sub.tt>]

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_M_SITES 1024
#define MAX_MAJ 2048
#define MAX_TERMS 5120

static inline uint64_t xr64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}
static inline double urand(uint64_t *s) {
    return (xr64(s) >> 11) * (1.0 / 9007199254740992.0);
}
static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    int lx, ly, M, T, hop_T;
    int term_a[MAX_TERMS], term_b[MAX_TERMS];
    int maj_deg[MAX_MAJ];
    int maj_terms[MAX_MAJ][8];
    int grid_deg[MAX_M_SITES];
    int grid_nbr[MAX_M_SITES][4];

    int root;
    int parent[MAX_M_SITES];
    int n_child[MAX_M_SITES];
    int child[MAX_M_SITES][3];
    int depth[MAX_M_SITES];

    int maj_node[MAX_MAJ];
    int node_nleaf[MAX_M_SITES];
    int node_leaf[MAX_M_SITES][3];
    int dummy_node;

    int raw_total;
    int max_w;
    int pen_total; // raw_total + penalty for terms exceeding target_mw!
    int target_mw;
    int mw_pen;    // penalty multiplier per unit excess above target_mw

    uint8_t in_sub[MAX_M_SITES];
    uint8_t in_sub2[MAX_M_SITES];
    int sub_nodes[MAX_M_SITES];
    int sub_nodes2[MAX_M_SITES];
    int aff_t[MAX_TERMS];
    uint32_t seen_stamp[MAX_TERMS];
    uint32_t cur_stamp;
} TTState;

static void build_grid(TTState *S, int lx, int ly, int target_mw, int mw_pen) {
    memset(S, 0, sizeof(TTState));
    S->lx = lx; S->ly = ly; S->M = lx * ly;
    S->cur_stamp = 1;
    S->target_mw = target_mw;
    S->mw_pen = mw_pen;
    int T = 0;
    for (int y = 0; y < ly; y++) {
        for (int x = 0; x < lx; x++) {
            int u = y * lx + x;
            if (x + 1 < lx) {
                int v = u + 1;
                S->grid_nbr[u][S->grid_deg[u]++] = v;
                S->grid_nbr[v][S->grid_deg[v]++] = u;
                S->term_a[T] = 2*u;   S->term_b[T] = 2*v+1; T++;
                S->term_a[T] = 2*u+1; S->term_b[T] = 2*v;   T++;
            }
            if (y + 1 < ly) {
                int v = u + lx;
                S->grid_nbr[u][S->grid_deg[u]++] = v;
                S->grid_nbr[v][S->grid_deg[v]++] = u;
                S->term_a[T] = 2*u;   S->term_b[T] = 2*v+1; T++;
                S->term_a[T] = 2*u+1; S->term_b[T] = 2*v;   T++;
            }
        }
    }
    S->hop_T = T;
    for (int u = 0; u < S->M; u++) {
        S->term_a[T] = 2*u; S->term_b[T] = 2*u+1; T++;
    }
    S->T = T;
    for (int t = 0; t < T; t++) {
        int a = S->term_a[t], b = S->term_b[t];
        S->maj_terms[a][S->maj_deg[a]++] = t;
        S->maj_terms[b][S->maj_deg[b]++] = t;
    }
}

static inline int tree_dist(const TTState *S, int u, int v) {
    int du = S->depth[u], dv = S->depth[v];
    int d = 0;
    while (du > dv) { u = S->parent[u]; du--; d++; }
    while (dv > du) { v = S->parent[v]; dv--; d++; }
    while (u != v) { u = S->parent[u]; v = S->parent[v]; d += 2; }
    return d;
}

static inline int term_energy(const TTState *S, int t, int u, int v) {
    int w = tree_dist(S, u, v) + 1;
    if (S->mw_pen <= 0) return w;
    int eff = (t >= S->hop_T) ? (2 * w) : w;
    if (eff > S->target_mw) return w + S->mw_pen * (eff - S->target_mw);
    return w;
}

static void recompute_depths(TTState *S) {
    int q[MAX_M_SITES], qh = 0, qt = 0;
    S->depth[S->root] = 0;
    q[qt++] = S->root;
    while (qh < qt) {
        int u = q[qh++];
        for (int i = 0; i < S->n_child[u]; i++) {
            int c = S->child[u][i];
            S->depth[c] = S->depth[u] + 1;
            q[qt++] = c;
        }
    }
}

static int recompute_total(TTState *S, int *out_mw) {
    int tot = 0, pen = 0, mw = 0;
    for (int t = 0; t < S->T; t++) {
        int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
        int w = tree_dist(S, ua, ub) + 1;
        tot += w;
        int eff = (t >= S->hop_T) ? (2 * w) : w;
        if (eff > mw) mw = eff;
        pen += w + ((S->mw_pen > 0 && eff > S->target_mw) ? S->mw_pen * (eff - S->target_mw) : 0);
    }
    S->raw_total = tot;
    S->pen_total = pen;
    S->max_w = mw;
    if (out_mw) *out_mw = mw;
    return tot;
}

static inline int is_in_subtree(const TTState *S, int cand, int x) {
    int dx = S->depth[x];
    while (S->depth[cand] > dx) cand = S->parent[cand];
    return (cand == x);
}

static void reroot_at_dummy(TTState *S) {
    int new_r = S->dummy_node;
    int old_r = S->root;
    if (new_r == old_r) return;
    int path[MAX_M_SITES], plen = 0;
    int cur = new_r;
    while (cur != -1) { path[plen++] = cur; cur = S->parent[cur]; }
    for (int i = 0; i < plen - 1; i++) {
        int u = path[i], p = path[i + 1];
        for (int j = 0; j < S->n_child[p]; j++) {
            if (S->child[p][j] == u) { S->child[p][j] = S->child[p][--S->n_child[p]]; break; }
        }
        S->child[u][S->n_child[u]++] = p;
        S->parent[p] = u;
    }
    S->parent[new_r] = -1;
    S->root = new_r;
    S->dummy_node = old_r;
    recompute_depths(S);
}

static void save_tt_file(const TTState *S, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%d %d %d %d\n", S->lx, S->ly, S->root, S->dummy_node);
    for (int u = 0; u < S->M; u++) fprintf(f, "%d%c", S->parent[u], (u + 1 == S->M) ? '\n' : ' ');
    for (int m = 0; m < 2 * S->M; m++) fprintf(f, "%d%c", S->maj_node[m], (m + 1 == 2 * S->M) ? '\n' : ' ');
    fclose(f);
}

static int load_tt_file(TTState *S, const char *path, int target_mw, int mw_pen) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int lx, ly, root, dummy;
    if (fscanf(f, "%d %d %d %d", &lx, &ly, &root, &dummy) != 4) { fclose(f); return 0; }
    build_grid(S, lx, ly, target_mw, mw_pen);
    S->root = root; S->dummy_node = dummy;
    for (int u = 0; u < S->M; u++) { S->n_child[u] = 0; S->node_nleaf[u] = 0; }
    for (int u = 0; u < S->M; u++) if (fscanf(f, "%d", &S->parent[u]) != 1) { fclose(f); return 0; }
    for (int u = 0; u < S->M; u++) if (S->parent[u] >= 0) S->child[S->parent[u]][S->n_child[S->parent[u]]++] = u;
    for (int m = 0; m < 2 * S->M; m++) {
        if (fscanf(f, "%d", &S->maj_node[m]) != 1) { fclose(f); return 0; }
        int u = S->maj_node[m];
        S->node_leaf[u][S->node_nleaf[u]++] = m;
    }
    fclose(f);
    recompute_depths(S);
    recompute_total(S, NULL);
    return 1;
}

/* Height-Balanced 2D Minimum-Perimeter 3-Way Spatial Recursive Partitioning!
   Partitions a 2D cloud of leaves (keeping pairs adjacent!) along the longest bounding-box axis
   into 3 nearly equal odd-sized branches -> guarantees depth = ceil(log_3(2M+1))!
   For 8x8 (129 leaves): depth = 4..5 (max hop weight <= 8, max ZZ <= 6)!
   For 16x16 (513 leaves): depth = 6 (max hop weight <= 12)! */
typedef struct { int m; double x, y; } LeafPt;

static void build_rect3_rec(TTState *S, LeafPt *arr, int n, int par, int *next_node, uint64_t *rng) {
    if (n == 1) {
        int m = arr[0].m;
        if (m >= 0) { S->maj_node[m] = par; S->node_leaf[par][S->node_nleaf[par]++] = m; }
        else S->dummy_node = par;
        return;
    }
    int u = (*next_node)++;
    S->parent[u] = par;
    if (par >= 0) S->child[par][S->n_child[par]++] = u;
    else S->root = u;

    if (n == 3) {
        for (int i = 0; i < 3; i++) build_rect3_rec(S, arr + i, 1, u, next_node, rng);
        return;
    }

    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    for (int i = 0; i < n; i++) {
        if (arr[i].m < 0) continue;
        if (arr[i].x < xmin) xmin = arr[i].x;
        if (arr[i].x > xmax) xmax = arr[i].x;
        if (arr[i].y < ymin) ymin = arr[i].y;
        if (arr[i].y > ymax) ymax = arr[i].y;
    }
    int by_x = (xmax - xmin > ymax - ymin) ? 1 : ((ymax - ymin > xmax - xmin) ? 0 : (int)(xr64(rng) & 1));
    double jx = (urand(rng) - 0.5) * 0.08, jy = (urand(rng) - 0.5) * 0.08;
    // Sort along primary axis (keeping dummy at center!)
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double ki = by_x ? (arr[i].x + jx * arr[i].y) : (arr[i].y + jy * arr[i].x);
            double kj = by_x ? (arr[j].x + jx * arr[j].y) : (arr[j].y + jy * arr[j].x);
            if (kj < ki || (kj == ki && arr[j].m < arr[i].m)) { LeafPt t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
        }
    }
    int k = (n - 3) / 2;
    int a = k / 3, r = k % 3;
    int s0 = 1 + 2 * (a + (r >= 1 ? 1 : 0));
    int s1 = 1 + 2 * (a + (r >= 2 ? 1 : 0));
    int s2 = n - s0 - s1;
    build_rect3_rec(S, arr, s0, u, next_node, rng);
    build_rect3_rec(S, arr + s0, s1, u, next_node, rng);
    build_rect3_rec(S, arr + s0 + s1, s2, u, next_node, rng);
}

static void init_rect3_tt(TTState *S, uint64_t *rng) {
    for (int i = 0; i < S->M; i++) { S->parent[i] = -1; S->n_child[i] = 0; S->node_nleaf[i] = 0; }
    LeafPt arr[MAX_MAJ + 1];
    int nl = 0;
    for (int y = 0; y < S->ly; y++) {
        for (int x = 0; x < S->lx; x++) {
            int u = y * S->lx + x;
            arr[nl++] = (LeafPt){2 * u,     (double)x, (double)y};
            arr[nl++] = (LeafPt){2 * u + 1, (double)x + 1e-4, (double)y + 1e-4};
        }
    }
    arr[nl++] = (LeafPt){-1, (S->lx - 1) * 0.5, (S->ly - 1) * 0.5};
    int next_node = 0;
    build_rect3_rec(S, arr, nl, -1, &next_node, rng);
    recompute_depths(S);
    recompute_total(S, NULL);
}

static int init_stitch_2x2(TTState *S, int lx, int ly, const char *sub_tt_path, int target_mw, int mw_pen) {
    TTState sub;
    if (!load_tt_file(&sub, sub_tt_path, target_mw, mw_pen)) return 0;
    if (sub.lx * 2 != lx || sub.ly * 2 != ly) return 0;
    int K = sub.M;
    TTState best_cand; int best_w = 1e9;
    int chain_orders[2][4] = { {0, 1, 3, 2}, {0, 2, 3, 1} };
    for (int flip_root = 0; flip_root < 2; flip_root++) {
        TTState cur_sub = sub;
        if (flip_root) reroot_at_dummy(&cur_sub);
        for (int fx_base = 0; fx_base < 2; fx_base++)
        for (int fy_base = 0; fy_base < 2; fy_base++)
        for (int co = 0; co < 2; co++) {
            TTState cand;
            build_grid(&cand, lx, ly, target_mw, mw_pen);
            for (int u = 0; u < cand.M; u++) { cand.parent[u] = -1; cand.n_child[u] = 0; cand.node_nleaf[u] = 0; }
            int qx[4] = {0, 1, 0, 1}, qy[4] = {0, 0, 1, 1};
            int q_root[4], q_dummy[4];
            for (int q = 0; q < 4; q++) {
                int off = q * K;
                int fx = fx_base ^ qx[q], fy = fy_base ^ qy[q];
                q_root[q] = off + cur_sub.root; q_dummy[q] = off + cur_sub.dummy_node;
                for (int u = 0; u < K; u++) {
                    int p = cur_sub.parent[u];
                    if (p >= 0) { cand.parent[off + u] = off + p; cand.child[off + p][cand.n_child[off + p]++] = off + u; }
                }
                for (int sy = 0; sy < sub.ly; sy++)
                for (int sx = 0; sx < sub.lx; sx++) {
                    int su = sy * sub.lx + sx;
                    int gx = qx[q] * sub.lx + (fx ? (sub.lx - 1 - sx) : sx);
                    int gy = qy[q] * sub.ly + (fy ? (sub.ly - 1 - sy) : sy);
                    int gu = gy * lx + gx;
                    for (int ab = 0; ab < 2; ab++) {
                        int node = off + cur_sub.maj_node[2 * su + ab];
                        int gm = 2 * gu + ab;
                        cand.maj_node[gm] = node;
                        cand.node_leaf[node][cand.node_nleaf[node]++] = gm;
                    }
                }
            }
            int *ord = chain_orders[co];
            cand.root = q_root[ord[0]]; cand.dummy_node = q_dummy[ord[3]];
            for (int k = 0; k < 3; k++) {
                int prev_d = q_dummy[ord[k]], next_r = q_root[ord[k + 1]];
                cand.parent[next_r] = prev_d; cand.child[prev_d][cand.n_child[prev_d]++] = next_r;
            }
            recompute_depths(&cand);
            recompute_total(&cand, NULL);
            if (cand.pen_total < best_w) { best_w = cand.pen_total; best_cand = cand; }
        }
    }
    *S = best_cand;
    return 1;
}

/* ================= Incremental SA Moves (Tracking BOTH raw_total AND pen_total!) ================= */
static inline void eval_move_maj(const TTState *S, int m, int new_node, int *dr, int *dp) {
    int old_node = S->maj_node[m];
    if (old_node == new_node) { *dr = 0; *dp = 0; return; }
    int d_raw = 0, d_pen = 0;
    for (int i = 0; i < S->maj_deg[m]; i++) {
        int t = S->maj_terms[m][i];
        int other = (S->term_a[t] == m) ? S->term_b[t] : S->term_a[t];
        int on = S->maj_node[other];
        int w0 = tree_dist(S, old_node, on) + 1;
        int w1 = tree_dist(S, new_node, on) + 1;
        d_raw += w1 - w0;
        d_pen += term_energy(S, t, new_node, on) - term_energy(S, t, old_node, on);
    }
    *dr = d_raw; *dp = d_pen;
}

static void apply_move_maj_to_dummy(TTState *S, int m, int dr, int dp) {
    int old_u = S->maj_node[m], new_u = S->dummy_node;
    if (old_u == new_u) return;
    for (int i = 0; i < S->node_nleaf[old_u]; i++)
        if (S->node_leaf[old_u][i] == m) { S->node_leaf[old_u][i] = S->node_leaf[old_u][--S->node_nleaf[old_u]]; break; }
    S->node_leaf[new_u][S->node_nleaf[new_u]++] = m;
    S->maj_node[m] = new_u;
    S->dummy_node = old_u;
    S->raw_total += dr; S->pen_total += dp;
}

static inline void eval_swap_maj(const TTState *S, int m1, int m2, int *dr, int *dp) {
    int u1 = S->maj_node[m1], u2 = S->maj_node[m2];
    if (u1 == u2) { *dr = 0; *dp = 0; return; }
    int d_raw = 0, d_pen = 0;
    for (int i = 0; i < S->maj_deg[m1]; i++) {
        int t = S->maj_terms[m1][i];
        int o = (S->term_a[t] == m1) ? S->term_b[t] : S->term_a[t];
        if (o == m2) continue;
        int on = S->maj_node[o];
        d_raw += tree_dist(S, u2, on) - tree_dist(S, u1, on);
        d_pen += term_energy(S, t, u2, on) - term_energy(S, t, u1, on);
    }
    for (int i = 0; i < S->maj_deg[m2]; i++) {
        int t = S->maj_terms[m2][i];
        int o = (S->term_a[t] == m2) ? S->term_b[t] : S->term_a[t];
        if (o == m1) continue;
        int on = S->maj_node[o];
        d_raw += tree_dist(S, u1, on) - tree_dist(S, u2, on);
        d_pen += term_energy(S, t, u1, on) - term_energy(S, t, u2, on);
    }
    *dr = d_raw; *dp = d_pen;
}

static void apply_swap_maj(TTState *S, int m1, int m2, int dr, int dp) {
    int u1 = S->maj_node[m1], u2 = S->maj_node[m2];
    if (u1 == u2) return;
    for (int i = 0; i < S->node_nleaf[u1]; i++) if (S->node_leaf[u1][i] == m1) { S->node_leaf[u1][i] = m2; break; }
    for (int i = 0; i < S->node_nleaf[u2]; i++) if (S->node_leaf[u2][i] == m2) { S->node_leaf[u2][i] = m1; break; }
    S->maj_node[m1] = u2; S->maj_node[m2] = u1;
    S->raw_total += dr; S->pen_total += dp;
}

static int pick_local_target(const TTState *S, int x, uint64_t *rng) {
    uint64_t r = xr64(rng);
    if ((r & 7) == 0) return S->dummy_node;
    if ((r & 7) == 1) return (int)(xr64(rng) % S->M);
    int cur = x, hops = 1 + (int)((r >> 3) & 3);
    for (int h = 0; h < hops; h++) {
        int deg = S->n_child[cur] + (S->parent[cur] >= 0 ? 1 : 0);
        if (deg == 0) break;
        int pick = (int)(xr64(rng) % deg);
        if (pick < S->n_child[cur]) cur = S->child[cur][pick];
        else cur = S->parent[cur];
    }
    return cur;
}

static int try_spr(TTState *S, int x, int target, uint32_t m_swap_idx, double temp, uint64_t *rng) {
    if (x == S->root) return 0;
    int old_p = S->parent[x];
    if (target == old_p || is_in_subtree(S, target, x)) return 0;
    int m_swap = -1;
    if (target != S->dummy_node) {
        if (S->node_nleaf[target] == 0) return 0;
        m_swap = S->node_leaf[target][m_swap_idx % S->node_nleaf[target]];
    }
    int ns = 0;
    S->sub_nodes[ns++] = x; S->in_sub[x] = 1;
    for (int i = 0; i < ns; i++) {
        int u = S->sub_nodes[i];
        for (int j = 0; j < S->n_child[u]; j++) { int c = S->child[u][j]; S->in_sub[c] = 1; S->sub_nodes[ns++] = c; }
    }
    S->cur_stamp++;
    if (S->cur_stamp == 0) { memset(S->seen_stamp, 0, sizeof(S->seen_stamp)); S->cur_stamp = 1; }
    int na = 0, old_r = 0, old_p_e = 0;
    for (int i = 0; i < ns; i++) {
        int u = S->sub_nodes[i];
        for (int l = 0; l < S->node_nleaf[u]; l++) {
            int m = S->node_leaf[u][l];
            for (int k = 0; k < S->maj_deg[m]; k++) {
                int t = S->maj_terms[m][k];
                if (S->seen_stamp[t] == S->cur_stamp) continue;
                int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
                if (S->in_sub[ua] && S->in_sub[ub]) continue;
                S->seen_stamp[t] = S->cur_stamp; S->aff_t[na++] = t;
                old_r += tree_dist(S, ua, ub) + 1;
                old_p_e += term_energy(S, t, ua, ub);
            }
        }
    }
    if (m_swap >= 0) {
        for (int k = 0; k < S->maj_deg[m_swap]; k++) {
            int t = S->maj_terms[m_swap][k];
            if (S->seen_stamp[t] == S->cur_stamp) continue;
            S->seen_stamp[t] = S->cur_stamp; S->aff_t[na++] = t;
            int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
            old_r += tree_dist(S, ua, ub) + 1;
            old_p_e += term_energy(S, t, ua, ub);
        }
    }
    int ddiff = (S->depth[target] + 1) - S->depth[x];
    S->parent[x] = target;
    for (int i = 0; i < ns; i++) S->depth[S->sub_nodes[i]] += ddiff;
    if (m_swap >= 0) S->maj_node[m_swap] = old_p;
    int new_r = 0, new_p_e = 0;
    for (int i = 0; i < na; i++) {
        int t = S->aff_t[i];
        int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
        new_r += tree_dist(S, ua, ub) + 1;
        new_p_e += term_energy(S, t, ua, ub);
    }
    int dp = new_p_e - old_p_e, dr = new_r - old_r;
    int accept = (dp <= 0 || (temp > 1e-9 && urand(rng) < exp(-(double)dp / temp)));
    if (accept) {
        for (int i = 0; i < S->n_child[old_p]; i++)
            if (S->child[old_p][i] == x) { S->child[old_p][i] = S->child[old_p][--S->n_child[old_p]]; break; }
        S->child[target][S->n_child[target]++] = x;
        if (m_swap >= 0) {
            for (int i = 0; i < S->node_nleaf[target]; i++)
                if (S->node_leaf[target][i] == m_swap) { S->node_leaf[target][i] = S->node_leaf[target][--S->node_nleaf[target]]; break; }
            S->node_leaf[old_p][S->node_nleaf[old_p]++] = m_swap;
        } else S->dummy_node = old_p;
        S->raw_total += dr; S->pen_total += dp;
    } else {
        S->parent[x] = old_p;
        for (int i = 0; i < ns; i++) S->depth[S->sub_nodes[i]] -= ddiff;
        if (m_swap >= 0) S->maj_node[m_swap] = target;
    }
    for (int i = 0; i < ns; i++) S->in_sub[S->sub_nodes[i]] = 0;
    return accept;
}

static int try_subtree_swap(TTState *S, int x, int y, double temp, uint64_t *rng) {
    if (x == S->root || y == S->root || x == y) return 0;
    int px = S->parent[x], py = S->parent[y];
    if (px == py || is_in_subtree(S, y, x) || is_in_subtree(S, x, y)) return 0;
    int nx = 0, ny = 0;
    S->sub_nodes[nx++] = x; S->in_sub[x] = 1;
    for (int i = 0; i < nx; i++) {
        int u = S->sub_nodes[i];
        for (int j = 0; j < S->n_child[u]; j++) { int c = S->child[u][j]; S->in_sub[c] = 1; S->sub_nodes[nx++] = c; }
    }
    S->sub_nodes2[ny++] = y; S->in_sub2[y] = 1;
    for (int i = 0; i < ny; i++) {
        int u = S->sub_nodes2[i];
        for (int j = 0; j < S->n_child[u]; j++) { int c = S->child[u][j]; S->in_sub2[c] = 1; S->sub_nodes2[ny++] = c; }
    }
    S->cur_stamp++;
    if (S->cur_stamp == 0) { memset(S->seen_stamp, 0, sizeof(S->seen_stamp)); S->cur_stamp = 1; }
    int na = 0, old_r = 0, old_p_e = 0;
    for (int i = 0; i < nx; i++) {
        int u = S->sub_nodes[i];
        for (int l = 0; l < S->node_nleaf[u]; l++) {
            int m = S->node_leaf[u][l];
            for (int k = 0; k < S->maj_deg[m]; k++) {
                int t = S->maj_terms[m][k];
                if (S->seen_stamp[t] == S->cur_stamp) continue;
                int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
                if (S->in_sub[ua] && S->in_sub[ub]) continue;
                S->seen_stamp[t] = S->cur_stamp; S->aff_t[na++] = t;
                old_r += tree_dist(S, ua, ub) + 1;
                old_p_e += term_energy(S, t, ua, ub);
            }
        }
    }
    for (int i = 0; i < ny; i++) {
        int u = S->sub_nodes2[i];
        for (int l = 0; l < S->node_nleaf[u]; l++) {
            int m = S->node_leaf[u][l];
            for (int k = 0; k < S->maj_deg[m]; k++) {
                int t = S->maj_terms[m][k];
                if (S->seen_stamp[t] == S->cur_stamp) continue;
                int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
                if (S->in_sub2[ua] && S->in_sub2[ub]) continue;
                S->seen_stamp[t] = S->cur_stamp; S->aff_t[na++] = t;
                old_r += tree_dist(S, ua, ub) + 1;
                old_p_e += term_energy(S, t, ua, ub);
            }
        }
    }
    int dx = (S->depth[py] + 1) - S->depth[x], dy = (S->depth[px] + 1) - S->depth[y];
    S->parent[x] = py; S->parent[y] = px;
    for (int i = 0; i < nx; i++) S->depth[S->sub_nodes[i]] += dx;
    for (int i = 0; i < ny; i++) S->depth[S->sub_nodes2[i]] += dy;
    int new_r = 0, new_p_e = 0;
    for (int i = 0; i < na; i++) {
        int t = S->aff_t[i];
        int ua = S->maj_node[S->term_a[t]], ub = S->maj_node[S->term_b[t]];
        new_r += tree_dist(S, ua, ub) + 1;
        new_p_e += term_energy(S, t, ua, ub);
    }
    int dp = new_p_e - old_p_e, dr = new_r - old_r;
    int accept = (dp <= 0 || (temp > 1e-9 && urand(rng) < exp(-(double)dp / temp)));
    if (accept) {
        for (int i = 0; i < S->n_child[px]; i++) if (S->child[px][i] == x) { S->child[px][i] = y; break; }
        for (int i = 0; i < S->n_child[py]; i++) if (S->child[py][i] == y) { S->child[py][i] = x; break; }
        S->raw_total += dr; S->pen_total += dp;
    } else {
        S->parent[x] = px; S->parent[y] = py;
        for (int i = 0; i < nx; i++) S->depth[S->sub_nodes[i]] -= dx;
        for (int i = 0; i < ny; i++) S->depth[S->sub_nodes2[i]] -= dy;
    }
    for (int i = 0; i < nx; i++) S->in_sub[S->sub_nodes[i]] = 0;
    for (int i = 0; i < ny; i++) S->in_sub2[S->sub_nodes2[i]] = 0;
    return accept;
}

/* EXACT 2-SPIN CAR-VALID EXPORTER!
   Tensors spin-0's 2M+1-th unpaired leaf (`dummy_pauli`, which anticommutes with ALL 2M spin-0 Majoranas)
   onto qubits 0..M-1 of EVERY spin-1 Majorana -> 100% CAR-valid, ZERO weight overhead! */
static void export_tt_json(const TTState *S, const char *path) {
    int M = S->M, N = 2 * M;
    uint8_t *px = (uint8_t *)calloc((size_t)(2 * M) * M, 1);
    uint8_t *pz = (uint8_t *)calloc((size_t)(2 * M) * M, 1);
    uint8_t *dum_x = (uint8_t *)calloc(M, 1);
    uint8_t *dum_z = (uint8_t *)calloc(M, 1);

    int slot_type[MAX_M_SITES][3], slot_id[MAX_M_SITES][3];
    for (int u = 0; u < M; u++) {
        int s = 0;
        for (int i = 0; i < S->n_child[u]; i++) { slot_type[u][s] = 0; slot_id[u][s] = S->child[u][i]; s++; }
        for (int i = 0; i < S->node_nleaf[u]; i++) { slot_type[u][s] = 1; slot_id[u][s] = S->node_leaf[u][i]; s++; }
        while (s < 3) { slot_type[u][s] = 2; slot_id[u][s] = -1; s++; }
    }
    uint8_t *nx = (uint8_t *)calloc((size_t)M * M, 1);
    uint8_t *nz = (uint8_t *)calloc((size_t)M * M, 1);
    int q[MAX_M_SITES], qh = 0, qt = 0;
    q[qt++] = S->root;
    while (qh < qt) {
        int u = q[qh++];
        for (int b = 0; b < 3; b++) {
            uint8_t bx = (b == 0 || b == 1) ? 1 : 0;
            uint8_t bz = (b == 1 || b == 2) ? 1 : 0;
            if (slot_type[u][b] == 0) {
                int c = slot_id[u][b];
                memcpy(nx + (size_t)c * M, nx + (size_t)u * M, M);
                memcpy(nz + (size_t)c * M, nz + (size_t)u * M, M);
                nx[(size_t)c * M + u] = bx; nz[(size_t)c * M + u] = bz;
                q[qt++] = c;
            } else if (slot_type[u][b] == 1) {
                int m = slot_id[u][b];
                memcpy(px + (size_t)m * M, nx + (size_t)u * M, M);
                memcpy(pz + (size_t)m * M, nz + (size_t)u * M, M);
                px[(size_t)m * M + u] = bx; pz[(size_t)m * M + u] = bz;
            } else if (slot_type[u][b] == 2) {
                /* Unpaired 2M+1-th leaf = dummy_pauli! */
                memcpy(dum_x, nx + (size_t)u * M, M);
                memcpy(dum_z, nz + (size_t)u * M, M);
                dum_x[u] = bx; dum_z[u] = bz;
            }
        }
    }
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"majoranas\":[");
    char *sx = (char *)malloc(N + 1), *sz = (char *)malloc(N + 1);
    sx[N] = 0; sz[N] = 0;
    for (int u = 0; u < M; u++) {
        for (int sp = 0; sp < 2; sp++) {
            for (int ab = 0; ab < 2; ab++) {
                int j = 4 * u + 2 * sp + ab;
                int sm = 2 * u + ab;
                memset(sx, '0', N); memset(sz, '0', N);
                if (sp == 0) {
                    for (int k = 0; k < M; k++) {
                        if (px[(size_t)sm * M + k]) sx[k] = '1';
                        if (pz[(size_t)sm * M + k]) sz[k] = '1';
                    }
                } else {
                    /* Tensor spin-0 dummy_pauli on qubits 0..M-1 + spin-1 tree on qubits M..2M-1! */
                    for (int k = 0; k < M; k++) {
                        if (dum_x[k]) sx[k] = '1';
                        if (dum_z[k]) sz[k] = '1';
                        if (px[(size_t)sm * M + k]) sx[M + k] = '1';
                        if (pz[(size_t)sm * M + k]) sz[M + k] = '1';
                    }
                }
                if (j > 0) fputc(',', f);
                fprintf(f, "{\"x\":\"%s\",\"z\":\"%s\",\"sign\":0}", sx, sz);
            }
        }
    }
    fprintf(f, "]}\n");
    fclose(f);
    free(px); free(pz); free(dum_x); free(dum_z); free(nx); free(nz); free(sx); free(sz);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <lx> <ly> <seconds> <out_prefix> [threads=2] [target_mw=7] [init:rect|<sub.tt>]\n", argv[0]);
        return 1;
    }
    int lx = atoi(argv[1]), ly = atoi(argv[2]);
    double max_sec = atof(argv[3]);
    const char *out_pref = argv[4];
    int n_thr = (argc >= 6) ? atoi(argv[5]) : 2;
    int target_mw = (argc >= 7) ? atoi(argv[6]) : (lx == 8 ? 7 : (lx == 16 ? 12 : 17));
    const char *init_arg = (argc >= 8) ? argv[7] : "rect";

    char json_path[512], tt_path[512];
    snprintf(json_path, sizeof(json_path), "%s.json", out_pref);
    snprintf(tt_path, sizeof(tt_path), "%s.tt", out_pref);

    TTState *states = (TTState *)malloc(sizeof(TTState) * n_thr);
    TTState global_best;
    int global_best_raw = 1e9, global_best_mw = 1e9;

    for (int t = 0; t < n_thr; t++) {
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(t + 1) ^ 0x123456789abcdefULL;
        int pen = (t % 2 == 0) ? 2 : 1;
        build_grid(&states[t], lx, ly, target_mw, pen);
        if (strcmp(init_arg, "rect") == 0) {
            init_rect3_tt(&states[t], &rng);
        } else {
            if (!init_stitch_2x2(&states[t], lx, ly, init_arg, target_mw, pen)) {
                if (!load_tt_file(&states[t], init_arg, target_mw, pen)) {
                    fprintf(stderr, "Failed to load/stitch %s!\n", init_arg); return 1;
                }
            }
            if (t % 2 == 1) reroot_at_dummy(&states[t]);
        }
        if (states[t].raw_total < global_best_raw ||
            (states[t].raw_total == global_best_raw && states[t].max_w < global_best_mw)) {
            global_best_raw = states[t].raw_total; global_best_mw = states[t].max_w; global_best = states[t];
        }
    }
    printf("Init TT_v3 hub%dx%d (target_mw=%d, %s, %d thr): best=%d (mw=%d)\n",
           lx, ly, target_mw, init_arg, n_thr, 2 * global_best_raw, global_best_mw);
    fflush(stdout);
    export_tt_json(&global_best, json_path);
    save_tt_file(&global_best, tt_path);

    int total_rounds = 10;
    double round_sec = max_sec / total_rounds;
    double t0 = wall_time();

    omp_set_num_threads(n_thr);
    for (int rnd = 0; rnd < total_rounds; rnd++) {
        if (rnd > 0 && rnd % 2 == 0) {
            for (int t = 0; t < n_thr; t++) {
                if (t % 2 == 0) states[t] = global_best;
                /* Relax penalty slightly in final rounds to polish exact raw weight! */
                states[t].mw_pen = (rnd >= total_rounds - 2) ? (t % 2) : ((t % 2 == 0) ? 2 : 1);
                recompute_total(&states[t], NULL);
                if (t % 4 == 2) reroot_at_dummy(&states[t]);
            }
        }
        double rt0 = wall_time();
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_thr; t++) {
            TTState *S = &states[t];
            uint64_t rng = 0x517cc1b727220a95ULL * (uint64_t)(rnd * 37 + t + 1) ^ (uint64_t)time(NULL);
            double T_start = (rnd == 0) ? (3.5 + 1.5 * (t % 3)) : (1.5 + 1.0 * (t % 3));
            double T_end = 0.02;
            TTState loc_best = *S;
            int loc_raw = S->raw_total, loc_mw = S->max_w;

            while (1) {
                double el = wall_time() - rt0;
                if (el >= round_sec) break;
                double temp = T_start * pow(T_end / T_start, el / round_sec);

                for (int b = 0; b < 4096; b++) {
                    uint64_t r = xr64(&rng);
                    int mv = r & 31;
                    if (mv == 0) {
                        reroot_at_dummy(S);
                    } else if (mv < 12) {
                        int x = (int)(xr64(&rng) % S->M);
                        int target = pick_local_target(S, x, &rng);
                        try_spr(S, x, target, (uint32_t)(r >> 8), temp, &rng);
                    } else if (mv < 16) {
                        int x = (int)(xr64(&rng) % S->M);
                        int y = pick_local_target(S, x, &rng);
                        try_subtree_swap(S, x, y, temp, &rng);
                    } else if (mv < 24) {
                        int m1 = (int)(xr64(&rng) % (2 * S->M));
                        int m2;
                        int sub = (r >> 5) & 3;
                        if (sub == 0) m2 = m1 ^ 1;
                        else if (sub <= 2) {
                            int u = m1 >> 1;
                            int v = S->grid_nbr[u][xr64(&rng) % S->grid_deg[u]];
                            m2 = 2 * v + ((r >> 7) & 1);
                        } else {
                            int u = m1 >> 1;
                            int v = S->grid_nbr[u][xr64(&rng) % S->grid_deg[u]];
                            int v2 = S->grid_nbr[v][xr64(&rng) % S->grid_deg[v]];
                            m2 = 2 * v2 + ((r >> 7) & 1);
                        }
                        if (m1 != m2) {
                            int dr, dp; eval_swap_maj(S, m1, m2, &dr, &dp);
                            if (dp <= 0 || urand(&rng) < exp(-(double)dp / temp)) apply_swap_maj(S, m1, m2, dr, dp);
                        }
                    } else if (mv < 30) {
                        int u = (int)(xr64(&rng) % S->M);
                        int v = S->grid_nbr[u][xr64(&rng) % S->grid_deg[u]];
                        if ((r >> 5) & 1) v = S->grid_nbr[v][xr64(&rng) % S->grid_deg[v]];
                        if (u != v) {
                            int flip = (r >> 6) & 1;
                            int m1a = 2*u, m1b = 2*u+1;
                            int m2a = flip ? (2*v+1) : (2*v), m2b = flip ? (2*v) : (2*v+1);
                            int dr1, dp1; eval_swap_maj(S, m1a, m2a, &dr1, &dp1);
                            apply_swap_maj(S, m1a, m2a, dr1, dp1);
                            int dr2, dp2; eval_swap_maj(S, m1b, m2b, &dr2, &dp2);
                            int dp = dp1 + dp2;
                            if (dp <= 0 || urand(&rng) < exp(-(double)dp / temp)) apply_swap_maj(S, m1b, m2b, dr2, dp2);
                            else apply_swap_maj(S, m1a, m2a, -dr1, -dp1);
                        }
                    } else {
                        int m = (int)(xr64(&rng) % (2 * S->M));
                        int dr, dp; eval_move_maj(S, m, S->dummy_node, &dr, &dp);
                        if (dp <= 0 || urand(&rng) < exp(-(double)dp / temp)) apply_move_maj_to_dummy(S, m, dr, dp);
                    }
                    if (S->raw_total < loc_raw) { loc_raw = S->raw_total; loc_best = *S; }
                }
            }
            (void)loc_mw;
            *S = loc_best;
        }
        int improved = 0;
        for (int t = 0; t < n_thr; t++) {
            int mw = 0;
            recompute_total(&states[t], &mw);
            if (states[t].raw_total < global_best_raw ||
                (states[t].raw_total == global_best_raw && mw < global_best_mw)) {
                global_best_raw = states[t].raw_total; global_best_mw = mw;
                global_best = states[t]; improved = 1;
            }
        }
        if (improved) {
            export_tt_json(&global_best, json_path);
            save_tt_file(&global_best, tt_path);
        }
        printf("  [Rnd %2d/%d t=%.1fs] best=%d (mw=%d) %s\n",
               rnd + 1, total_rounds, wall_time() - t0, 2 * global_best_raw, global_best_mw,
               improved ? "*** NEW BEST ***" : "");
        fflush(stdout);
    }
    printf("DONE TT_v3 hub%dx%d: weight=%d (mw=%d) -> %s\n",
           lx, ly, 2 * global_best_raw, global_best_mw, json_path);
    free(states);
    return 0;
}
