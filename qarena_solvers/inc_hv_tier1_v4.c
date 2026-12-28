#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/*
 * Incremental Exact-Bump HV + Parity-Snap 2-Layer Tier-1 Router (inc_hv_tier1.c)
 * Combines EVERY winning insight we proved:
 *   1. Exact (b, z, y, x) bump-budget A* (NEVER drops clean <=10-bump detours!)
 *   2. HV preferred-direction (z=0 Horizontal, z=1 Vertical) + exact VLSI parity snap
 *      (z=0 snaps to EVEN y -> 250 full tracks! z=1 snaps to ODD x -> 250 full tracks!)
 *   3. 1-by-1 incremental insertion (shortest-first so short/medium nets pack tightly in
 *      the center at 100% parity efficiency, and long nets naturally glide cleanly around
 *      the spacious outer margins!) maintaining 0 conflicts after EVERY net!
 */

static int W, H, PITCH, PAD, MAX_LEN, MAX_BUMPS, NQ, N_NETS;
static int *QX, *QY, *TMAX;
static int *CU, *CV;
static int16_t *PADMAP;

static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};
static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
static const char DCH[8] = {'6', '4', '8', '2', '9', '7', '3', '1'};
static const float DIR_COST[2][8] = {
    {1.0f, 1.0f, 2.4f, 2.4f, 1.45f, 1.45f, 1.45f, 1.45f}, // z=0: H preferred
    {2.4f, 2.4f, 1.0f, 1.0f, 1.45f, 1.45f, 1.45f, 1.45f}  // z=1: V preferred
};

typedef struct {
    int len, cap;
    int32_t *cells;
    uint8_t *is_free;
    int bumps;
    int placed;
} Route;

static Route *ROUTES;
static uint16_t *BLK_ANY, *BLK_FREE;
static float *HIST;

static int N_BSTATES;
static float *GSCORE;
static int32_t *PARENT;
static uint32_t *SEEN_STAMP, *CLOSED_STAMP;
static uint32_t CUR_STAMP = 1;

typedef struct { float f; int32_t st; } HeapItem;
static HeapItem *HEAP;
static int HEAP_LEN, HEAP_CAP;

static inline void heap_push(float f, int32_t st) {
    if (HEAP_LEN >= HEAP_CAP) {
        HEAP_CAP *= 2;
        HEAP = (HeapItem*)realloc(HEAP, HEAP_CAP * sizeof(HeapItem));
    }
    int i = HEAP_LEN++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (HEAP[p].f <= f) break;
        HEAP[i] = HEAP[p]; i = p;
    }
    HEAP[i].f = f; HEAP[i].st = st;
}

static inline HeapItem heap_pop(void) {
    HeapItem top = HEAP[0], last = HEAP[--HEAP_LEN];
    int i = 0;
    while (1) {
        int l = (i << 1) + 1; if (l >= HEAP_LEN) break;
        int r = l + 1;
        int c = (r < HEAP_LEN && HEAP[r].f < HEAP[l].f) ? r : l;
        if (last.f <= HEAP[c].f) break;
        HEAP[i] = HEAP[c]; i = c;
    }
    HEAP[i] = last;
    return top;
}

static inline int is_zone(int x, int y, int u, int v) {
    int zr = PAD + 1;
    int du = abs(x - QX[u]); int duy = abs(y - QY[u]); if (duy > du) du = duy;
    if (du <= zr) return 1;
    int dv = abs(x - QX[v]); int dvy = abs(y - QY[v]); if (dvy > dv) dv = dvy;
    return dv <= zr;
}

static inline int is_in_pad(int x, int y, int q) {
    return (abs(x - QX[q]) <= PAD && abs(y - QY[q]) <= PAD);
}

static inline int is_foreign_pad_t1(int z, int x, int y, int u, int v) {
    if (z == 1) return 0;
    int16_t ow = PADMAP[y * W + x];
    if (ow < 0 || ow == u || ow == v) return 0;
    return (TMAX[ow] >= 1);
}

static inline float heur_hv(int x, int y, int vx, int vy) {
    int hx = abs(x - vx) - PAD; if (hx < 0) hx = 0;
    int hy = abs(y - vy) - PAD; if (hy < 0) hy = 0;
    int mn = hx < hy ? hx : hy;
    int mx = hx > hy ? hx : hy;
    return (float)mx + 0.45f * (float)mn;
}

static void route_add_remove(int k, int delta) {
    Route *rt = &ROUTES[k];
    int WH = W * H;
    for (int i = 0; i < rt->len; i++) {
        int32_t id = rt->cells[i];
        int z = id / WH, rem = id - z * WH, y = rem / W, x = rem - y * W;
        int base = z * WH;
        int x0 = x > 0 ? x - 1 : 0, x1 = x + 1 < W ? x + 1 : W - 1;
        int y0 = y > 0 ? y - 1 : 0, y1 = y + 1 < H ? y + 1 : H - 1;
        for (int ny = y0; ny <= y1; ny++) {
            int row = base + ny * W;
            for (int nx = x0; nx <= x1; nx++) BLK_ANY[row + nx] += delta;
        }
        if (rt->is_free[i]) {
            for (int ny = y0; ny <= y1; ny++) {
                int row = base + ny * W;
                for (int nx = x0; nx <= x1; nx++) BLK_FREE[row + nx] += delta;
            }
        }
    }
    rt->placed = (delta > 0) ? 1 : 0;
}

static int route_conflicts(int k, float h_inc) {
    Route *rt = &ROUTES[k];
    if (!rt->placed || rt->len == 0) return 0;
    route_add_remove(k, -1);
    int conf = 0;
    for (int i = 0; i < rt->len; i++) {
        int32_t id = rt->cells[i];
        int c = rt->is_free[i] ? BLK_ANY[id] : BLK_FREE[id];
        if (c > 0) { conf += c; if (h_inc > 0.0f) HIST[id] += h_inc; }
    }
    route_add_remove(k, +1);
    return conf;
}

static int route_exact(int k, float pres, float bump_cost, int strict_clean, int margin, float h_mult) {
    int u = CU[k], v = CV[k];
    int WH = W * H;
    int ux = QX[u], uy = QY[u], vx = QX[v], vy = QY[v];
    int bx0 = 0, bx1 = W - 1, by0 = 0, by1 = H - 1;
    if (margin > 0) {
        bx0 = (ux < vx ? ux : vx) - margin; if (bx0 < 0) bx0 = 0;
        bx1 = (ux > vx ? ux : vx) + margin; if (bx1 >= W) bx1 = W - 1;
        by0 = (uy < vy ? uy : vy) - margin; if (by0 < 0) by0 = 0;
        by1 = (uy > vy ? uy : vy) + margin; if (by1 >= H) by1 = H - 1;
    }

    CUR_STAMP++;
    if (CUR_STAMP == 0) {
        size_t tot = (size_t)N_BSTATES * WH;
        memset(SEEN_STAMP, 0, tot * sizeof(uint32_t));
        memset(CLOSED_STAMP, 0, tot * sizeof(uint32_t));
        CUR_STAMP = 1;
    }
    HEAP_LEN = 0;

    for (int z = 0; z < 2; z++) {
        for (int dy = -PAD; dy <= PAD; dy++) {
            int y = uy + dy; if (y < 0 || y >= H) continue;
            for (int dx = -PAD; dx <= PAD; dx++) {
                int x = ux + dx; if (x < 0 || x >= W) continue;
                int32_t id = z * WH + y * W + x;
                int c = BLK_FREE[id];
                if (strict_clean && c > 0) continue;
                float g0 = (c > 0) ? (pres * (float)c * HIST[id]) : 0.0f;
                GSCORE[id] = g0; PARENT[id] = -1; SEEN_STAMP[id] = CUR_STAMP;
                heap_push(g0 + heur_hv(x, y, vx, vy) * h_mult, id);
            }
        }
    }

    int32_t goal = -1;
    while (HEAP_LEN > 0) {
        HeapItem it = heap_pop();
        int32_t cur = it.st;
        if (CLOSED_STAMP[cur] == CUR_STAMP) continue;
        CLOSED_STAMP[cur] = CUR_STAMP;
        float gcur = GSCORE[cur];

        int bz = cur / WH, rem = cur - bz * WH, y = rem / W, x = rem - y * W;
        int b = bz >> 1, z = bz & 1;
        if (is_in_pad(x, y, v)) { goal = cur; break; }

        int bz_base = bz * WH, z_base = z * WH;
        for (int d = 0; d < 8; d++) {
            int nx = x + DX[d], ny = y + DY[d];
            if (nx < bx0 || nx > bx1 || ny < by0 || ny > by1) continue;
            if (is_foreign_pad_t1(z, nx, ny, u, v)) continue;
            int32_t nst = bz_base + ny * W + nx;
            if (CLOSED_STAMP[nst] == CUR_STAMP) continue;
            int32_t nid = z_base + ny * W + nx;
            int zc = is_zone(nx, ny, u, v);
            int c = zc ? BLK_FREE[nid] : BLK_ANY[nid];
            if (strict_clean && c > 0) continue;
            float parity_pen = (z == 0) ? ((ny & 1) ? 0.60f : 0.0f) : ((nx & 1) ? 0.0f : 0.60f);
            float base = DIR_COST[z][d] + parity_pen;
            float ng = gcur + (strict_clean ? base : (base * HIST[nid] * (1.0f + pres * (float)c)));
            if (SEEN_STAMP[nst] != CUR_STAMP || ng < GSCORE[nst] - 1e-4f) {
                SEEN_STAMP[nst] = CUR_STAMP; GSCORE[nst] = ng; PARENT[nst] = cur;
                heap_push(ng + heur_hv(nx, ny, vx, vy) * h_mult, nst);
            }
        }
        if (b < MAX_BUMPS) {
            int nz = 1 - z;
            if (!is_foreign_pad_t1(nz, x, y, u, v)) {
                int32_t nst = (((b + 1) << 1) | nz) * WH + rem;
                if (CLOSED_STAMP[nst] != CUR_STAMP) {
                    int32_t nid = nz * WH + rem;
                    int zc = is_zone(x, y, u, v);
                    int c = zc ? BLK_FREE[nid] : BLK_ANY[nid];
                    if (!(strict_clean && c > 0)) {
                        float ng = gcur + (strict_clean ? bump_cost : (bump_cost * HIST[nid] * (1.0f + pres * (float)c)));
                        if (SEEN_STAMP[nst] != CUR_STAMP || ng < GSCORE[nst] - 1e-4f) {
                            SEEN_STAMP[nst] = CUR_STAMP; GSCORE[nst] = ng; PARENT[nst] = cur;
                            heap_push(ng + heur_hv(x, y, vx, vy) * h_mult, nst);
                        }
                    }
                }
            }
        }
    }
    if (goal < 0) return 0;

    int plen = 0;
    for (int32_t p = goal; p >= 0; p = PARENT[p]) plen++;
    Route *rt = &ROUTES[k];
    if (plen > rt->cap) {
        rt->cap = plen + 64;
        rt->cells = (int32_t*)realloc(rt->cells, rt->cap * sizeof(int32_t));
        rt->is_free = (uint8_t*)realloc(rt->is_free, rt->cap * sizeof(uint8_t));
    }
    rt->len = plen;
    int32_t p = goal;
    for (int i = plen - 1; i >= 0; i--) {
        int bz = p / WH, rem = p - bz * WH, z = bz & 1, y = rem / W, x = rem - y * W;
        rt->cells[i] = z * WH + rem;
        rt->is_free[i] = is_zone(x, y, u, v) ? 0 : 1;
        p = PARENT[p];
    }
    int nb = 0;
    for (int i = 1; i < plen; i++) if (rt->cells[i] / WH != rt->cells[i-1] / WH) nb++;
    rt->bumps = nb;
    return 1;
}

static uint32_t RNG_ST = 0x12345678u;
static inline uint32_t xrand(void) {
    uint32_t x = RNG_ST; x ^= x << 13; x ^= x >> 17; x ^= x << 5; RNG_ST = x; return x;
}

static int resolve_conflicts(int max_iters) {
    float pres = 25.0f, h_inc = 0.8f;
    int WH = W * H;
    int *todo = (int*)malloc(N_NETS * sizeof(int));
    uint8_t *in_todo = (uint8_t*)calloc(N_NETS, 1);

    int min_tc = 1000000000, stale = 0, since_cluster = 0;
    for (int it = 0; it < max_iters; it++) {
        int cn = 0, tc = 0, st = 0;
        int n_todo = 0;
        memset(in_todo, 0, N_NETS);
        for (int k = 0; k < N_NETS; k++) {
            if (!ROUTES[k].placed) continue;
            int c = route_conflicts(k, h_inc);
            if (c > 0) {
                cn++; tc += c;
                todo[n_todo++] = k;
                in_todo[k] = 1;
            }
            st += ROUTES[k].len - 1 - ROUTES[k].bumps;
        }
        if (cn == 0) { free(todo); free(in_todo); return 1; }
        if (tc < min_tc) { min_tc = tc; stale = 0; } else { stale++; }
        since_cluster++;
        if (it % 2 == 0 || cn <= 6) {
            printf("    pf iter %3d: conf_nets=%3d tot_conf=%5d steps=%d pres=%.1f\n", it, cn, tc, st, pres);
            fflush(stdout);
        }

        // Smart Local Neighborhood Rip-Up Escape: ONLY fire when truly stalled (stale >= 5) and cn <= 6!
        int do_cluster = (it >= 10 && stale >= 5 && since_cluster >= 6 && cn <= 6);
        if (do_cluster) { min_tc = 1000000000; stale = 0; since_cluster = 0; }
        if (do_cluster) {
            int cx0 = W, cx1 = 0, cy0 = H, cy1 = 0;
            int n_cc = 0;
            int ccx[256], ccy[256];
            for (int t = 0; t < n_todo; t++) {
                Route *rt = &ROUTES[todo[t]];
                for (int i = 0; i < rt->len; i++) {
                    int32_t nid = rt->cells[i];
                    int c = rt->is_free[i] ? (int)BLK_ANY[nid] - 1 : (int)BLK_FREE[nid];
                    if (c > 0) {
                        int rem = nid % WH, y = rem / W, x = rem - y * W;
                        if (x < cx0) cx0 = x; if (x > cx1) cx1 = x;
                        if (y < cy0) cy0 = y; if (y > cy1) cy1 = y;
                        if (n_cc < 256) { ccx[n_cc] = x; ccy[n_cc] = y; n_cc++; }
                    }
                }
            }
            int rad = 5 + ((it / 4) % 4) * 3; // 5, 8, 11, 14
            int added = 0, max_add = 10 + ((it / 4) % 3) * 6;
            int start_k = (int)(xrand() % (uint32_t)N_NETS);
            for (int off = 0; off < N_NETS && added < max_add; off++) {
                int k = (start_k + off) % N_NETS;
                if (!ROUTES[k].placed || in_todo[k]) continue;
                Route *rt = &ROUTES[k];
                int hit = 0;
                for (int i = 0; i < rt->len && !hit; i += 2) {
                    int rem = rt->cells[i] % WH, y = rem / W, x = rem - y * W;
                    if (x < cx0 - rad || x > cx1 + rad || y < cy0 - rad || y > cy1 + rad) continue;
                    for (int j = 0; j < n_cc; j++) {
                        if (abs(x - ccx[j]) <= rad && abs(y - ccy[j]) <= rad) { hit = 1; break; }
                    }
                }
                if (hit) { todo[n_todo++] = k; in_todo[k] = 1; added++; }
            }
            // Shuffle conflicted nets among themselves, and wall nets among themselves (conflicted FIRST!)
            for (int i = cn - 1; i > 0; i--) {
                int j = (int)(xrand() % (uint32_t)(i + 1));
                int tmp = todo[i]; todo[i] = todo[j]; todo[j] = tmp;
            }
            for (int i = n_todo - 1; i > cn; i--) {
                int j = cn + (int)(xrand() % (uint32_t)(i - cn + 1));
                int tmp = todo[i]; todo[i] = todo[j]; todo[j] = tmp;
            }
            // Rip up ALL cluster nets simultaneously so the channel completely opens up!
            for (int t = 0; t < n_todo; t++) route_add_remove(todo[t], -1);
            for (int t = 0; t < n_todo; t++) {
                int k = todo[t];
                if (!route_exact(k, pres, 3.5f, 0, 0, 1.12f)) {
                    route_exact(k, pres, 3.5f, 0, 0, 1.05f);
                }
                route_add_remove(k, +1);
            }
        } else {
            // Shuffle conflicted nets before individual rip-up & reroute
            for (int i = n_todo - 1; i > 0; i--) {
                int j = (int)(xrand() % (uint32_t)(i + 1));
                int tmp = todo[i]; todo[i] = todo[j]; todo[j] = tmp;
            }
            int margin = (it < 6) ? 60 : 0;
            for (int t = 0; t < n_todo; t++) {
                int k = todo[t];
                if (route_conflicts(k, 0.0f) == 0) continue;
                route_add_remove(k, -1);
                if (!route_exact(k, pres, 3.5f, 0, margin, 1.15f)) {
                    route_exact(k, pres, 3.5f, 0, 0, 1.15f);
                }
                route_add_remove(k, +1);
            }
        }
        pres *= 1.25f;
        if (pres > 1500.0f) pres = 1500.0f;
        if (it >= 10 && h_inc < 3.5f) h_inc *= 1.12f;
    }
    free(todo); free(in_todo);
    return 0;
}

typedef struct { int k; int dist; } NetOrd;
static int cmp_asc(const void *a, const void *b) {
    return ((const NetOrd*)a)->dist - ((const NetOrd*)b)->dist;
}
static int cmp_desc(const void *a, const void *b) {
    return ((const NetOrd*)b)->dist - ((const NetOrd*)a)->dist;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    int max_iters = (argc >= 4) ? atoi(argv[3]) : 80;
    FILE *fi = fopen(argv[1], "r");
    if (!fi) { perror("open"); return 1; }
    if (fscanf(fi, "%d %d %d %d %d %d %d %d", &W, &H, &PITCH, &PAD, &MAX_LEN, &MAX_BUMPS, &NQ, &N_NETS) != 8) return 1;
    QX = (int*)malloc(NQ * sizeof(int)); QY = (int*)malloc(NQ * sizeof(int));
    TMAX = (int*)calloc(NQ, sizeof(int));
    for (int i = 0; i < NQ; i++) if (fscanf(fi, "%d %d", &QX[i], &QY[i]) != 2) return 1;

    CU = (int*)malloc(N_NETS * sizeof(int));
    CV = (int*)malloc(N_NETS * sizeof(int));
    ROUTES = (Route*)calloc(N_NETS, sizeof(Route));

    int WH = W * H;
    size_t sz2 = (size_t)2 * WH;
    N_BSTATES = (MAX_BUMPS + 1) * 2;
    size_t szB = (size_t)N_BSTATES * WH;

    PADMAP = (int16_t*)malloc((size_t)WH * sizeof(int16_t));
    for (int i = 0; i < WH; i++) PADMAP[i] = -1;
    for (int q = 0; q < NQ; q++)
        for (int dy = -PAD; dy <= PAD; dy++)
            for (int dx = -PAD; dx <= PAD; dx++)
                PADMAP[(QY[q] + dy) * W + (QX[q] + dx)] = (int16_t)q;

    BLK_ANY = (uint16_t*)calloc(sz2, sizeof(uint16_t));
    BLK_FREE = (uint16_t*)calloc(sz2, sizeof(uint16_t));
    HIST = (float*)malloc(sz2 * sizeof(float));
    for (size_t i = 0; i < sz2; i++) HIST[i] = 1.0f;

    int use_warm = (argc >= 5 && strcmp(argv[4], "warm") == 0);
    NetOrd *ord = (NetOrd*)malloc(N_NETS * sizeof(NetOrd));
    int n_warm = 0;
    for (int k = 0; k < N_NETS; k++) {
        int u, v, len;
        if (fscanf(fi, "%d %d %d", &u, &v, &len) != 3) return 1;
        CU[k] = u; CV[k] = v;
        TMAX[u] = 1; TMAX[v] = 1;
        if (use_warm && len > 0) {
            Route *rt = &ROUTES[k];
            rt->cap = len + 64;
            rt->cells = (int32_t*)malloc(rt->cap * sizeof(int32_t));
            rt->is_free = (uint8_t*)malloc(rt->cap * sizeof(uint8_t));
            rt->len = len;
            int nb = 0, pz = -1;
            for (int i = 0; i < len; i++) {
                int z, x, y;
                if (fscanf(fi, "%d %d %d", &z, &x, &y) != 3) return 1;
                rt->cells[i] = z * WH + y * W + x;
                rt->is_free[i] = is_zone(x, y, u, v) ? 0 : 1;
                if (i > 0 && z != pz) nb++;
                pz = z;
            }
            rt->bumps = nb;
            route_add_remove(k, +1);
            n_warm++;
        } else {
            for (int i = 0; i < len; i++) { int z, x, y; if (fscanf(fi, "%d %d %d", &z, &x, &y) != 3) return 1; }
        }
        ord[k].k = k;
        ord[k].dist = abs(QX[u] - QX[v]) + abs(QY[u] - QY[v]);
    }
    fclose(fi);
    int use_desc = (argc >= 5 && strcmp(argv[4], "desc") == 0);
    qsort(ord, N_NETS, sizeof(NetOrd), use_desc ? cmp_desc : cmp_asc);

    GSCORE = (float*)malloc(szB * sizeof(float));
    PARENT = (int32_t*)malloc(szB * sizeof(int32_t));
    SEEN_STAMP = (uint32_t*)calloc(szB, sizeof(uint32_t));
    CLOSED_STAMP = (uint32_t*)calloc(szB, sizeof(uint32_t));
    HEAP_CAP = 524288;
    HEAP = (HeapItem*)malloc(HEAP_CAP * sizeof(HeapItem));

    printf("=== Incremental Exact-Bump HV+Parity Router v2: %d nets (%dx%d, warm=%d) ===\n", N_NETS, W, H, n_warm);
    fflush(stdout);
    if (n_warm > 0) {
        if (!resolve_conflicts(max_iters)) { printf("  FAILED to resolve warm conflicts!\n"); return 2; }
    }

    int clean_cnt = n_warm;
    for (int idx = 0; idx < N_NETS; idx++) {
        int k = ord[idx].k;
        if (ROUTES[k].placed) continue;
        // Fast bounded strict-clean first, then full-grid strict-clean!
        if (route_exact(k, 100.0f, 3.5f, 1, 60, 1.15f) || route_exact(k, 100.0f, 3.5f, 1, 0, 1.15f)) {
            route_add_remove(k, +1);
            clean_cnt++;
            if ((idx + 1) % 50 == 0 || idx + 1 == N_NETS) {
                printf("  [%3d/%3d] clean_so_far=%d (last len=%d bumps=%d)\n", idx+1, N_NETS, clean_cnt, ROUTES[k].len, ROUTES[k].bumps);
                fflush(stdout);
            }
            continue;
        }
        // Reset HIST mildly for fresh local negotiation
        for (size_t i = 0; i < sz2; i++) HIST[i] = 1.0f;
        if (!route_exact(k, 40.0f, 3.5f, 0, 80, 1.15f)) {
            route_exact(k, 40.0f, 3.5f, 0, 0, 1.15f);
        }
        route_add_remove(k, +1);
        int c = route_conflicts(k, 0.0f);
        printf("  [%3d/%3d] net %3d (dist=%d): soft insert len=%d bumps=%d conf=%d -> negotiating...\n",
               idx+1, N_NETS, k, ord[idx].dist, ROUTES[k].len, ROUTES[k].bumps, c);
        fflush(stdout);
        if (!resolve_conflicts(max_iters)) {
            printf("  FAILED to resolve net %d!\n", k);
            return 2;
        }
        printf("  [%3d/%3d] net %3d: RESOLVED TO 0 CONFLICTS!\n", idx+1, N_NETS, k);
        fflush(stdout);
    }

    FILE *fo = fopen(argv[2], "w");
    int tot_steps = 0, tot_bumps = 0;
    for (int k = 0; k < N_NETS; k++) {
        Route *rt = &ROUTES[k];
        int32_t c0 = rt->cells[0];
        int z0 = c0 / WH, rem0 = c0 - z0 * WH, y0 = rem0 / W, x0 = rem0 - y0 * W;
        fprintf(fo, "1 %d %d %d ", z0, x0, y0);
        int px = x0, py = y0, pz = z0;
        for (int i = 1; i < rt->len; i++) {
            int32_t ci = rt->cells[i];
            int zi = ci / WH, remi = ci - zi * WH, yi = remi / W, xi = remi - yi * W;
            if (zi != pz) { fputc(zi > pz ? 'U' : 'D', fo); tot_bumps++; }
            else {
                int dx = xi - px, dy = yi - py;
                char ch = '?';
                for (int d = 0; d < 8; d++) if (DX[d] == dx && DY[d] == dy) { ch = DCH[d]; break; }
                fputc(ch, fo); tot_steps++;
            }
            px = xi; py = yi; pz = zi;
        }
        fputc('\n', fo);
    }
    fclose(fo);
    printf("INC HV TIER-1 SUCCESS! steps=%d bumps=%d (strict_clean=%d/%d)\n", tot_steps, tot_bumps, clean_cnt, N_NETS);
    return 0;
}
