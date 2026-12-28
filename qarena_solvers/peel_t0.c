#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/*
 * Homotopy-Preserving Strict-Clean Tier-0 Peeler!
 * - Loads N_FIX frozen routes + N_PEEL routes (each with optional ref_cells homotopy corridor!).
 * - When ref_len > 0, runs a fast BFS up to radius CORR_R around ref_cells so the peeled route
 *   stays 100% INSIDE its exact ref#39 planar homotopy corridor (NEVER braids around pads!),
 *   while snapping tightly inward onto exact border parity tracks!
 */

static int W, H, PAD, NQ, N_NETS;
static int *QX, *QY;
static int *CU, *CV, *IS_FIX;
static int16_t *PADMAP;

static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};
static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
static const char DCH[8] = {'6', '4', '8', '2', '9', '7', '3', '1'};
static const float DSTEP[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.05f, 1.05f, 1.05f, 1.05f};

typedef struct {
    int len, cap;
    int32_t *cells;
    uint8_t *is_free;
    int ref_len;
    int32_t *ref_cells;
    int placed;
} Route;

static Route *ROUTES;
static uint16_t *BLK_ANY, *BLK_FREE;
static float *GSCORE;
static int32_t *PARENT;
static uint32_t *SEEN, *CLOSED, *REF_STAMP;
static uint8_t *REF_DIST;
static int32_t *BFS_Q;
static uint32_t STAMP = 1, RSTAMP = 1;

typedef struct { float f; int32_t id; } HeapItem;
static HeapItem *HEAP;
static int HEAP_LEN, HEAP_CAP;

static inline void heap_push(float f, int32_t id) {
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
    HEAP[i].f = f; HEAP[i].id = id;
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

static inline int is_foreign_pad(int x, int y, int u, int v) {
    int16_t ow = PADMAP[y * W + x];
    return (ow >= 0 && ow != u && ow != v);
}

static void route_add(int k, int delta) {
    Route *rt = &ROUTES[k];
    for (int i = 0; i < rt->len; i++) {
        int32_t id = rt->cells[i];
        int y = id / W, x = id - y * W;
        int x0 = x > 0 ? x - 1 : 0, x1 = x + 1 < W ? x + 1 : W - 1;
        int y0 = y > 0 ? y - 1 : 0, y1 = y + 1 < H ? y + 1 : H - 1;
        for (int ny = y0; ny <= y1; ny++) {
            int row = ny * W;
            for (int nx = x0; nx <= x1; nx++) BLK_ANY[row + nx] += delta;
        }
        if (rt->is_free[i]) {
            for (int ny = y0; ny <= y1; ny++) {
                int row = ny * W;
                for (int nx = x0; nx <= x1; nx++) BLK_FREE[row + nx] += delta;
            }
        }
    }
    rt->placed = (delta > 0) ? 1 : 0;
}

static void build_corridor(int k, int radius) {
    RSTAMP++;
    int qh = 0, qt = 0;
    Route *rt = &ROUTES[k];
    for (int i = 0; i < rt->ref_len; i++) {
        int32_t id = rt->ref_cells[i];
        if (REF_STAMP[id] != RSTAMP) {
            REF_STAMP[id] = RSTAMP; REF_DIST[id] = 0; BFS_Q[qt++] = id;
        }
    }
    // Also seed endpoints' 5x5 zones so start/end pads are always inside corridor!
    int qs[2] = {CU[k], CV[k]};
    for (int qi = 0; qi < 2; qi++) {
        int qx = QX[qs[qi]], qy = QY[qs[qi]];
        for (int dy = -PAD-1; dy <= PAD+1; dy++) {
            int y = qy + dy; if (y < 0 || y >= H) continue;
            for (int dx = -PAD-1; dx <= PAD+1; dx++) {
                int x = qx + dx; if (x < 0 || x >= W) continue;
                int32_t id = y * W + x;
                if (REF_STAMP[id] != RSTAMP) {
                    REF_STAMP[id] = RSTAMP; REF_DIST[id] = 0; BFS_Q[qt++] = id;
                }
            }
        }
    }
    while (qh < qt) {
        int32_t cur = BFS_Q[qh++];
        uint8_t cd = REF_DIST[cur];
        if (cd >= radius) continue;
        int y = cur / W, x = cur - y * W;
        for (int d = 0; d < 4; d++) {
            int nx = x + DX[d], ny = y + DY[d];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            int32_t nid = ny * W + nx;
            if (REF_STAMP[nid] != RSTAMP) {
                REF_STAMP[nid] = RSTAMP; REF_DIST[nid] = cd + 1; BFS_Q[qt++] = nid;
            }
        }
    }
}

static int route_strict(int k, int corr_r) {
    int u = CU[k], v = CV[k];
    int ux = QX[u], uy = QY[u], vx = QX[v], vy = QY[v];
    int use_corr = (corr_r > 0 && ROUTES[k].ref_len > 0);
    if (use_corr) build_corridor(k, corr_r);

    STAMP++;
    if (STAMP == 0) {
        memset(SEEN, 0, (size_t)W * H * sizeof(uint32_t));
        memset(CLOSED, 0, (size_t)W * H * sizeof(uint32_t));
        STAMP = 1;
    }
    HEAP_LEN = 0;
    for (int dy = -PAD; dy <= PAD; dy++) {
        int y = uy + dy; if (y < 0 || y >= H) continue;
        for (int dx = -PAD; dx <= PAD; dx++) {
            int x = ux + dx; if (x < 0 || x >= W) continue;
            int32_t id = y * W + x;
            if (BLK_FREE[id] > 0) continue;
            int hx = abs(x - vx) - PAD; if (hx < 0) hx = 0;
            int hy = abs(y - vy) - PAD; if (hy < 0) hy = 0;
            float h0 = (float)(hx > hy ? hx : hy);
            GSCORE[id] = 0.0f; PARENT[id] = -1; SEEN[id] = STAMP;
            heap_push(h0, id);
        }
    }
    int32_t goal = -1;
    float cx = 0.5f * (float)W, cy = 0.5f * (float)H;
    while (HEAP_LEN > 0) {
        HeapItem it = heap_pop();
        int32_t cur = it.id;
        if (CLOSED[cur] == STAMP) continue;
        CLOSED[cur] = STAMP;
        float gcur = GSCORE[cur];
        int y = cur / W, x = cur - y * W;
        if (is_in_pad(x, y, v)) { goal = cur; break; }
        for (int d = 0; d < 8; d++) {
            int nx = x + DX[d], ny = y + DY[d];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            if (is_foreign_pad(nx, ny, u, v)) continue;
            int32_t nid = ny * W + nx;
            if (CLOSED[nid] == STAMP) continue;
            if (use_corr && REF_STAMP[nid] != RSTAMP) continue;
            int zc = is_zone(nx, ny, u, v);
            int c = zc ? BLK_FREE[nid] : BLK_ANY[nid];
            if (c > 0) continue;
            float pen = 0.0f;
            // Pure inward-hugging gradient + exact border parity snap (REF_STAMP is hard corridor wall ONLY, NO pull back to old x!)
            if (nx <= 14) {
                pen += 1.5f * (float)(14 - nx) / 14.0f;
                if (nx & 1) pen += 0.50f;
            } else if (nx >= W - 15) {
                pen += 1.5f * (float)(nx - (W - 15)) / 14.0f;
                if (!(nx & 1)) pen += 0.50f;
            }
            if (ny <= 10 || ny >= H - 11) {
                pen += 0.45f * fabsf((float)ny - cy) / cy;
                if (ny & 1) pen += 0.35f;
            }
            float ng = gcur + DSTEP[d] + pen;
            if (SEEN[nid] != STAMP || ng < GSCORE[nid] - 1e-4f) {
                SEEN[nid] = STAMP; GSCORE[nid] = ng; PARENT[nid] = cur;
                int hx = abs(nx - vx) - PAD; if (hx < 0) hx = 0;
                int hy = abs(ny - vy) - PAD; if (hy < 0) hy = 0;
                float nh = (float)(hx > hy ? hx : hy);
                heap_push(ng + nh, nid);
            }
        }
    }
    if (goal < 0) return 0;
    int plen = 0;
    for (int32_t p = goal; p >= 0; p = PARENT[p]) plen++;
    Route *rt = &ROUTES[k];
    rt->cap = plen + 16;
    rt->cells = (int32_t*)realloc(rt->cells, rt->cap * sizeof(int32_t));
    rt->is_free = (uint8_t*)realloc(rt->is_free, rt->cap * sizeof(uint8_t));
    rt->len = plen;
    int32_t p = goal;
    for (int i = plen - 1; i >= 0; i--) {
        rt->cells[i] = p;
        int y = p / W, x = p - y * W;
        rt->is_free[i] = is_zone(x, y, u, v) ? 0 : 1;
        p = PARENT[p];
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    FILE *fi = fopen(argv[1], "r");
    if (!fi) { perror("open"); return 1; }
    if (fscanf(fi, "%d %d %d %d %d", &W, &H, &PAD, &NQ, &N_NETS) != 5) return 1;
    QX = (int*)malloc(NQ * sizeof(int)); QY = (int*)malloc(NQ * sizeof(int));
    for (int i = 0; i < NQ; i++) if (fscanf(fi, "%d %d", &QX[i], &QY[i]) != 2) return 1;

    CU = (int*)malloc(N_NETS * sizeof(int));
    CV = (int*)malloc(N_NETS * sizeof(int));
    IS_FIX = (int*)malloc(N_NETS * sizeof(int));
    ROUTES = (Route*)calloc(N_NETS, sizeof(Route));

    size_t sz = (size_t)W * H;
    PADMAP = (int16_t*)malloc(sz * sizeof(int16_t));
    for (size_t i = 0; i < sz; i++) PADMAP[i] = -1;
    for (int q = 0; q < NQ; q++)
        for (int dy = -PAD; dy <= PAD; dy++)
            for (int dx = -PAD; dx <= PAD; dx++)
                PADMAP[(QY[q] + dy) * W + (QX[q] + dx)] = (int16_t)q;

    BLK_ANY = (uint16_t*)calloc(sz, sizeof(uint16_t));
    BLK_FREE = (uint16_t*)calloc(sz, sizeof(uint16_t));
    GSCORE = (float*)malloc(sz * sizeof(float));
    PARENT = (int32_t*)malloc(sz * sizeof(int32_t));
    SEEN = (uint32_t*)calloc(sz, sizeof(uint32_t));
    CLOSED = (uint32_t*)calloc(sz, sizeof(uint32_t));
    REF_STAMP = (uint32_t*)calloc(sz, sizeof(uint32_t));
    REF_DIST = (uint8_t*)malloc(sz * sizeof(uint8_t));
    BFS_Q = (int32_t*)malloc(sz * sizeof(int32_t));
    HEAP_CAP = 262144;
    HEAP = (HeapItem*)malloc(HEAP_CAP * sizeof(HeapItem));

    int *peel_order = (int*)malloc(N_NETS * sizeof(int));
    int n_peel = 0, n_fix = 0;
    for (int k = 0; k < N_NETS; k++) {
        int u, v, fix, len;
        if (fscanf(fi, "%d %d %d %d", &u, &v, &fix, &len) != 4) return 1;
        CU[k] = u; CV[k] = v; IS_FIX[k] = fix;
        if (fix) {
            n_fix++;
            ROUTES[k].cap = len + 8; ROUTES[k].len = len;
            ROUTES[k].cells = (int32_t*)malloc(ROUTES[k].cap * sizeof(int32_t));
            ROUTES[k].is_free = (uint8_t*)malloc(ROUTES[k].cap * sizeof(uint8_t));
            for (int i = 0; i < len; i++) {
                int x, y; if (fscanf(fi, "%d %d", &x, &y) != 2) return 1;
                ROUTES[k].cells[i] = y * W + x;
                ROUTES[k].is_free[i] = is_zone(x, y, u, v) ? 0 : 1;
            }
            route_add(k, +1);
        } else {
            ROUTES[k].ref_len = len;
            if (len > 0) {
                ROUTES[k].ref_cells = (int32_t*)malloc(len * sizeof(int32_t));
                for (int i = 0; i < len; i++) {
                    int x, y; if (fscanf(fi, "%d %d", &x, &y) != 2) return 1;
                    ROUTES[k].ref_cells[i] = y * W + x;
                }
            }
            peel_order[n_peel++] = k;
        }
    }
    fclose(fi);

    printf("=== Homotopy-Corridor Move-to-Front Peeler: %d fixed + %d peel ===\n", n_fix, n_peel);
    int best_failed = n_peel + 1;
    int success = 0;
    int *best_ord = (int*)malloc(n_peel * sizeof(int));
    memcpy(best_ord, peel_order, n_peel * sizeof(int));
    for (int attempt = 0; attempt < 80; attempt++) {
        for (int i = 0; i < n_peel; i++) {
            int k = peel_order[i];
            if (ROUTES[k].placed) route_add(k, -1);
        }
        int failed = 0, pick_pos = -1;
        for (int i = 0; i < n_peel; i++) {
            int k = peel_order[i];
            int ok = route_strict(k, 2);
            if (!ok) ok = route_strict(k, 3);
            if (ok) {
                route_add(k, +1);
            } else {
                if (pick_pos < 0 && i > 0) pick_pos = i;
                if (attempt == 0) printf("  [attempt 0 fail] pos=%d u=(%d,%d) v=(%d,%d)\n", i, QX[CU[k]], QY[CU[k]], QX[CV[k]], QY[CV[k]]);
                failed++;
            }
        }
        if (failed < best_failed) {
            best_failed = failed;
            memcpy(best_ord, peel_order, n_peel * sizeof(int));
            printf("  attempt %2d: failed=%d/%d\n", attempt, failed, n_peel);
            fflush(stdout);
        }
        if (failed == 0) { success = 1; break; }
        // Gentle local bubble (-1 or -2) from best_ord, or random adjacent swap!
        memcpy(peel_order, best_ord, n_peel * sizeof(int));
        if (attempt < 20 && pick_pos > 0) {
            int shift = 1 + (attempt % pick_pos);
            int fk = peel_order[pick_pos];
            int target = pick_pos - shift;
            for (int j = pick_pos; j > target; j--) peel_order[j] = peel_order[j - 1];
            peel_order[target] = fk;
        } else {
            // Random 2-element swap in peel_order
            int a = rand() % n_peel, b = rand() % n_peel;
            int tmp = peel_order[a]; peel_order[a] = peel_order[b]; peel_order[b] = tmp;
        }
    }
    if (!success) {
        // Print remaining failed nets on last attempt
        for (int i = 0; i < n_peel; i++) {
            int k = peel_order[i];
            if (!ROUTES[k].placed)
                printf("  STILL FAILED [%d/%d] u=(%d,%d) v=(%d,%d)\n", i+1, n_peel, QX[CU[k]], QY[CU[k]], QX[CV[k]], QY[CV[k]]);
        }
        return 2;
    }

    FILE *fo = fopen(argv[2], "w");
    int tot = 0;
    for (int k = 0; k < N_NETS; k++) {
        Route *rt = &ROUTES[k];
        int32_t c0 = rt->cells[0];
        int y0 = c0 / W, x0 = c0 - y0 * W;
        fprintf(fo, "0 0 %d %d ", x0, y0);
        int px = x0, py = y0;
        for (int i = 1; i < rt->len; i++) {
            int32_t ci = rt->cells[i];
            int yi = ci / W, xi = ci - yi * W;
            int dx = xi - px, dy = yi - py;
            char ch = '?';
            for (int d = 0; d < 8; d++) if (DX[d] == dx && DY[d] == dy) { ch = DCH[d]; break; }
            fputc(ch, fo);
            tot++;
            px = xi; py = yi;
        }
        fputc('\n', fo);
    }
    fclose(fo);
    printf("PEEL 100%% STRICT-CLEAN SUCCESS! total_t0_steps=%d\n", tot);
    return 0;
}
