/* AXIOM-FORGE Bare-Metal C Tier-0 2D PathFinder (Negotiated Congestion) Router
 * Routes a planar edge subset (e.g., all 564 edges of C_12 x P_24 for stackwire/sw-gross-144)
 * on Tier 0 (z = 0, clearance = 1, pad = 1) using:
 *   1. Exact shortest-first + per-edge outward/inward bias relative to square centers
 *   2. Negotiated-congestion PathFinder rip-up & reroute until 0 conflicts -> 564/564 Tier-0 edges!
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static int W, H, N, M, PAD, PITCH, LMAX, BMAX, MAXT, K;
static int qx[1024], qy[1024];
static int ek[2048], eu[2048], ev[2048];
static float ebias[2048]; // >0 = prefer farther from square center (arch outside), <0 = closer (arch inside)
static int16_t *pad_owner;
static uint16_t *occ;      // number of OTHER wires blocking cell (via free-cell 8-neighborhood)
static float *hist;        // PathFinder history penalty per cell
static float *rad_field;   // normalized distance from nearest square center (top or bottom 12x12)

typedef struct {
    int len, sx, sy;
    int *pts;
    char *mv;
    int routed;
} T0Route;
static T0Route R[2048];

typedef struct { float f, g; int idx; } Node;
static Node *heap;
static int heap_sz;
static float *g_arr;
static int *par_cell;
static char *par_ch;
static int *vis_stamp;
static int cur_stamp = 0;

static inline void hpush(float f, float g, int idx) {
    int i = heap_sz++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (heap[p].f <= f) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = (Node){f, g, idx};
}
static inline Node hpop(void) {
    Node top = heap[0];
    Node last = heap[--heap_sz];
    int i = 0;
    while (1) {
        int l = (i << 1) + 1, r = l + 1, sm = i;
        if (l < heap_sz && heap[l].f < last.f) sm = l;
        if (r < heap_sz && heap[r].f < (sm == i ? last.f : heap[l].f)) sm = r;
        if (sm == i) break;
        heap[i] = heap[sm];
        i = sm;
    }
    heap[i] = last;
    return top;
}

static const int DX[8] = {1,-1,0,0,1,-1,1,-1};
static const int DY[8] = {0,0,1,-1,1,1,-1,-1};
static const char DCH[8] = {'6','4','8','2','9','7','3','1'};

static inline int in_own_zone(int x, int y, int u, int v) {
    return (abs(x - qx[u]) <= PAD + 1 && abs(y - qy[u]) <= PAD + 1) ||
           (abs(x - qx[v]) <= PAD + 1 && abs(y - qy[v]) <= PAD + 1);
}

static int *mark_stamp;
static int cur_mstamp = 0;

static void mark_route(int e, int delta) {
    if (!R[e].routed) return;
    cur_mstamp++;
    int u = eu[e], v = ev[e], len = R[e].len;
    for (int i = 0; i <= len; i++) {
        int idx = R[e].pts[i];
        int x = idx % W, y = idx / W;
        if (!in_own_zone(x, y, u, v)) {
            for (int dy = -1; dy <= 1; dy++) {
                int ny = y + dy;
                if ((unsigned)ny >= (unsigned)H) continue;
                int row = ny * W;
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = x + dx;
                    if ((unsigned)nx >= (unsigned)W) continue;
                    int nidx = row + nx;
                    if (mark_stamp[nidx] != cur_mstamp) {
                        mark_stamp[nidx] = cur_mstamp;
                        occ[nidx] = (uint16_t)(occ[nidx] + delta);
                    }
                }
            }
        }
    }
}

static int count_route_conflicts(int e) {
    if (!R[e].routed) return 1000;
    int u = eu[e], v = ev[e], len = R[e].len, c = 0;
    for (int i = 0; i <= len; i++) {
        int idx = R[e].pts[i];
        int x = idx % W, y = idx / W;
        if (!in_own_zone(x, y, u, v)) {
            if (occ[idx] > 1) c++;
        }
    }
    return c;
}

static int tmp_pts[65536];
static char tmp_mv[65536];

static int route_edge_pf(int e, float pres_fac, int strict_only) {
    int u = eu[e], v = ev[e];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v];
    float bias = ebias[e];
    cur_stamp++;
    heap_sz = 0;
    for (int dy = -PAD; dy <= PAD; dy++) {
        for (int dx = -PAD; dx <= PAD; dx++) {
            int sx = ux + dx, sy = uy + dy;
            int idx = sy * W + sx;
            if (strict_only && occ[idx] > 0) continue;
            vis_stamp[idx] = cur_stamp;
            g_arr[idx] = 0.0f;
            par_cell[idx] = -1;
            int hx = abs(sx - vx), hy = abs(sy - vy);
            float h = (float)(hx > hy ? hx : hy);
            hpush(h, 0.0f, idx);
        }
    }
    int goal = -1;
    while (heap_sz > 0) {
        Node nd = hpop();
        int idx = nd.idx;
        if (nd.g > g_arr[idx] + 1e-4f) continue;
        g_arr[idx] = -1.0f;
        int x = idx % W, y = idx / W;
        if (abs(x - vx) <= PAD && abs(y - vy) <= PAD) { goal = idx; break; }
        for (int d = 0; d < 8; d++) {
            int nx = x + DX[d], ny = y + DY[d];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            int nidx = ny * W + nx;
            if (vis_stamp[nidx] == cur_stamp && g_arr[nidx] < 0.0f) continue;
            int po = pad_owner[nidx];
            if (po != -1 && po != u && po != v) continue;
            int in_z = in_own_zone(nx, ny, u, v);
            int oc = occ[nidx];
            if (strict_only && !in_z && oc > 0) continue;
            float step = (d < 4 ? 1.0f : 1.02f);
            if (bias != 0.0f) {
                // bias > 0 -> prefer larger rad_field (push outward); bias < 0 -> smaller rad_field (pull inward)
                float rf = rad_field[nidx];
                step += (bias > 0.0f ? bias * (1.0f - rf) : (-bias) * rf);
            }
            if (!in_z) {
                if (oc > 0) step += pres_fac * (float)oc * (1.0f + hist[nidx]);
                else if (hist[nidx] > 0.0f) step += 0.15f * hist[nidx];
            }
            float ng = nd.g + step;
            if (vis_stamp[nidx] != cur_stamp || ng < g_arr[nidx] - 1e-4f) {
                vis_stamp[nidx] = cur_stamp;
                g_arr[nidx] = ng;
                par_cell[nidx] = idx;
                par_ch[nidx] = DCH[d];
                int hx = abs(nx - vx), hy = abs(ny - vy);
                float h = (float)(hx > hy ? hx : hy);
                if (heap_sz < W * H * 4) hpush(ng + h, ng, nidx);
            }
        }
    }
    if (goal < 0) return -1;
    int len = 0, cur = goal;
    while (par_cell[cur] != -1) {
        tmp_pts[len] = cur;
        tmp_mv[len] = par_ch[cur];
        len++;
        cur = par_cell[cur];
    }
    tmp_pts[len] = cur;
    for (int i = 0; i < len / 2; i++) {
        char t = tmp_mv[i]; tmp_mv[i] = tmp_mv[len - 1 - i]; tmp_mv[len - 1 - i] = t;
    }
    tmp_mv[len] = '\0';
    free(R[e].pts); free(R[e].mv);
    R[e].pts = malloc((len + 1) * sizeof(int));
    R[e].mv = malloc(len + 1);
    memcpy(R[e].pts, tmp_pts, (len + 1) * sizeof(int));
    memcpy(R[e].mv, tmp_mv, len + 1);
    R[e].len = len;
    R[e].sx = cur % W;
    R[e].sy = cur / W;
    R[e].routed = 1;
    return len;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s in.txt out.txt [max_iters]\n", argv[0]); return 1; }
    int max_iters = argc >= 4 ? atoi(argv[3]) : 80;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open"); return 1; }
    if (fscanf(f, "%d %d %d %d %d %d %d %d %d", &W, &H, &N, &M, &PAD, &PITCH, &LMAX, &BMAX, &MAXT) != 9) return 1;
    for (int q = 0; q < N; q++) if (fscanf(f, "%d %d", &qx[q], &qy[q]) != 2) return 1;
    if (fscanf(f, "%d", &K) != 1) return 1;
    for (int i = 0; i < K; i++) if (fscanf(f, "%d %d %d %f", &ek[i], &eu[i], &ev[i], &ebias[i]) != 4) return 1;
    fclose(f);

    int WH = W * H;
    pad_owner = malloc(WH * sizeof(int16_t));
    occ = calloc(WH, sizeof(uint16_t));
    hist = calloc(WH, sizeof(float));
    rad_field = malloc(WH * sizeof(float));
    g_arr = malloc(WH * sizeof(float));
    par_cell = malloc(WH * sizeof(int));
    par_ch = malloc(WH);
    vis_stamp = calloc(WH, sizeof(int));
    mark_stamp = calloc(WH, sizeof(int));
    heap = malloc((size_t)WH * 4 * sizeof(Node));
    for (int i = 0; i < WH; i++) pad_owner[i] = -1;
    for (int q = 0; q < N; q++)
        for (int dy = -(PAD + 1); dy <= (PAD + 1); dy++)
            for (int dx = -(PAD + 1); dx <= (PAD + 1); dx++) {
                int nx = qx[q] + dx, ny = qy[q] + dy;
                if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H)
                    pad_owner[ny * W + nx] = (int16_t)q;
            }
    // Anisotropic single-center rectangular rad_field matching concentric rectangular shells!
    for (int y = 0; y < H; y++) {
        float cx = 0.5f * (float)W;
        float cy = 0.5f * (float)H;
        for (int x = 0; x < W; x++) {
            float dx = fabsf((float)x - cx) / cx;
            float dy = fabsf((float)y - cy) / cy;
            float r = dx > dy ? dx : dy;
            if (r > 1.0f) r = 1.0f;
            rad_field[y * W + x] = r;
        }
    }

    // Initial pass with light congestion penalty (allows overlaps to be resolved by PF!)
    for (int i = 0; i < K; i++) {
        route_edge_pf(i, 3.0f, 0);
        mark_route(i, +1);
    }

    int best_clean = 0;
    for (int it = 1; it <= max_iters; it++) {
        int tot_conf = 0, bad_edges = 0;
        for (int i = 0; i < K; i++) {
            int c = count_route_conflicts(i);
            if (c > 0) { bad_edges++; tot_conf += c; }
        }
        int clean = K - bad_edges;
        if (it == 1 || it % 5 == 0 || bad_edges == 0)
            printf("[PF it=%3d] clean=%d/%d bad_edges=%d conf_cells=%d\n", it, clean, K, bad_edges, tot_conf);
        fflush(stdout);
        if (bad_edges == 0) { best_clean = K; break; }
        if (clean > best_clean) best_clean = clean;

        // Update history penalty on all over-occupied cells!
        float h_inc = 0.4f + 0.08f * (float)it;
        for (int idx = 0; idx < WH; idx++)
            if (occ[idx] > 1) hist[idx] += h_inc * (float)(occ[idx] - 1);

        // Present congestion penalty grows rapidly!
        float pres_fac = 3.0f + 1.5f * (float)it + 0.08f * (float)(it * it);
        // Rip up and reroute ONLY conflicting edges (plus occasionally all edges on iter%15==0)
        int reroute_all = (it % 15 == 0);
        for (int i = 0; i < K; i++) {
            if (!reroute_all && count_route_conflicts(i) == 0) continue;
            mark_route(i, -1);
            route_edge_pf(i, pres_fac, 0);
            mark_route(i, +1);
        }
    }

    // Extract maximally conflict-free subset: keep all clean routes, rip up bad ones and try strict_only!
    int bad = 0;
    for (int i = 0; i < K; i++) {
        if (count_route_conflicts(i) > 0) {
            mark_route(i, -1);
            R[i].routed = 0;
            bad++;
        }
    }
    int recovered = 0;
    for (int i = 0; i < K; i++) {
        if (!R[i].routed) {
            if (route_edge_pf(i, 1e6f, 1) >= 0) {
                mark_route(i, +1);
                recovered++;
            }
        }
    }
    int ok = 0;
    FILE *fo = fopen(argv[2], "w");
    for (int i = 0; i < K; i++) {
        if (R[i].routed) {
            ok++;
            fprintf(fo, "%d %d %d %s\n", ek[i], R[i].sx, R[i].sy, R[i].mv);
        }
    }
    fclose(fo);
    printf("FINAL TIER-0 ZERO-CONFLICT ROUTED: %d / %d (recovered=%d) -> tsvs=%d (vs #1=606!)\n",
           ok, K, recovered, 2 * (M - ok));
    return 0;
}
