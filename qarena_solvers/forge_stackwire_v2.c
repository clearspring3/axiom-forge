#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

/* forge_stackwire_v2.c — Exact Multi-Tier Demotion + 2-for-1 Tier-0 Swap + Tier-1 Rip-Up-and-Reroute
   + Exact Minimum-Length (steps*32 + bumps) A* Optimizer for QArena stackwire!
   - Strictly single-threaded BELOW_NORMAL, 0% GPU. */

#define MAX_W 520
#define MAX_H 720
#define MAX_N 1024
#define MAX_M 2048
#define MAX_T 4

static int W, H, N, M, PAD, PITCH, LMAX, BMAX, MAXT;
static int qx[MAX_N], qy[MAX_N];
static int cu[MAX_M], cv[MAX_M];
static int16_t padmap[MAX_H][MAX_W];
static int16_t zonemap[MAX_H][MAX_W];

typedef struct {
    int tier, z0, x0, y0, len, steps, bumps;
    char *moves;
    int npts;
    int *px, *py;
    uint8_t *pz;
} Route;

static Route R[MAX_M];
static int tmax[MAX_N];

static uint16_t free_cnt[MAX_T][2][MAX_H][MAX_W];
static uint16_t any_cnt[MAX_T][2][MAX_H][MAX_W];
static uint16_t free_dil[MAX_T][2][MAX_H][MAX_W];
static uint16_t any_dil[MAX_T][2][MAX_H][MAX_W];

static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};
static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
static const char DCH[8] = {'6', '4', '8', '2', '9', '7', '3', '1'};

static inline int ch_dx(char c) {
    switch(c){ case '6':case '9':case '3':return 1; case '4':case '7':case '1':return -1; default:return 0; }
}
static inline int ch_dy(char c) {
    switch(c){ case '8':case '9':case '7':return 1; case '2':case '3':case '1':return -1; default:return 0; }
}
static inline int ch_dz(char c) { return (c == 'U') ? 1 : ((c == 'D') ? -1 : 0); }
static inline int cheb(int x1, int y1, int x2, int y2) {
    int a = x1 - x2; if (a < 0) a = -a;
    int b = y1 - y2; if (b < 0) b = -b;
    return a > b ? a : b;
}

static void decode_route(int k) {
    Route *rt = &R[k];
    int n = rt->len + 1;
    rt->npts = n;
    free(rt->px); free(rt->py); free(rt->pz);
    rt->px = (int *)malloc(n * sizeof(int));
    rt->py = (int *)malloc(n * sizeof(int));
    rt->pz = (uint8_t *)malloc(n * sizeof(uint8_t));
    int x = rt->x0, y = rt->y0, z = rt->z0;
    rt->px[0] = x; rt->py[0] = y; rt->pz[0] = (uint8_t)z;
    int st = 0, bu = 0;
    for (int i = 0; i < rt->len; i++) {
        char c = rt->moves[i];
        if (c == 'U' || c == 'D') bu++; else st++;
        x += ch_dx(c); y += ch_dy(c); z += ch_dz(c);
        rt->px[i+1] = x; rt->py[i+1] = y; rt->pz[i+1] = (uint8_t)z;
    }
    rt->steps = st; rt->bumps = bu;
}

static void grid_apply(int k, int delta) {
    Route *rt = &R[k];
    int t = rt->tier, u = cu[k], v = cv[k];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v], zr = PAD + 1;
    for (int i = 0; i < rt->npts; i++) {
        int x = rt->px[i], y = rt->py[i], z = rt->pz[i];
        int is_zone = (cheb(x, y, ux, uy) <= zr || cheb(x, y, vx, vy) <= zr);
        any_cnt[t][z][y][x] += delta;
        if (!is_zone) free_cnt[t][z][y][x] += delta;
        for (int dy = -1; dy <= 1; dy++) {
            int ny = y + dy; if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx; if (nx < 0 || nx >= W) continue;
                any_dil[t][z][ny][nx] += delta;
                if (!is_zone) free_dil[t][z][ny][nx] += delta;
            }
        }
    }
}

static void recompute_tmax(void) {
    memset(tmax, 0, sizeof(tmax));
    for (int k = 0; k < M; k++) {
        if (R[k].tier > tmax[cu[k]]) tmax[cu[k]] = R[k].tier;
        if (R[k].tier > tmax[cv[k]]) tmax[cv[k]] = R[k].tier;
    }
}

/* Check if placing a route for coupler k on tier t would violate any existing route's foreign_pad
   when tmax[u] or tmax[v] increases! (Only possible if t > old tmax[u] or t > old tmax[v]). */
static int promotion_safe(int k, int new_t) {
    int qs[2] = {cu[k], cv[k]};
    for (int qi = 0; qi < 2; qi++) {
        int q = qs[qi];
        if (new_t <= tmax[q]) continue;
        /* Check if any existing route on tier t' in (tmax[q], new_t] enters pad(q) at forbidden z! */
        for (int j = 0; j < M; j++) {
            if (j == k || cu[j] == q || cv[j] == q) continue;
            int tj = R[j].tier;
            if (tj == 0 || tj > new_t) continue;
            for (int i = 0; i < R[j].npts; i++) {
                if (padmap[R[j].py[i]][R[j].px[i]] == q) {
                    int z = R[j].pz[i];
                    if ((z == 0 && tj <= new_t) || (z == 1 && tj < new_t)) return 0;
                }
            }
        }
    }
    return 1;
}

static inline int cell_ok(int k, int t, int z, int x, int y) {
    int u = cu[k], v = cv[k];
    int ow = padmap[y][x];
    if (ow >= 0 && ow != u && ow != v) {
        if (t == 0) return 0;
        int tq = tmax[ow];
        if ((z == 0 && t <= tq) || (z == 1 && t < tq)) return 0;
    }
    int zow = zonemap[y][x];
    if (zow == u || zow == v) return free_dil[t][z][y][x] == 0;
    else return any_dil[t][z][y][x] == 0;
}

/* Layered exact A* with generation counter!
   For tier 0: 1 layer (b=0, z=0), cost = steps.
   For tier t>=1: state = ((b * 2 + z) * H + y) * W + x, cost = steps * 32 + bumps. */
typedef struct { int f, g, id; } HNode;
static HNode *g_heap;
static int g_hsz, g_hcap;
static int32_t *g_dist;
static int32_t *g_par;
static uint8_t *g_dir;
static uint32_t *g_gen;
static uint32_t g_cur_gen = 0;

static inline void hpush(int f, int g, int id) {
    if (g_hsz + 2 >= g_hcap) return;
    int i = ++g_hsz;
    while (i > 1 && f < g_heap[i >> 1].f) {
        g_heap[i] = g_heap[i >> 1];
        i >>= 1;
    }
    g_heap[i] = (HNode){f, g, id};
}
static inline HNode hpop(void) {
    HNode top = g_heap[1];
    HNode last = g_heap[g_hsz--];
    int i = 1;
    while ((i << 1) <= g_hsz) {
        int c = i << 1;
        if (c < g_hsz && g_heap[c + 1].f < g_heap[c].f) c++;
        if (last.f <= g_heap[c].f) break;
        g_heap[i] = g_heap[c];
        i = c;
    }
    g_heap[i] = last;
    return top;
}

/* Exact shortest path on tier 0 via A* */
static int route_tier0(int k, int *out_x0, int *out_y0, char *out_mv, int max_steps) {
    int u = cu[k], v = cv[k];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v];
    g_cur_gen++; g_hsz = 0;
    for (int dy = -PAD; dy <= PAD; dy++) {
        for (int dx = -PAD; dx <= PAD; dx++) {
            int x = ux + dx, y = uy + dy;
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            if (!cell_ok(k, 0, 0, x, y)) continue;
            int id = y * W + x;
            g_gen[id] = g_cur_gen; g_dist[id] = 0; g_par[id] = -1;
            int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
            hpush(h, 0, id);
        }
    }
    int goal = -1;
    while (g_hsz > 0) {
        HNode cur = hpop();
        int id = cur.id;
        if (cur.g > g_dist[id]) continue;
        if (cur.g > max_steps) break;
        int y = id / W, x = id - y * W;
        if (cheb(x, y, vx, vy) <= PAD) { goal = id; break; }
        for (int dir = 0; dir < 8; dir++) {
            int nx = x + DX[dir], ny = y + DY[dir];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            int nid = ny * W + nx;
            int ng = cur.g + 1;
            if (ng > max_steps) continue;
            if (g_gen[nid] == g_cur_gen && ng >= g_dist[nid]) continue;
            if (!cell_ok(k, 0, 0, nx, ny)) continue;
            g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id; g_dir[nid] = (uint8_t)dir;
            int h = cheb(nx, ny, vx, vy); if (h > PAD) h -= PAD; else h = 0;
            hpush(ng + h, ng, nid);
        }
    }
    if (goal < 0) return -1;
    int len = g_dist[goal], cur = goal;
    for (int i = len - 1; i >= 0; i--) { out_mv[i] = DCH[g_dir[cur]]; cur = g_par[cur]; }
    out_mv[len] = '\0';
    *out_y0 = cur / W; *out_x0 = cur - (*out_y0) * W;
    return len;
}

/* Exact minimum-steps (with bumps <= BMAX) A* on tier t >= 1!
   Cost = steps * 32 + bumps -> strictly positive per move -> GUARANTEED zero revisits!
   State id = ((b * 2 + z) * H + y) * W + x, where b in [0..BMAX]. */
static int route_tier_hi(int k, int t, int *out_z0, int *out_x0, int *out_y0, char *out_mv, int max_steps) {
    int u = cu[k], v = cv[k];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v];
    int WH = W * H, ZWH = 2 * WH;
    g_cur_gen++; g_hsz = 0;
    int cost_lim = max_steps * 32 + BMAX;
    for (int z = 0; z < 2; z++) {
        for (int dy = -PAD; dy <= PAD; dy++) {
            for (int dx = -PAD; dx <= PAD; dx++) {
                int x = ux + dx, y = uy + dy;
                if (x < 0 || x >= W || y < 0 || y >= H) continue;
                if (!cell_ok(k, t, z, x, y)) continue;
                int id = z * WH + y * W + x;
                g_gen[id] = g_cur_gen; g_dist[id] = 0; g_par[id] = -1; g_dir[id] = 255;
                int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(h * 32, 0, id);
            }
        }
    }
    int goal = -1;
    int pops = 0;
    while (g_hsz > 0) {
        HNode cur = hpop();
        int id = cur.id;
        if (cur.g > g_dist[id]) continue;
        if (cur.g > cost_lim) break;
        if (++pops > 2500000) break; /* safety cap per route */
        int b = id / ZWH;
        int rem = id - b * ZWH;
        int z = rem / WH;
        rem -= z * WH;
        int y = rem / W, x = rem - y * W;
        if (cheb(x, y, vx, vy) <= PAD) { goal = id; break; }
        /* In-layer moves (+32 cost, +1 step) */
        int ng_step = cur.g + 32;
        if (ng_step <= cost_lim) {
            for (int dir = 0; dir < 8; dir++) {
                int nx = x + DX[dir], ny = y + DY[dir];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                int nid = (b * 2 + z) * WH + ny * W + nx;
                if (g_gen[nid] == g_cur_gen && ng_step >= g_dist[nid]) continue;
                if (!cell_ok(k, t, z, nx, ny)) continue;
                g_gen[nid] = g_cur_gen; g_dist[nid] = ng_step; g_par[nid] = id; g_dir[nid] = (uint8_t)dir;
                int h = cheb(nx, ny, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(ng_step + h * 32, ng_step, nid);
            }
        }
        /* Bump move (+1 cost, +1 bump) - disallow back-to-back bump */
        if (b < BMAX && g_dir[id] < 8) {
            int nz = 1 - z;
            int nid = ((b + 1) * 2 + nz) * WH + y * W + x;
            int ng = cur.g + 1;
            if ((g_gen[nid] != g_cur_gen || ng < g_dist[nid]) && cell_ok(k, t, nz, x, y)) {
                g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id;
                g_dir[nid] = (nz == 1) ? 8 : 9;
                int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(ng + h * 32, ng, nid);
            }
        }
    }
    if (goal < 0) return -1;
    int cnt = 0, cur = goal;
    while (g_par[cur] != -1) { cnt++; cur = g_par[cur]; }
    int steps = 0, nb = 0;
    cur = goal;
    for (int i = cnt - 1; i >= 0; i--) {
        uint8_t d = g_dir[cur];
        if (d < 8) { out_mv[i] = DCH[d]; steps++; }
        else { out_mv[i] = (d == 8) ? 'U' : 'D'; nb++; }
        cur = g_par[cur];
    }
    out_mv[cnt] = '\0';
    if (steps > LMAX || nb > BMAX) return -1;
    /* Sanity check: verify no (z, x, y) revisit! (Impossible if same (z,x,y) wasn't revisited at higher b) */
    int b0 = cur / ZWH; (void)b0;
    int rem = cur - b0 * ZWH;
    *out_z0 = rem / WH;
    rem -= (*out_z0) * WH;
    *out_y0 = rem / W; *out_x0 = rem - (*out_y0) * W;
    /* Check no revisit of (z,x,y) */
    int cx = *out_x0, cy = *out_y0, cz = *out_z0;
    static uint32_t rev_mark[2 * MAX_H * MAX_W];
    static uint32_t rev_gen = 0;
    rev_gen++;
    rev_mark[(cz * H + cy) * W + cx] = rev_gen;
    for (int i = 0; i < cnt; i++) {
        cx += ch_dx(out_mv[i]); cy += ch_dy(out_mv[i]); cz += ch_dz(out_mv[i]);
        int key = (cz * H + cy) * W + cx;
        if (rev_mark[key] == rev_gen) return -1;
        rev_mark[key] = rev_gen;
    }
    return steps;
}

/* Soft-cost A* on tier t==1 to find which 1..3 tier-1 couplers block coupler k! */
static int find_blockers_tier1(int k, int *blockers, int max_b) {
    int u = cu[k], v = cv[k];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v];
    int WH = W * H;
    g_cur_gen++; g_hsz = 0;
    for (int z = 0; z < 2; z++) {
        for (int dy = -PAD; dy <= PAD; dy++) {
            for (int dx = -PAD; dx <= PAD; dx++) {
                int x = ux + dx, y = uy + dy;
                if (x < 0 || x >= W || y < 0 || y >= H) continue;
                int ow = padmap[y][x];
                if (ow >= 0 && ow != u && ow != v) {
                    int tq = tmax[ow];
                    if ((z == 0 && 1 <= tq) || (z == 1 && 1 < tq)) continue;
                }
                int hit = free_dil[1][z][y][x];
                int pen = hit > 0 ? 400 : 0;
                int id = z * WH + y * W + x;
                g_gen[id] = g_cur_gen; g_dist[id] = pen; g_par[id] = -1;
                int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(pen + h, pen, id);
            }
        }
    }
    int goal = -1;
    while (g_hsz > 0) {
        HNode cur = hpop();
        int id = cur.id;
        if (cur.g > g_dist[id]) continue;
        if (cur.g > 3500) break;
        int z = id / WH;
        int rem = id - z * WH;
        int y = rem / W, x = rem - y * W;
        if (cheb(x, y, vx, vy) <= PAD) { goal = id; break; }
        for (int dir = 0; dir < 8; dir++) {
            int nx = x + DX[dir], ny = y + DY[dir];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            int ow = padmap[ny][nx];
            if (ow >= 0 && ow != u && ow != v) {
                int tq = tmax[ow];
                if ((z == 0 && 1 <= tq) || (z == 1 && 1 < tq)) continue;
            }
            int zow = zonemap[ny][nx];
            int hit = (zow == u || zow == v) ? free_dil[1][z][ny][nx] : any_dil[1][z][ny][nx];
            int ng = cur.g + 1 + (hit > 0 ? 400 : 0);
            int nid = z * WH + ny * W + nx;
            if (g_gen[nid] != g_cur_gen || ng < g_dist[nid]) {
                g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id;
                int h = cheb(nx, ny, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(ng + h, ng, nid);
            }
        }
        /* Bump */
        int nz = 1 - z;
        int ow = padmap[y][x];
        int okp = 1;
        if (ow >= 0 && ow != u && ow != v) {
            int tq = tmax[ow];
            if ((nz == 0 && 1 <= tq) || (nz == 1 && 1 < tq)) okp = 0;
        }
        if (okp) {
            int zow = zonemap[y][x];
            int hit = (zow == u || zow == v) ? free_dil[1][nz][y][x] : any_dil[1][nz][y][x];
            int ng = cur.g + 15 + (hit > 0 ? 400 : 0);
            int nid = nz * WH + y * W + x;
            if (g_gen[nid] != g_cur_gen || ng < g_dist[nid]) {
                g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id;
                int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(ng + h, ng, nid);
            }
        }
    }
    if (goal < 0) return 0;
    static uint8_t hmark[2][MAX_H][MAX_W];
    int hx[4096], hy[4096], hz[4096], nh = 0;
    int cur = goal;
    while (cur != -1) {
        int z = cur / WH, rem = cur - z * WH, y = rem / W, x = rem - y * W;
        int zow = zonemap[y][x];
        int hit = (zow == u || zow == v) ? free_dil[1][z][y][x] : any_dil[1][z][y][x];
        if (hit > 0 && nh < 4096) {
            hx[nh] = x; hy[nh] = y; hz[nh] = z; nh++;
            hmark[z][y][x] = 1;
        }
        cur = g_par[cur];
    }
    int nb = 0;
    for (int j = 0; j < M && nb < max_b; j++) {
        if (j == k || R[j].tier != 1) continue;
        Route *rj = &R[j];
        int found = 0;
        for (int i = 0; i < rj->npts && !found; i++) {
            int x = rj->px[i], y = rj->py[i], z = rj->pz[i];
            for (int dy = -1; dy <= 1 && !found; dy++) {
                int ny = y + dy; if (ny < 0 || ny >= H) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = x + dx; if (nx < 0 || nx >= W) continue;
                    if (hmark[z][ny][nx]) { found = 1; break; }
                }
            }
        }
        if (found) blockers[nb++] = j;
    }
    for (int i = 0; i < nh; i++) hmark[hz[i]][hy[i]][hx[i]] = 0;
    return nb;
}

static void replace_route(int k, int new_t, int z0, int x0, int y0, const char *mv) {
    R[k].tier = new_t;
    R[k].z0 = z0; R[k].x0 = x0; R[k].y0 = y0;
    R[k].len = (int)strlen(mv);
    free(R[k].moves);
    R[k].moves = _strdup(mv);
    decode_route(k);
}

static void save_state(const char *path) {
    FILE *f = fopen(path, "w");
    for (int k = 0; k < M; k++)
        fprintf(f, "%d %d %d %d %s\n", R[k].tier, R[k].z0, R[k].x0, R[k].y0, R[k].moves);
    fclose(f);
}

static void calc_score(int *out_tiers, int *out_tsvs, int *out_len) {
    int mt = 0, tsv = 0, tot = 0;
    for (int k = 0; k < M; k++) {
        if (R[k].tier + 1 > mt) mt = R[k].tier + 1;
        tsv += 2 * R[k].tier;
        tot += R[k].steps;
    }
    *out_tiers = mt; *out_tsvs = tsv; *out_len = tot;
}

int main(int argc, char **argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    if (argc < 3) { printf("Usage: forge_stackwire_v2 <in.txt> <out.txt>\n"); return 1; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { printf("Cannot open %s\n", argv[1]); return 1; }
    fscanf(f, "%d %d %d %d %d %d %d %d %d", &W, &H, &N, &M, &PAD, &PITCH, &LMAX, &BMAX, &MAXT);
    for (int q = 0; q < N; q++) fscanf(f, "%d %d", &qx[q], &qy[q]);
    for (int k = 0; k < M; k++) fscanf(f, "%d %d", &cu[k], &cv[k]);
    char *buf = (char *)malloc(65536);
    for (int k = 0; k < M; k++) {
        fscanf(f, "%d %d %d %d %65535s", &R[k].tier, &R[k].z0, &R[k].x0, &R[k].y0, buf);
        R[k].len = (int)strlen(buf);
        R[k].moves = _strdup(buf);
        decode_route(k);
    }
    fclose(f);

    memset(padmap, -1, sizeof(padmap));
    memset(zonemap, -1, sizeof(zonemap));
    for (int q = 0; q < N; q++) {
        for (int dy = -PAD; dy <= PAD; dy++)
            for (int dx = -PAD; dx <= PAD; dx++)
                padmap[qy[q]+dy][qx[q]+dx] = (int16_t)q;
        for (int dy = -(PAD+1); dy <= PAD+1; dy++)
            for (int dx = -(PAD+1); dx <= PAD+1; dx++) {
                int nx = qx[q]+dx, ny = qy[q]+dy;
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) zonemap[ny][nx] = (int16_t)q;
            }
    }
    for (int k = 0; k < M; k++) grid_apply(k, +1);
    recompute_tmax();

    size_t max_st = (size_t)(BMAX + 1) * 2 * W * H;
    g_dist = (int32_t *)malloc(max_st * sizeof(int32_t));
    g_par  = (int32_t *)malloc(max_st * sizeof(int32_t));
    g_dir  = (uint8_t *)malloc(max_st * sizeof(uint8_t));
    g_gen  = (uint32_t *)calloc(max_st, sizeof(uint32_t));
    g_hcap = 4000000;
    g_heap = (HNode *)malloc((size_t)g_hcap * sizeof(HNode));

    int t0, tsv0, len0;
    calc_score(&t0, &tsv0, &len0);
    printf("Loaded W=%d H=%d N=%d M=%d | START tiers=%d tsvs=%d len=%d\n", W, H, N, M, t0, tsv0, len0);
    fflush(stdout);

    for (int round = 1; round <= 4; round++) {
        int shrunk = 0, dem1 = 0, rr1 = 0, dem0 = 0, swap21 = 0;
        /* Step A: Exact length minimization on ALL tiers (frees massive space AND crushes length!) */
        for (int k = 0; k < M; k++) {
            int t = R[k].tier;
            grid_apply(k, -1);
            int z0 = 0, x0 = 0, y0 = 0, ns = -1;
            if (t == 0) ns = route_tier0(k, &x0, &y0, buf, R[k].steps - 1);
            else        ns = route_tier_hi(k, t, &z0, &x0, &y0, buf, R[k].steps - 1);
            if (ns >= 0 && ns < R[k].steps) {
                replace_route(k, t, z0, x0, y0, buf);
                shrunk++;
            }
            grid_apply(k, +1);
        }
        /* Step B: Direct demotion: try tier 2 -> tier 1, and tier >= 1 -> tier 0 */
        for (int k = 0; k < M; k++) {
            if (R[k].tier == 0) continue;
            int old_t = R[k].tier;
            grid_apply(k, -1);
            int z0 = 0, x0 = 0, y0 = 0;
            if (route_tier0(k, &x0, &y0, buf, LMAX) >= 0) {
                replace_route(k, 0, 0, x0, y0, buf);
                grid_apply(k, +1); recompute_tmax(); dem0++; continue;
            }
            if (old_t >= 2 && route_tier_hi(k, 1, &z0, &x0, &y0, buf, LMAX) >= 0) {
                replace_route(k, 1, z0, x0, y0, buf);
                grid_apply(k, +1); recompute_tmax(); dem1++; continue;
            }
            grid_apply(k, +1);
        }
        /* Step C: Tier-1 Rip-Up-and-Reroute (demote tier 2 -> tier 1 by ripping up 1..3 blockers!) */
        for (int k = 0; k < M; k++) {
            if (R[k].tier < 2) continue;
            grid_apply(k, -1);
            int bl[8];
            int nb = find_blockers_tier1(k, bl, 4);
            if (nb >= 1 && nb <= 3) {
                int oz[4], ox[4], oy[4]; char *omv[4];
                for (int i = 0; i < nb; i++) {
                    int b = bl[i]; oz[i]=R[b].z0; ox[i]=R[b].x0; oy[i]=R[b].y0; omv[i]=_strdup(R[b].moves);
                    grid_apply(b, -1);
                }
                int z0, x0, y0;
                int ok = 0;
                if (route_tier_hi(k, 1, &z0, &x0, &y0, buf, LMAX) >= 0) {
                    int kt = R[k].tier, kz = R[k].z0, kx = R[k].x0, ky = R[k].y0;
                    char *kmv = _strdup(R[k].moves);
                    replace_route(k, 1, z0, x0, y0, buf);
                    grid_apply(k, +1);
                    int placed = 0;
                    for (int i = 0; i < nb; i++) {
                        int b = bl[i], bz, bx, by;
                        if (route_tier_hi(b, 1, &bz, &bx, &by, buf, LMAX) >= 0) {
                            replace_route(b, 1, bz, bx, by, buf);
                            grid_apply(b, +1); placed++;
                        } else break;
                    }
                    if (placed == nb) { ok = 1; recompute_tmax(); rr1++; }
                    else {
                        for (int i = 0; i < placed; i++) grid_apply(bl[i], -1);
                        grid_apply(k, -1);
                        replace_route(k, kt, kz, kx, ky, kmv);
                    }
                    free(kmv);
                }
                if (!ok) {
                    for (int i = 0; i < nb; i++) {
                        replace_route(bl[i], 1, oz[i], ox[i], oy[i], omv[i]);
                        grid_apply(bl[i], +1);
                    }
                    grid_apply(k, +1);
                }
                for (int i = 0; i < nb; i++) free(omv[i]);
            } else {
                grid_apply(k, +1);
            }
        }
        /* Step D: 2-for-1 Swap on Tier 0 (promote 1 long tier-0 coupler -> tier 1, demote 2 tier-1 couplers -> tier 0!) */
        if (round <= 2) {
            /* Only test tier-0 couplers with steps >= 40 (long blocking bridges!) */
            for (int b = 0; b < M; b++) {
                if (R[b].tier != 0 || R[b].steps < 35) continue;
                if (!promotion_safe(b, 1)) continue;
                int bz0 = R[b].z0, bx0 = R[b].x0, by0 = R[b].y0;
                char *bmv = _strdup(R[b].moves);
                grid_apply(b, -1);
                /* Check if at least 2 tier-1 couplers can route on tier 0! */
                int dem_k[2] = {-1, -1}, dem_x[2], dem_y[2];
                char *dem_mv[2] = {NULL, NULL};
                int old_t[2], old_z[2], old_x[2], old_y[2]; char *old_mv[2] = {NULL, NULL};
                int cnt = 0;
                for (int k = 0; k < M && cnt < 2; k++) {
                    if (R[k].tier < 1) continue;
                    /* Quick bounding box filter: coupler k must be somewhat near b */
                    int kx, ky;
                    if (route_tier0(k, &kx, &ky, buf, LMAX) >= 0) {
                        dem_k[cnt] = k; dem_x[cnt] = kx; dem_y[cnt] = ky; dem_mv[cnt] = _strdup(buf);
                        old_t[cnt] = R[k].tier; old_z[cnt] = R[k].z0; old_x[cnt] = R[k].x0; old_y[cnt] = R[k].y0;
                        old_mv[cnt] = _strdup(R[k].moves);
                        grid_apply(k, -1);
                        replace_route(k, 0, 0, kx, ky, buf);
                        grid_apply(k, +1);
                        cnt++;
                    }
                }
                int committed = 0;
                if (cnt == 2) {
                    int nz, nx, ny;
                    if (route_tier_hi(b, 1, &nz, &nx, &ny, buf, LMAX) >= 0) {
                        replace_route(b, 1, nz, nx, ny, buf);
                        grid_apply(b, +1);
                        recompute_tmax();
                        swap21++; committed = 1;
                    }
                }
                if (!committed) {
                    for (int i = cnt - 1; i >= 0; i--) {
                        int k = dem_k[i];
                        grid_apply(k, -1);
                        replace_route(k, old_t[i], old_z[i], old_x[i], old_y[i], old_mv[i]);
                        grid_apply(k, +1);
                    }
                    replace_route(b, 0, bz0, bx0, by0, bmv);
                    grid_apply(b, +1);
                }
                for (int i = 0; i < cnt; i++) { free(dem_mv[i]); free(old_mv[i]); }
                free(bmv);
            }
        }
        int ct, ctsv, clen;
        calc_score(&ct, &ctsv, &clen);
        printf("Round %d: shrunk=%d dem0=%d dem1=%d rr1=%d swap21=%d | tiers=%d tsvs=%d (saved %d!) len=%d (saved %d!)\n",
               round, shrunk, dem0, dem1, rr1, swap21, ct, ctsv, tsv0 - ctsv, clen, len0 - clen);
        fflush(stdout);
        save_state(argv[2]);
        if (shrunk == 0 && dem0 == 0 && dem1 == 0 && rr1 == 0 && swap21 == 0) break;
    }
    free(buf);
    return 0;
}
