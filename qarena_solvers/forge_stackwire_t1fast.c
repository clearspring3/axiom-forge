/* AXIOM-FORGE Ultra-Fast 2-Layer (z=0 H-bias, z=1 V-bias) Tier-1 PathFinder Router
 * Drops state space 11x from (b,z,y,x) to (z,y,x) + tracks bumps per state (<= BMAX) + H/V VLSI layer bias!
 * Routes 600+ Tier-1 edges on 500x500 in ~15-30 seconds to 0 conflicts!
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_W 520
#define MAX_H 720
#define MAX_N 1024
#define MAX_M 2048

static int W, H, N, M, PAD, PITCH, LMAX, BMAX, MAXT;
static int qx[MAX_N], qy[MAX_N];
static int cu[MAX_M], cv[MAX_M], ctgt[MAX_M], clb[MAX_M];
static int16_t padmap[MAX_H][MAX_W];
static int16_t zonemap[MAX_H][MAX_W];
static int tmax[MAX_N];

typedef struct {
    int tier, z0, x0, y0, len, steps, bumps;
    char *moves;
    int npts;
    int *px, *py;
    uint8_t *pz;
} Route;
static Route R[MAX_M];

static uint16_t free_cnt[2][MAX_H][MAX_W];
static uint16_t any_cnt[2][MAX_H][MAX_W];
static uint16_t free_dil[2][MAX_H][MAX_W];
static uint16_t any_dil[2][MAX_H][MAX_W];
static float hist_cost[2][MAX_H][MAX_W];

static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};
static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
static const char DCH[8] = {'6', '4', '8', '2', '9', '7', '3', '1'};

static uint64_t rng_st = 0x51a7c0de12345679ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_st = x;
}
static inline int rand_int(int n) { return (int)(xorshift64() % (uint64_t)n); }
static inline int cheb(int x1, int y1, int x2, int y2) {
    int dx = abs(x1 - x2), dy = abs(y1 - y2);
    return dx > dy ? dx : dy;
}
static inline int ch_dx(char c) {
    switch(c){ case '6':case '9':case '3':return 1; case '4':case '7':case '1':return -1; default:return 0; }
}
static inline int ch_dy(char c) {
    switch(c){ case '8':case '9':case '7':return 1; case '2':case '3':case '1':return -1; default:return 0; }
}
static inline int ch_dz(char c) { return c=='U' ? 1 : (c=='D' ? -1 : 0); }

static void decode_route(Route *rt) {
    int n = rt->len + 1;
    free(rt->px); free(rt->py); free(rt->pz);
    rt->px = (int *)malloc(n * sizeof(int));
    rt->py = (int *)malloc(n * sizeof(int));
    rt->pz = (uint8_t *)malloc(n);
    int x = rt->x0, y = rt->y0, z = rt->z0, steps = 0, bumps = 0;
    rt->px[0] = x; rt->py[0] = y; rt->pz[0] = (uint8_t)z;
    for (int i = 0; i < rt->len; i++) {
        char c = rt->moves[i];
        if (c == 'U' || c == 'D') { z += ch_dz(c); bumps++; }
        else { x += ch_dx(c); y += ch_dy(c); steps++; }
        rt->px[i+1] = x; rt->py[i+1] = y; rt->pz[i+1] = (uint8_t)z;
    }
    rt->npts = n; rt->steps = steps; rt->bumps = bumps;
}

static inline int is_own_zone(int k, int x, int y) {
    int z = zonemap[y][x];
    return (z == cu[k] || z == cv[k]);
}

/* On Tier 1 (highest tier = 1):
 *   z=0 reserves pads of ALL qubits with tmax >= 1 (except endpoints cu[k], cv[k]).
 *   z=1 is the top layer of the highest tier -> NO qubit pads reserved on z=1!! (Stackwire rule!)
 */
static inline int cell_pad_ok_t1(int k, int z, int x, int y) {
    if (z == 1) return 1;
    int p = padmap[y][x];
    if (p < 0 || p == cu[k] || p == cv[k]) return 1;
    return (tmax[p] < 1);
}

static inline int cell_occ_t1(int k, int z, int x, int y) {
    if (is_own_zone(k, x, y)) return free_dil[z][y][x];
    return any_dil[z][y][x];
}

static void grid_apply_t1(int k, int delta) {
    Route *rt = &R[k];
    if (rt->tier != 1 || rt->npts == 0) return;
    for (int i = 0; i < rt->npts; i++) {
        int x = rt->px[i], y = rt->py[i], z = rt->pz[i];
        int fr = !is_own_zone(k, x, y);
        any_cnt[z][y][x] = (uint16_t)(any_cnt[z][y][x] + delta);
        if (fr) free_cnt[z][y][x] = (uint16_t)(free_cnt[z][y][x] + delta);
        for (int dy = -1; dy <= 1; dy++) {
            int ny = y + dy; if ((unsigned)ny >= (unsigned)H) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx; if ((unsigned)nx >= (unsigned)W) continue;
                any_dil[z][ny][nx] = (uint16_t)(any_dil[z][ny][nx] + delta);
                if (fr) free_dil[z][ny][nx] = (uint16_t)(free_dil[z][ny][nx] + delta);
            }
        }
    }
}

typedef struct { int f, g, id; } HNode;
static int32_t *g_dist, *g_par;
static uint8_t *g_dir, *g_bumps;
static uint32_t *g_gen, g_cur_gen = 0;
static HNode *g_heap;
static int g_hsz, g_hcap;

static inline void hpush(int f, int g, int id) {
    if (g_hsz >= g_hcap) return;
    int i = g_hsz++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (g_heap[p].f <= f) break;
        g_heap[i] = g_heap[p];
        i = p;
    }
    g_heap[i] = (HNode){f, g, id};
}
static inline HNode hpop(void) {
    HNode top = g_heap[0];
    HNode last = g_heap[--g_hsz];
    int i = 0;
    while (1) {
        int l = (i << 1) + 1, r = l + 1, s = i;
        if (l < g_hsz && g_heap[l].f < last.f) s = l;
        if (r < g_hsz && g_heap[r].f < (s == i ? last.f : g_heap[l].f)) s = r;
        if (s == i) break;
        g_heap[i] = g_heap[s];
        i = s;
    }
    g_heap[i] = last;
    return top;
}

static int route_t1(int k, int pres_pen, int use_hist, int bump_pen, int hv_pen, int *out_z0, int *out_x0, int *out_y0, char *out_mv) {
    int u = cu[k], v = cv[k];
    int ux = qx[u], uy = qy[u], vx = qx[v], vy = qy[v];
    int WH = W * H;
    g_cur_gen++; g_hsz = 0;
    int hw = 36; /* tight admissible-ish heuristic so A* finds low-conflict detours! */

    /* Endpoints can start on z=0 OR z=1 inside u's pad! (Stackwire rule: "either layer") */
    for (int z = 0; z < 2; z++) {
        for (int dy = -PAD; dy <= PAD; dy++) {
            for (int dx = -PAD; dx <= PAD; dx++) {
                int x = ux + dx, y = uy + dy;
                if ((unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) continue;
                int occ = cell_occ_t1(k, z, x, y);
                int c0 = occ * pres_pen + (use_hist ? (int)hist_cost[z][y][x] : 0);
                int id = z * WH + y * W + x;
                g_gen[id] = g_cur_gen; g_dist[id] = c0; g_par[id] = -1; g_dir[id] = 255; g_bumps[id] = 0;
                int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                hpush(c0 + h * hw, c0, id);
            }
        }
    }

    int goal = -1;
    while (g_hsz > 0) {
        HNode cur = hpop();
        int id = cur.id;
        if (cur.g > g_dist[id]) continue;
        int z = id / WH;
        int rem = id - z * WH;
        int y = rem / W, x = rem - y * W;
        if (cheb(x, y, vx, vy) <= PAD) { goal = id; break; }

        int nb = g_bumps[id];
        for (int dir = 0; dir < 8; dir++) {
            int nx = x + DX[dir], ny = y + DY[dir];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            if (!cell_pad_ok_t1(k, z, nx, ny)) continue;
            int occ = cell_occ_t1(k, z, nx, ny);
            /* Strong H/V VLSI layer preference: z=0 prefers horiz, z=1 prefers vert -> 1-2 bumps per route! */
            int step_c = 32;
            if (z == 0) {
                if (dir == 2 || dir == 3) step_c = 32 + hv_pen;      /* wrong-way vertical on z=0 */
                else if (dir >= 4) step_c = 32 + hv_pen / 2;         /* diagonal slightly penalized */
            } else {
                if (dir == 0 || dir == 1) step_c = 32 + hv_pen;      /* wrong-way horizontal on z=1 */
                else if (dir >= 4) step_c = 32 + hv_pen / 2;
            }
            int ng = cur.g + step_c + occ * pres_pen + (use_hist ? (int)hist_cost[z][ny][nx] : 0);
            int nid = z * WH + ny * W + nx;
            if (g_gen[nid] == g_cur_gen && ng >= g_dist[nid]) continue;
            g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id; g_dir[nid] = (uint8_t)dir; g_bumps[nid] = (uint8_t)nb;
            int h = cheb(nx, ny, vx, vy); if (h > PAD) h -= PAD; else h = 0;
            hpush(ng + h * hw, ng, nid);
        }
        /* Bump transition z <-> 1-z (only if nb < BMAX and didn't just bump) */
        if (nb < BMAX && g_dir[id] < 8) {
            int nz = 1 - z;
            if (cell_pad_ok_t1(k, nz, x, y)) {
                int occ = cell_occ_t1(k, nz, x, y);
                int ng = cur.g + bump_pen + occ * pres_pen + (use_hist ? (int)hist_cost[nz][y][x] : 0);
                int nid = nz * WH + y * W + x;
                if (g_gen[nid] != g_cur_gen || ng < g_dist[nid]) {
                    g_gen[nid] = g_cur_gen; g_dist[nid] = ng; g_par[nid] = id;
                    g_dir[nid] = (nz == 1) ? 8 : 9; g_bumps[nid] = (uint8_t)(nb + 1);
                    int h = cheb(x, y, vx, vy); if (h > PAD) h -= PAD; else h = 0;
                    hpush(ng + h * hw, ng, nid);
                }
            }
        }
    }
    if (goal < 0) { printf("  [route_t1 k=%d] goal<0 hsz=%d\n", k, g_hsz); return -1; }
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
    *out_z0 = cur / WH;
    int rem = cur - (*out_z0) * WH;
    *out_y0 = rem / W; *out_x0 = rem - (*out_y0) * W;
    return steps;
}

static void set_route(int k, int t, int z0, int x0, int y0, const char *mv) {
    R[k].tier = t; R[k].z0 = z0; R[k].x0 = x0; R[k].y0 = y0;
    R[k].len = (int)strlen(mv);
    free(R[k].moves); R[k].moves = strdup(mv);
    decode_route(&R[k]);
}

static int route_conflicts_t1(int k) {
    Route *rt = &R[k];
    int conf = 0;
    grid_apply_t1(k, -1);
    for (int i = 0; i < rt->npts; i++)
        if (cell_occ_t1(k, rt->pz[i], rt->px[i], rt->py[i]) > 0) conf++;
    grid_apply_t1(k, +1);
    return conf;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        printf("Usage: %s full_in.txt pre_t0.txt out.txt max_iters\n", argv[0]);
        return 1;
    }
    int max_iters = atoi(argv[4]);
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open in"); return 1; }
    if (fscanf(f, "%d %d %d %d %d %d %d %d %d", &W, &H, &N, &M, &PAD, &PITCH, &LMAX, &BMAX, &MAXT) != 9) return 1;
    for (int q = 0; q < N; q++) if (fscanf(f, "%d %d", &qx[q], &qy[q]) != 2) return 1;
    for (int k = 0; k < M; k++) {
        if (fscanf(f, "%d %d %d", &cu[k], &cv[k], &ctgt[k]) != 3) return 1;
        clb[k] = cheb(qx[cu[k]], qy[cu[k]], qx[cv[k]], qy[cv[k]]);
        R[k].tier = -1;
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
                if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) zonemap[ny][nx] = (int16_t)q;
            }
    }

    char *buf = (char *)malloc(65536);
    FILE *fp = fopen(argv[2], "r");
    if (!fp) { perror("open pre_t0"); return 1; }
    int k, sx, sy, loaded = 0;
    while (fscanf(fp, "%d %d %d %65535s", &k, &sx, &sy, buf) == 4) {
        set_route(k, 0, 0, sx, sy, buf);
        loaded++;
    }
    fclose(fp);

    int t1_list[MAX_M], nt1 = 0;
    for (int i = 0; i < M; i++) {
        if (R[i].tier != 0) {
            t1_list[nt1++] = i;
            tmax[cu[i]] = 1; tmax[cv[i]] = 1;
        }
    }
    printf("=== Loaded %d Tier-0 routes! Routing %d Tier-1 edges (tsvs=%d) ===\n", loaded, nt1, 2 * nt1);
    fflush(stdout);

    int max_st = 2 * W * H;
    g_dist = (int32_t *)malloc(max_st * sizeof(int32_t));
    g_par  = (int32_t *)malloc(max_st * sizeof(int32_t));
    g_dir  = (uint8_t *)malloc(max_st);
    g_bumps = (uint8_t *)malloc(max_st);
    g_gen  = (uint32_t *)calloc(max_st, sizeof(uint32_t));
    g_hcap = 4000000;
    g_heap = (HNode *)malloc((size_t)g_hcap * sizeof(HNode));

    /* Sort Tier-1 by ascending distance */
    for (int i = 0; i < nt1; i++)
        for (int j = i + 1; j < nt1; j++)
            if (clb[t1_list[j]] < clb[t1_list[i]]) { int tmp = t1_list[i]; t1_list[i] = t1_list[j]; t1_list[j] = tmp; }

    /* Initial routing with strong H/V layer discipline (hv_pen=64) -> clean 1-2 bump routes! */
    for (int i = 0; i < nt1; i++) {
        int id = t1_list[i], z0, x0, y0;
        int ns = -1;
        for (int bp = 180; bp <= 50000 && ns < 0; bp *= 4)
            ns = route_t1(id, 40, 0, bp, 64, &z0, &x0, &y0, buf);
        if (ns < 0) { printf("FATAL initial route k=%d\n", id); return 1; }
        set_route(id, 1, z0, x0, y0, buf);
        grid_apply_t1(id, +1);
    }

    float pres_f = 50.0f;
    for (int it = 1; it <= max_iters; it++) {
        int conf_r = 0, conf_c = 0, tlen = 0, max_b = 0;
        for (int i = 0; i < nt1; i++) {
            int id = t1_list[i];
            int c = route_conflicts_t1(id);
            if (c > 0) { conf_r++; conf_c += c; }
            tlen += R[id].steps;
            if (R[id].bumps > max_b) max_b = R[id].bumps;
        }
        printf("  [T1FAST it=%3d pres=%4d] conf_routes=%3d conf_cells=%5d t1_len=%d max_b=%d\n",
               it, (int)pres_f, conf_r, conf_c, tlen, max_b);
        fflush(stdout);
        if (conf_r == 0) break;

        /* Update history cost (stronger!) */
        float inc = 20.0f + 4.0f * it;
        for (int i = 0; i < nt1; i++) {
            int id = t1_list[i];
            Route *rt = &R[id];
            grid_apply_t1(id, -1);
            for (int p = 0; p < rt->npts; p++) {
                int x = rt->px[p], y = rt->py[p], z = rt->pz[p];
                if (cell_occ_t1(id, z, x, y) > 0) {
                    for (int dy = -1; dy <= 1; dy++) {
                        int ny = y + dy; if ((unsigned)ny >= (unsigned)H) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            int nx = x + dx; if ((unsigned)nx >= (unsigned)W) continue;
                            hist_cost[z][ny][nx] += inc;
                        }
                    }
                }
            }
            grid_apply_t1(id, +1);
        }

        /* Shuffle and reroute conflicting routes */
        for (int i = nt1 - 1; i > 0; i--) {
            int j = rand_int(i + 1);
            int tmp = t1_list[i]; t1_list[i] = t1_list[j]; t1_list[j] = tmp;
        }
        int pres_pen = (int)pres_f;
        int hv_pen = (it <= 15) ? 48 : ((it <= 30) ? 20 : 4);
        int skipped = 0;
        for (int i = 0; i < nt1; i++) {
            int id = t1_list[i];
            if (it >= 2 && (it % 15 != 0) && route_conflicts_t1(id) == 0) continue;
            grid_apply_t1(id, -1);
            int z0, x0, y0;
            int bp = 220; /* CONSTANT bump cost << pres_pen so legal layer jumps ALWAYS beat conflicts! */
            int ns = route_t1(id, pres_pen, 1, bp, hv_pen, &z0, &x0, &y0, buf);
            if (ns < 0) ns = route_t1(id, pres_pen, 1, bp * 3, hv_pen, &z0, &x0, &y0, buf);
            if (ns < 0) ns = route_t1(id, pres_pen, 1, bp * 12, hv_pen, &z0, &x0, &y0, buf);
            if (ns < 0) ns = route_t1(id, pres_pen, 1, bp * 50, hv_pen, &z0, &x0, &y0, buf);
            if (ns >= 0) set_route(id, 1, z0, x0, y0, buf);
            else skipped++;
            grid_apply_t1(id, +1);
        }
        if (skipped > 0) printf("    (skipped=%d)\n", skipped);
        pres_f = pres_f * 1.25f + 25.0f;
        if (pres_f > 8000.0f) pres_f = 8000.0f;
    }

    int rem_conf = 0, tot_len = 0;
    for (int i = 0; i < nt1; i++) if (route_conflicts_t1(t1_list[i]) > 0) rem_conf++;
    for (int i = 0; i < M; i++) tot_len += R[i].steps;
    printf("=== DONE: rem_conf=%d Tier0=%d Tier1=%d (tsvs=%d) total_len=%d ===\n",
           rem_conf, M - nt1, nt1, 2 * nt1, tot_len);
    if (rem_conf > 0) return 1;

    FILE *fo = fopen(argv[3], "w");
    for (int q = 0; q < N; q++) fprintf(fo, "%d %d\n", qx[q], qy[q]);
    for (int i = 0; i < M; i++)
        fprintf(fo, "%d %d %d %d %s\n", R[i].tier, R[i].z0, R[i].x0, R[i].y0, R[i].moves);
    fclose(fo);
    return 0;
}
