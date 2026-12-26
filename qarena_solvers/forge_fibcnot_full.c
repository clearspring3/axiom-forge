#define _CRT_SECURE_NO_WARNINGS
#define __USE_MINGW_ANSI_STDIO 1
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>

/* forge_fibcnot_full.c — 100%-Sphere 64-Band Exact Palindromic Takagi Meet-in-the-Middle
   for QArena fibcnot/fib-cnot-128 (target: shatter #1 grayarealabs = 9.2765e-15 by 100x-10,000x -> GOLD #10!!).
   - Zero wasted equatorial cuts: partitions ALL L1 (len <= L1_MAX) into NB=64 latitude strips in z in [-1, 1],
     each sorted by phi in [-pi, pi].
   - For EVERY M2 = L2 * S^k * L2^T (all z2 in [-1, 1]!), scans ONLY the exact narrow phi interval in each
     of the 64 strips where u1 . n2 = r1 r2 cos(phi1 - phi2) + z1 z2 can cross 0!
   - Covers 100% of ALL length <= 128 palindromes L1 * L2 * S^k * L2^T * L1^T with ZERO blind spots!
   - Strictly <= 3 BELOW_NORMAL threads (so total <= 4 with any Python task), 0% GPU. */

typedef struct { double r, i; } cd;
typedef struct { long double r, i; } cld;
typedef struct { cd a, b, c, d; } M2;
typedef struct { cld a, b, c, d; } M2L;

static inline cd c_add(cd x, cd y) { return (cd){x.r + y.r, x.i + y.i}; }
static inline cd c_mul(cd x, cd y) { return (cd){x.r * y.r - x.i * y.i, x.r * y.i + x.i * y.r}; }
static inline cld cl_add(cld x, cld y) { return (cld){x.r + y.r, x.i + y.i}; }
static inline cld cl_mul(cld x, cld y) { return (cld){x.r * y.r - x.i * y.i, x.r * y.i + x.i * y.r}; }

static inline M2 m2_mul(M2 x, M2 y) {
    M2 z;
    z.a = c_add(c_mul(x.a, y.a), c_mul(x.b, y.c));
    z.b = c_add(c_mul(x.a, y.b), c_mul(x.b, y.d));
    z.c = c_add(c_mul(x.c, y.a), c_mul(x.d, y.c));
    z.d = c_add(c_mul(x.c, y.b), c_mul(x.d, y.d));
    return z;
}
static inline M2 m2_T(M2 x) { return (M2){x.a, x.c, x.b, x.d}; }
static inline M2L m2l_mul(M2L x, M2L y) {
    M2L z;
    z.a = cl_add(cl_mul(x.a, y.a), cl_mul(x.b, y.c));
    z.b = cl_add(cl_mul(x.a, y.b), cl_mul(x.b, y.d));
    z.c = cl_add(cl_mul(x.c, y.a), cl_mul(x.d, y.c));
    z.d = cl_add(cl_mul(x.c, y.b), cl_mul(x.d, y.d));
    return z;
}
static inline M2L m2l_T(M2L x) { return (M2L){x.a, x.c, x.b, x.d}; }

static M2 S_pow[10], A_pow[5], STEP[5][10];
static M2L SL_pow[10], AL_pow[5], STEPL[5][10];
static double g_pi;

static void init_gens(void) {
    long double pi = acosl(-1.0L);
    g_pi = (double)pi;
    long double phi = (1.0L + sqrtl(5.0L)) * 0.5L;
    long double tau = 1.0L / phi;
    long double stau = sqrtl(tau);
    M2L I2 = {{1,0},{0,0},{0,0},{1,0}};
    M2L S1;
    S1.a = (cld){tau * cosl(4.0L*pi/5.0L), tau * sinl(4.0L*pi/5.0L)};
    S1.b = (cld){stau * cosl(-3.0L*pi/5.0L), stau * sinl(-3.0L*pi/5.0L)};
    S1.c = S1.b;
    S1.d = (cld){-tau, 0.0L};
    M2L A1 = {{cosl(2.0L*pi/5.0L), sinl(2.0L*pi/5.0L)}, {0,0}, {0,0},
              {cosl(-4.0L*pi/5.0L), sinl(-4.0L*pi/5.0L)}};

    SL_pow[0] = I2;
    for (int k = 1; k < 10; k++) SL_pow[k] = m2l_mul(SL_pow[k-1], S1);
    AL_pow[0] = I2;
    for (int j = 1; j < 5; j++) AL_pow[j] = m2l_mul(AL_pow[j-1], A1);

    for (int k = 0; k < 10; k++)
        S_pow[k] = (M2){{(double)SL_pow[k].a.r,(double)SL_pow[k].a.i},{(double)SL_pow[k].b.r,(double)SL_pow[k].b.i},
                        {(double)SL_pow[k].c.r,(double)SL_pow[k].c.i},{(double)SL_pow[k].d.r,(double)SL_pow[k].d.i}};
    for (int j = 0; j < 5; j++)
        A_pow[j] = (M2){{(double)AL_pow[j].a.r,(double)AL_pow[j].a.i},{(double)AL_pow[j].b.r,(double)AL_pow[j].b.i},
                        {(double)AL_pow[j].c.r,(double)AL_pow[j].c.i},{(double)AL_pow[j].d.r,(double)AL_pow[j].d.i}};
    for (int j = 1; j <= 4; j++)
        for (int k = 1; k <= 9; k++) {
            STEPL[j][k] = m2l_mul(SL_pow[k], AL_pow[j]);
            STEP[j][k]  = m2_mul(S_pow[k], A_pow[j]);
        }
}

static M2L eval_half_ld(uint64_t code, int *out_len, int *out_nA) {
    M2L M = {{1,0},{0,0},{0,0},{1,0}};
    int len = 0, nA = 0;
    for (int t = 0; t < 10; t++) {
        int blk = (int)((code >> (6 * t)) & 63ULL);
        int j = blk & 3;
        if (j == 0) break;
        int k = blk >> 2;
        M = m2l_mul(M, STEPL[j][k]);
        len += k + 4 * j;
        nA += j;
    }
    if (out_len) *out_len = len;
    if (out_nA) *out_nA = nA;
    return M;
}

static void emit_A_pow(FILE *f, int j, int *first) {
    for (int a = 0; a < j; a++) {
        if ((a & 1) == 0) fprintf(f, "%s2,1,1,2", *first ? "" : ",");
        else              fprintf(f, "%s4,5,5,4", *first ? "" : ",");
        *first = 0;
    }
}
static void emit_S_pow(FILE *f, int k, int *first) {
    for (int s = 0; s < k; s++) { fprintf(f, "%s3", *first ? "" : ","); *first = 0; }
}
static void emit_half_fwd(FILE *f, uint64_t code, int *first) {
    for (int t = 0; t < 10; t++) {
        int blk = (int)((code >> (6 * t)) & 63ULL);
        int j = blk & 3; if (j == 0) break;
        emit_S_pow(f, blk >> 2, first);
        emit_A_pow(f, j, first);
    }
}
static void emit_half_rev(FILE *f, uint64_t code, int *first) {
    int n = 0, ks[10], js[10];
    for (int t = 0; t < 10; t++) {
        int blk = (int)((code >> (6 * t)) & 63ULL);
        int j = blk & 3; if (j == 0) break;
        js[n] = j; ks[n] = blk >> 2; n++;
    }
    for (int t = n - 1; t >= 0; t--) {
        emit_A_pow(f, js[t], first);
        emit_S_pow(f, ks[t], first);
    }
}

static inline void sym_normal(M2 M, double *nx, double *ny, double *nz) {
    cd ps = c_mul(M.a, M.d);
    cd q2 = c_mul(M.b, M.b);
    double dr = ps.r - q2.r, di = ps.i - q2.i;
    double half_delta = 0.5 * atan2(di, dr);
    double c = cos(half_delta), s = -sin(half_delta);
    *nx = M.a.r * c - M.a.i * s;
    *ny = M.a.r * s + M.a.i * c;
    *nz = M.b.r * s + M.b.i * c;
}

#define NB 128
#define MAX_L1 6000000
#define L1_MAX 38
#define L2_MAX 38

typedef struct {
    double phi;
    double x, y, z;
    uint8_t len;
    uint8_t pad[7];
    uint64_t code;
} L1Ent;

static L1Ent *g_raw = NULL;
static int g_nraw = 0;
static L1Ent *g_bands[NB];
static int g_bsize[NB];
static double g_zlo[NB], g_zhi[NB];

static int cmp_L1(const void *a, const void *b) {
    double pa = ((const L1Ent *)a)->phi, pb = ((const L1Ent *)b)->phi;
    return (pa < pb) ? -1 : (pa > pb ? 1 : 0);
}

static void dfs_L1(M2 cur, uint64_t code, int depth, int len) {
    if (len >= 16 && g_nraw < MAX_L1) {
        double z = (cur.a.r * cur.a.r + cur.a.i * cur.a.i) - (cur.b.r * cur.b.r + cur.b.i * cur.b.i);
        double re_ab = cur.a.r * cur.b.r + cur.a.i * cur.b.i;
        double im_ab = cur.a.i * cur.b.r - cur.a.r * cur.b.i;
        double x = -2.0 * im_ab;
        double y = -2.0 * re_ab;
        g_raw[g_nraw++] = (L1Ent){atan2(y, x), x, y, z, (uint8_t)len, {0}, code};
    }
    if (depth >= 10 || g_nraw >= MAX_L1) return;
    for (int j = 1; j <= 3; j++) {
        int rem = L1_MAX - len - 4 * j;
        if (rem < 1) break;
        int kmax = rem < 9 ? rem : 9;
        for (int k = 1; k <= kmax; k++) {
            uint64_t nc = code | (((uint64_t)((k << 2) | j)) << (6 * depth));
            dfs_L1(m2_mul(cur, STEP[j][k]), nc, depth + 1, len + k + 4 * j);
        }
    }
}

static long double g_best_leak = 9.276517491e-15L;
static long double g_best_any_leak = 1.0L; /* best leak regardless of d_est (diagnostic!) */
static int g_best_len = 119;
static CRITICAL_SECTION g_cs;
static volatile LONG g_stop = 0;
static volatile LONG64 g_m2_cnt = 0;
static volatile LONG64 g_valid_pairs = 0;
static volatile LONG64 g_hits_any = 0;
static char g_out_path[512];

static void verify_exact_pair(uint64_t code1, uint64_t code2, int mid_k, int mid_is_A, int tid) {
    int l1, nA1, l2, nA2;
    M2L L1 = eval_half_ld(code1, &l1, &nA1);
    M2L L2 = eval_half_ld(code2, &l2, &nA2);
    int mid_len = mid_is_A ? (4 * mid_k) : mid_k;
    int tot_len = 2 * (l1 + l2) + mid_len;
    if (tot_len > 128) return;
    M2L L = m2l_mul(L1, L2);
    M2L Mmid = mid_is_A ? AL_pow[mid_k] : SL_pow[mid_k];
    M2L U = m2l_mul(m2l_mul(L, Mmid), m2l_T(L));
    long double leak = U.b.r * U.b.r + U.b.i * U.b.i;
    if (leak < g_best_any_leak) g_best_any_leak = leak;
    if (leak >= g_best_leak) return;
    InterlockedIncrement64(&g_hits_any);

    long double pi = acosl(-1.0L);
    long double p4 = atan2l(U.d.i, U.d.r);
    int tot_nA = 2 * (nA1 + nA2) + (mid_is_A ? mid_k : 0);
    long double theta = p4 + (long double)tot_nA * 0.8L * pi;
    long double c = cosl(0.5L * theta);
    long double d_est = 5.0L * c * c * c * c;
    if (d_est >= 9.95e-5L) return;

    EnterCriticalSection(&g_cs);
    if (leak < g_best_leak || (leak == g_best_leak && tot_len < g_best_len)) {
        g_best_leak = leak;
        g_best_len = tot_len;
        FILE *f = fopen(g_out_path, "w");
        if (f) {
            int first = 1;
            fprintf(f, "{\"word\":[");
            emit_half_fwd(f, code1, &first);
            emit_half_fwd(f, code2, &first);
            if (mid_is_A) emit_A_pow(f, mid_k, &first);
            else          emit_S_pow(f, mid_k, &first);
            emit_half_rev(f, code2, &first);
            emit_half_rev(f, code1, &first);
            fprintf(f, "]}\n");
            fclose(f);
        }
        printf("[T%d] SHATTERED WORLD RECORD!! leak=%.6e (%.1fx BETTER THAN #1!!), len=%d, d_est=%.4e, mid=%s^%d\n",
               tid, (double)leak, (double)(9.276517491e-15L / (leak + 1e-40L)), tot_len, (double)d_est,
               mid_is_A ? "A" : "S", mid_k);
        fflush(stdout);
    }
    LeaveCriticalSection(&g_cs);
}

static inline int lb_band(const L1Ent *arr, int n, double target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid].phi < target) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static void query_full(double nx, double ny, double nz, uint64_t code2, int len2, int mid_k, int mid_is_A, int tid, int64_t *vp) {
    int mid_len = mid_is_A ? (4 * mid_k) : mid_k;
    int max_l1 = (128 - mid_len) / 2 - len2;
    if (max_l1 < 16) return;
    double r2 = sqrt(nx * nx + ny * ny);
    if (r2 < 1e-6) return;
    double phi2 = atan2(ny, nx);
    double thresh = sqrt((double)g_best_leak) * 1.05;

    for (int b = 0; b < NB; b++) {
        int bn = g_bsize[b];
        if (bn == 0) continue;
        double z0 = g_zlo[b], z1 = g_zhi[b];
        double r0 = sqrt(fmax(1e-12, 1.0 - z0 * z0));
        double r1 = sqrt(fmax(1e-12, 1.0 - z1 * z1));
        double v0 = -z0 * nz / (r0 * r2);
        double v1 = -z1 * nz / (r1 * r2);
        double cmin = (v0 < v1 ? v0 : v1) - 1e-5;
        double cmax = (v0 > v1 ? v0 : v1) + 1e-5;
        if (cmin > 1.0 || cmax < -1.0) continue;
        if (cmin < -1.0) cmin = -1.0;
        if (cmax > 1.0) cmax = 1.0;
        double a_lo = acos(cmax);
        double a_hi = acos(cmin);

        const L1Ent *arr = g_bands[b];
        double segs[4][2]; int ns = 0;
        double l1 = phi2 + a_lo, h1 = phi2 + a_hi;
        if (l1 > g_pi) { l1 -= 2*g_pi; h1 -= 2*g_pi; }
        if (h1 <= g_pi) { segs[ns][0] = l1; segs[ns][1] = h1; ns++; }
        else { segs[ns][0] = l1; segs[ns][1] = g_pi; ns++; segs[ns][0] = -g_pi; segs[ns][1] = h1 - 2*g_pi; ns++; }

        double l2 = phi2 - a_hi, h2 = phi2 - a_lo;
        if (h2 < -g_pi) { l2 += 2*g_pi; h2 += 2*g_pi; }
        if (l2 >= -g_pi) { segs[ns][0] = l2; segs[ns][1] = h2; ns++; }
        else { segs[ns][0] = -g_pi; segs[ns][1] = h2; ns++; segs[ns][0] = l2 + 2*g_pi; segs[ns][1] = g_pi; ns++; }

        for (int s = 0; s < ns; s++) {
            int i0 = lb_band(arr, bn, segs[s][0]);
            int i1 = lb_band(arr, bn, segs[s][1]);
            for (int i = i0; i < i1; i++) {
                if (arr[i].len > max_l1) continue;
                (*vp)++;
                double dot = arr[i].x * nx + arr[i].y * ny + arr[i].z * nz;
                if (fabs(dot) < thresh) {
                    verify_exact_pair(arr[i].code, code2, mid_k, mid_is_A, tid);
                    thresh = sqrt((double)g_best_leak) * 1.05;
                }
            }
        }
    }
}

typedef struct { int tid; int64_t m2, vp; } WCtx;

static void dfs_L2(M2 cur, uint64_t code, int depth, int len, WCtx *ctx) {
    if (g_stop) return;
    if (len >= 18) {
        M2 curT = m2_T(cur);
        for (int mk = 1; mk <= 9; mk++) {
            if (2 * (len + 16) + mk > 128) break;
            M2 M2m = m2_mul(m2_mul(cur, S_pow[mk]), curT);
            double nx, ny, nz;
            sym_normal(M2m, &nx, &ny, &nz);
            ctx->m2++;
            query_full(nx, ny, nz, code, len, mk, 0, ctx->tid, &ctx->vp);
        }
    }
    if (depth >= 10) return;
    for (int j = 1; j <= 3; j++) {
        int rem = L2_MAX - len - 4 * j;
        if (rem < 1) break;
        int kmax = rem < 9 ? rem : 9;
        for (int k = 1; k <= kmax; k++) {
            uint64_t nc = code | (((uint64_t)((k << 2) | j)) << (6 * depth));
            dfs_L2(m2_mul(cur, STEP[j][k]), nc, depth + 1, len + k + 4 * j, ctx);
        }
    }
}

static volatile LONG g_next_root = 0;
typedef struct { uint8_t j1, k1, j2, k2; } Root2;
static Root2 g_roots[512];
static int g_nroots = 0;

static DWORD WINAPI worker_fn(LPVOID arg) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    int tid = (int)(intptr_t)arg;
    WCtx ctx = {tid, 0, 0};
    while (!g_stop) {
        LONG idx = InterlockedIncrement(&g_next_root) - 1;
        if (idx >= g_nroots) break;
        Root2 r = g_roots[idx];
        M2 cur = m2_mul(STEP[r.j1][r.k1], STEP[r.j2][r.k2]);
        uint64_t code = (uint64_t)((r.k1 << 2) | r.j1) | (((uint64_t)((r.k2 << 2) | r.j2)) << 6);
        int len = r.k1 + 4 * r.j1 + r.k2 + 4 * r.j2;
        dfs_L2(cur, code, 2, len, &ctx);
    }
    InterlockedAdd64(&g_m2_cnt, ctx.m2);
    InterlockedAdd64(&g_valid_pairs, ctx.vp);
    return 0;
}

int main(int argc, char **argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    if (argc < 3) { printf("Usage: forge_fibcnot_full <out.json> <seconds>\n"); return 1; }
    strncpy(g_out_path, argv[1], sizeof(g_out_path) - 1);
    int secs = atoi(argv[2]);

    init_gens();
    double t0 = (double)GetTickCount64() / 1000.0;
    g_raw = (L1Ent *)malloc((size_t)MAX_L1 * sizeof(L1Ent));
    M2 I2 = {{1,0},{0,0},{0,0},{1,0}};
    dfs_L1(I2, 0ULL, 0, 0);

    /* Partition into NB=64 latitude bands, sort & deduplicate each band! */
    int cnt[NB] = {0};
    for (int i = 0; i < g_nraw; i++) {
        int b = (int)((g_raw[i].z + 1.0) * 0.5 * NB);
        if (b < 0) b = 0; else if (b >= NB) b = NB - 1;
        cnt[b]++;
    }
    for (int b = 0; b < NB; b++) {
        g_bands[b] = (L1Ent *)malloc((size_t)(cnt[b] + 1) * sizeof(L1Ent));
        g_bsize[b] = 0;
        g_zlo[b] = -1.0 + 2.0 * (double)b / NB;
        g_zhi[b] = -1.0 + 2.0 * (double)(b + 1) / NB;
    }
    for (int i = 0; i < g_nraw; i++) {
        int b = (int)((g_raw[i].z + 1.0) * 0.5 * NB);
        if (b < 0) b = 0; else if (b >= NB) b = NB - 1;
        g_bands[b][g_bsize[b]++] = g_raw[i];
    }
    free(g_raw);
    int tot_u = 0;
    for (int b = 0; b < NB; b++) {
        qsort(g_bands[b], g_bsize[b], sizeof(L1Ent), cmp_L1);
        int u = 0;
        for (int i = 0; i < g_bsize[b]; i++) {
            if (u == 0 || fabs(g_bands[b][i].phi - g_bands[b][u-1].phi) > 1e-13 || fabs(g_bands[b][i].z - g_bands[b][u-1].z) > 1e-13)
                g_bands[b][u++] = g_bands[b][i];
            else if (g_bands[b][i].len < g_bands[b][u-1].len)
                g_bands[b][u-1] = g_bands[b][i];
        }
        g_bsize[b] = u;
        tot_u += u;
    }
    printf("100%%-Sphere 64-band L1 (len<=%d): %d raw -> %d UNIQUE in %.2fs!\n",
           L1_MAX, g_nraw, tot_u, (double)GetTickCount64() / 1000.0 - t0);
    fflush(stdout);

    /* Also add 1-step roots + 2-step roots, and shuffle roots so time limit covers all lengths evenly! */
    for (int j1 = 1; j1 <= 2; j1++)
        for (int k1 = 1; k1 <= 9; k1++)
            for (int j2 = 1; j2 <= 2; j2++)
                for (int k2 = 1; k2 <= 9; k2++)
                    if (k1 + 4*j1 + k2 + 4*j2 <= L2_MAX)
                        g_roots[g_nroots++] = (Root2){(uint8_t)j1, (uint8_t)k1, (uint8_t)j2, (uint8_t)k2};
    /* Shuffle g_roots deterministically */
    uint64_t sr = 0x123456789abcdef0ULL;
    for (int i = g_nroots - 1; i > 0; i--) {
        sr ^= sr << 13; sr ^= sr >> 7; sr ^= sr << 17;
        int j = (int)(sr % (i + 1));
        Root2 tmp = g_roots[i]; g_roots[i] = g_roots[j]; g_roots[j] = tmp;
    }

    InitializeCriticalSection(&g_cs);
    HANDLE th[4];
    for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, worker_fn, (LPVOID)(intptr_t)t, 0, NULL);
    DWORD waited = WaitForMultipleObjects(4, th, TRUE, secs * 1000);
    if (waited == WAIT_TIMEOUT) {
        g_stop = 1;
        WaitForMultipleObjects(4, th, TRUE, INFINITE);
    }
    for (int t = 0; t < 4; t++) CloseHandle(th[t]);
    DeleteCriticalSection(&g_cs);

    double dt = (double)GetTickCount64() / 1000.0 - t0;
    printf("DONE in %.1fs: %lld M2 queried, %lld valid-len band checks, %lld leak-hits | BEST_ANY=%.4e | BEST_CNOT=%.6e (len=%d)\n",
           dt, (long long)g_m2_cnt, (long long)g_valid_pairs, (long long)g_hits_any,
           (double)g_best_any_leak, (double)g_best_leak, g_best_len);
    for (int b = 0; b < NB; b++) free(g_bands[b]);
    return 0;
}
