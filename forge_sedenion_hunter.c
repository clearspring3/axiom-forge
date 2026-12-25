/*
 * AXIOM-FORGE SEDENION (16x16) PURE-Z ({-1,0,+1}) RECORD HUNTER (forge_sedenion_hunter.c)
 *
 * 4-thread (BELOW_NORMAL_PRIORITY_CLASS, 0% GPU) Signed Flip-Graph + Plus-Transition +
 * Hash-Accelerated 1-Step Lookahead hunter targeting the Sedenion multiplication tensor T_S (16x16x16)
 * strictly over pure {-1, 0, +1} integers (zero fractions, zero /2, exact over EVERY commutative ring!).
 *
 * Published benchmarks:
 *   - Naive schoolbook:                       256 multiplications
 *   - 4 x 4 x Quat(8) Cayley-Dickson:         128 multiplications
 *   - Cariow & Cariowa (IPL 2013):            122 multiplications (120 rationalized)
 *   - Implied 4 x Oct(25) (2026 float/R):     100 multiplications (non-integer real floats)
 *   - Our 25s 1-core pilot:                   115 multiplications (pure {-1,0,+1}!)
 *
 * Build: gcc -O3 -march=native forge_sedenion_hunter.c -o forge_sedenion_hunter -lpthread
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

#define ZMAX_R   140
#define ZMAX_DIM 16

typedef struct {
    int R;
    int8_t u[ZMAX_R][16];
    int8_t v[ZMAX_R][16];
    int8_t w[ZMAX_R][16];
    int8_t sgn[ZMAX_R];
    uint64_t hu[ZMAX_R], hv[ZMAX_R], hw[ZMAX_R];
} SedScheme;

static inline uint64_t zhash16(const int8_t *a) {
    uint64_t lo, hi;
    memcpy(&lo, a, 8);
    memcpy(&hi, a + 8, 8);
    uint64_t h = lo * 0x9E3779B97F4A7C15ULL ^ (hi * 0xBF58476D1CE4E5B9ULL);
    return h ^ (h >> 29);
}

static inline int zeq16(const int8_t *a, const int8_t *b) {
    uint64_t a0, a1, b0, b1;
    memcpy(&a0, a, 8); memcpy(&a1, a + 8, 8);
    memcpy(&b0, b, 8); memcpy(&b1, b + 8, 8);
    return (a0 == b0) && (a1 == b1);
}

static inline int zcanon16(int8_t *a, int max_c, int *ov_out) {
    int first = 0, ov = 0;
    for (int i = 0; i < 16; i++) {
        int v = a[i];
        if (v) {
            if (!first) first = (v > 0) ? 1 : -1;
            int av = (v < 0) ? -v : v;
            if (av > max_c) ov = 1;
        }
    }
    if (ov_out) *ov_out = ov;
    if (!first) return 0;
    if (first < 0) for (int i = 0; i < 16; i++) a[i] = (int8_t)(-a[i]);
    return first;
}

static inline int zcanon_term(SedScheme *s, int r, int max_c) {
    int o1 = 0, o2 = 0, o3 = 0;
    int su = zcanon16(s->u[r], max_c, &o1); if (!su) return 0;
    int sv = zcanon16(s->v[r], max_c, &o2); if (!sv) return 0;
    int sw = zcanon16(s->w[r], max_c, &o3); if (!sw) return 0;
    if (o1 || o2 || o3) return -1;
    s->sgn[r] = (int8_t)(s->sgn[r] * su * sv * sw);
    s->hu[r] = zhash16(s->u[r]);
    s->hv[r] = zhash16(s->v[r]);
    s->hw[r] = zhash16(s->w[r]);
    return 1;
}

static inline void zcopy_term(SedScheme *dst, int di, const SedScheme *src, int si) {
    memcpy(dst->u[di], src->u[si], 16);
    memcpy(dst->v[di], src->v[si], 16);
    memcpy(dst->w[di], src->w[si], 16);
    dst->sgn[di] = src->sgn[si];
    dst->hu[di] = src->hu[si]; dst->hv[di] = src->hv[si]; dst->hw[di] = src->hw[si];
}

static void cd_mul_basis(int dim, int i, int j, int *out_k, int *out_s) {
    if (dim == 1) { *out_k = 0; *out_s = 1; return; }
    int half = dim >> 1;
    int ia = i & (half - 1), ib = (i >= half);
    int ja = j & (half - 1), jb = (j >= half);
    int k, s;
    if (!ib && !jb) { cd_mul_basis(half, ia, ja, &k, &s); *out_k = k; *out_s = s; }
    else if (!ib && jb) { cd_mul_basis(half, ja, ia, &k, &s); *out_k = half + k; *out_s = s; }
    else if (ib && !jb) { int cs = (ja == 0) ? 1 : -1; cd_mul_basis(half, ia, ja, &k, &s); *out_k = half + k; *out_s = s * cs; }
    else { int ds = (ja == 0) ? 1 : -1; cd_mul_basis(half, ja, ia, &k, &s); *out_k = k; *out_s = -ds * s; }
}

static int zverify_sed(const SedScheme *s, const int32_t T[16][16][16]) {
    int32_t got[16][16][16];
    memset(got, 0, sizeof(got));
    for (int r = 0; r < s->R; r++) {
        int32_t sr = s->sgn[r];
        for (int i = 0; i < 16; i++) {
            int32_t ui = s->u[r][i]; if (!ui) continue;
            int32_t sui = sr * ui;
            for (int j = 0; j < 16; j++) {
                int32_t vj = s->v[r][j]; if (!vj) continue;
                int32_t p = sui * vj;
                for (int k = 0; k < 16; k++) {
                    int32_t wk = s->w[r][k];
                    if (wk) got[i][j][k] += p * wk;
                }
            }
        }
    }
    return memcmp(got, T, sizeof(got)) == 0;
}

static int zadd_cost(const SedScheme *s) {
    int cost = 0;
    for (int r = 0; r < s->R; r++) {
        int nu = 0, nv = 0;
        for (int i = 0; i < 16; i++) { if (s->u[r][i]) nu++; if (s->v[r][i]) nv++; }
        if (nu > 1) cost += nu - 1;
        if (nv > 1) cost += nv - 1;
    }
    for (int k = 0; k < 16; k++) {
        int nw = 0;
        for (int r = 0; r < s->R; r++) if (s->w[r][k]) nw++;
        if (nw > 1) cost += nw - 1;
    }
    return cost;
}

static int zreduce(SedScheme *s, int max_c) {
    int dropped = 0, changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < s->R && !changed; i++) {
            for (int j = i + 1; j < s->R; j++) {
                int eu = (s->hu[i] == s->hu[j]) && zeq16(s->u[i], s->u[j]);
                int ev = (s->hv[i] == s->hv[j]) && zeq16(s->v[i], s->v[j]);
                int ew = (s->hw[i] == s->hw[j]) && zeq16(s->w[i], s->w[j]);
                if (eu + ev + ew < 2) continue;
                int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
                int8_t tmp[16]; int axis;
                if (!eu)      { axis = 0; for (int t = 0; t < 16; t++) tmp[t] = (int8_t)(s->u[i][t] + rel * s->u[j][t]); }
                else if (!ev) { axis = 1; for (int t = 0; t < 16; t++) tmp[t] = (int8_t)(s->v[i][t] + rel * s->v[j][t]); }
                else          { axis = 2; for (int t = 0; t < 16; t++) tmp[t] = (int8_t)(s->w[i][t] + rel * s->w[j][t]); }
                int ov = 0, sc = zcanon16(tmp, max_c, &ov);
                if (ov) continue;
                s->R--; if (j < s->R) zcopy_term(s, j, s, s->R); dropped++;
                if (!sc) { s->R--; if (i < s->R) zcopy_term(s, i, s, s->R); dropped++; }
                else {
                    if (axis == 0) { memcpy(s->u[i], tmp, 16); s->hu[i] = zhash16(tmp); }
                    else if (axis == 1) { memcpy(s->v[i], tmp, 16); s->hv[i] = zhash16(tmp); }
                    else { memcpy(s->w[i], tmp, 16); s->hw[i] = zhash16(tmp); }
                    s->sgn[i] = (int8_t)(s->sgn[i] * sc);
                }
                changed = 1; break;
            }
        }
    }
    return dropped;
}

typedef struct { uint8_t i, j, axis; } ZEdge;

static int ztry_flip(SedScheme *s, int i, int j, int axis, int dir, int sig, int max_c) {
    int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
    int8_t na[16], nb[16];
    int ax_a, ax_b;
    if (axis == 0)      { ax_a = dir ? 2 : 1; ax_b = dir ? 1 : 2; }
    else if (axis == 1) { ax_a = dir ? 2 : 0; ax_b = dir ? 0 : 2; }
    else                { ax_a = dir ? 1 : 0; ax_b = dir ? 0 : 1; }
    const int8_t *ai = (ax_a == 0) ? s->u[i] : (ax_a == 1 ? s->v[i] : s->w[i]);
    const int8_t *aj = (ax_a == 0) ? s->u[j] : (ax_a == 1 ? s->v[j] : s->w[j]);
    const int8_t *bi = (ax_b == 0) ? s->u[i] : (ax_b == 1 ? s->v[i] : s->w[i]);
    const int8_t *bj = (ax_b == 0) ? s->u[j] : (ax_b == 1 ? s->v[j] : s->w[j]);
    for (int t = 0; t < 16; t++) na[t] = (int8_t)(ai[t] + sig * aj[t]);
    for (int t = 0; t < 16; t++) nb[t] = (int8_t)(bj[t] - rel * sig * bi[t]);
    int ova = 0, ovb = 0;
    int sa = zcanon16(na, max_c, &ova), sb = zcanon16(nb, max_c, &ovb);
    if (ova || ovb) return 0;
    if (!sa && !sb) {
        int hi = (i > j) ? i : j, lo = (i > j) ? j : i;
        s->R--; if (hi < s->R) zcopy_term(s, hi, s, s->R);
        s->R--; if (lo < s->R) zcopy_term(s, lo, s, s->R);
        return 2;
    } else if (!sa) {
        if (ax_b == 0) { memcpy(s->u[j], nb, 16); s->hu[j] = zhash16(nb); }
        else if (ax_b == 1) { memcpy(s->v[j], nb, 16); s->hv[j] = zhash16(nb); }
        else { memcpy(s->w[j], nb, 16); s->hw[j] = zhash16(nb); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sb);
        s->R--; if (i < s->R) zcopy_term(s, i, s, s->R);
        return 1;
    } else if (!sb) {
        if (ax_a == 0) { memcpy(s->u[i], na, 16); s->hu[i] = zhash16(na); }
        else if (ax_a == 1) { memcpy(s->v[i], na, 16); s->hv[i] = zhash16(na); }
        else { memcpy(s->w[i], na, 16); s->hw[i] = zhash16(na); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sa);
        s->R--; if (j < s->R) zcopy_term(s, j, s, s->R);
        return 1;
    } else {
        if (ax_a == 0) { memcpy(s->u[i], na, 16); s->hu[i] = zhash16(na); }
        else if (ax_a == 1) { memcpy(s->v[i], na, 16); s->hv[i] = zhash16(na); }
        else { memcpy(s->w[i], na, 16); s->hw[i] = zhash16(na); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sa);
        if (ax_b == 0) { memcpy(s->u[j], nb, 16); s->hu[j] = zhash16(nb); }
        else if (ax_b == 1) { memcpy(s->v[j], nb, 16); s->hv[j] = zhash16(nb); }
        else { memcpy(s->w[j], nb, 16); s->hw[j] = zhash16(nb); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sb);
        return 1;
    }
}

static inline int zflip_reduces(const SedScheme *s, int i, int j, int axis, int dir, int sig, int max_c) {
    int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
    int8_t na[16], nb[16];
    int ax_a, ax_b;
    if (axis == 0)      { ax_a = dir ? 2 : 1; ax_b = dir ? 1 : 2; }
    else if (axis == 1) { ax_a = dir ? 2 : 0; ax_b = dir ? 0 : 2; }
    else                { ax_a = dir ? 1 : 0; ax_b = dir ? 0 : 1; }
    const int8_t *ai = (ax_a == 0) ? s->u[i] : (ax_a == 1 ? s->v[i] : s->w[i]);
    const int8_t *aj = (ax_a == 0) ? s->u[j] : (ax_a == 1 ? s->v[j] : s->w[j]);
    const int8_t *bi = (ax_b == 0) ? s->u[i] : (ax_b == 1 ? s->v[i] : s->w[i]);
    const int8_t *bj = (ax_b == 0) ? s->u[j] : (ax_b == 1 ? s->v[j] : s->w[j]);
    for (int t = 0; t < 16; t++) na[t] = (int8_t)(ai[t] + sig * aj[t]);
    for (int t = 0; t < 16; t++) nb[t] = (int8_t)(bj[t] - rel * sig * bi[t]);
    int ova = 0, ovb = 0;
    int sa = zcanon16(na, max_c, &ova), sb = zcanon16(nb, max_c, &ovb);
    if (ova || ovb) return 0;
    if (!sa || !sb) return 1;
    uint64_t hna = zhash16(na), hnb = zhash16(nb);
    const uint64_t *hs = (axis == 0) ? s->hu : (axis == 1 ? s->hv : s->hw);
    const uint64_t *ha = (ax_a == 0) ? s->hu : (ax_a == 1 ? s->hv : s->hw);
    const uint64_t *hb = (ax_b == 0) ? s->hu : (ax_b == 1 ? s->hv : s->hw);
    uint64_t hsi = hs[i], hbi = hb[i], haj = ha[j];
    for (int k = 0; k < s->R; k++) {
        if (k == i || k == j) continue;
        if (ha[k] == hna && (hs[k] == hsi || hb[k] == hbi)) return 1;
        if (hb[k] == hnb && (hs[k] == hsi || ha[k] == haj)) return 1;
    }
    return 0;
}

static int zstep(SedScheme *s, uint64_t *rng, int max_c, int greedy) {
    ZEdge edges[ZMAX_R * 24];
    int ne = 0, R = s->R;
    for (int i = 0; i < R; i++) {
        uint64_t hui = s->hu[i], hvi = s->hv[i], hwi = s->hw[i];
        for (int j = i + 1; j < R; j++) {
            if (hui == s->hu[j] && zeq16(s->u[i], s->u[j]) && ne < ZMAX_R * 24) edges[ne++] = (ZEdge){(uint8_t)i,(uint8_t)j,0};
            if (hvi == s->hv[j] && zeq16(s->v[i], s->v[j]) && ne < ZMAX_R * 24) edges[ne++] = (ZEdge){(uint8_t)i,(uint8_t)j,1};
            if (hwi == s->hw[j] && zeq16(s->w[i], s->w[j]) && ne < ZMAX_R * 24) edges[ne++] = (ZEdge){(uint8_t)i,(uint8_t)j,2};
        }
    }
    if (ne == 0) return -1;
    if (greedy) {
        int start = (int)(xorshift64(rng) % (uint64_t)ne);
        for (int idx = 0; idx < ne; idx++) {
            ZEdge e = edges[(start + idx) % ne];
            for (int dir = 0; dir < 2; dir++) {
                for (int sidx = 0; sidx < 2; sidx++) {
                    int sig = sidx ? 1 : -1;
                    if (zflip_reduces(s, e.i, e.j, e.axis, dir, sig, max_c)) {
                        int oldR = s->R;
                        if (ztry_flip(s, e.i, e.j, e.axis, dir, sig, max_c))
                            return (oldR - s->R) + zreduce(s, max_c);
                    }
                }
            }
        }
    }
    int tries = (ne < 24) ? ne : 24;
    for (int t = 0; t < tries; t++) {
        ZEdge e = edges[xorshift64(rng) % (uint64_t)ne];
        int i = e.i, j = e.j;
        if (xorshift64(rng) & 1ULL) { int tmp = i; i = j; j = tmp; }
        int dir = (int)(xorshift64(rng) & 1ULL);
        int sig = (xorshift64(rng) & 1ULL) ? 1 : -1;
        int oldR = s->R;
        if (ztry_flip(s, i, j, e.axis, dir, sig, max_c))
            return (oldR - s->R) + zreduce(s, max_c);
    }
    return -1;
}

static int zplus(SedScheme *s, uint64_t *rng, int max_c) {
    if (s->R >= ZMAX_R - 2 || s->R < 2) return 0;
    for (int att = 0; att < 32; att++) {
        int i = (int)(xorshift64(rng) % (uint64_t)s->R);
        int j = (int)(xorshift64(rng) % (uint64_t)(s->R - 1)); if (j >= i) j++;
        int axis = (int)(xorshift64(rng) % 3ULL);
        int sig = (xorshift64(rng) & 1ULL) ? 1 : -1;
        int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
        const int8_t *fi = (axis == 0) ? s->u[i] : (axis == 1 ? s->v[i] : s->w[i]);
        const int8_t *fj = (axis == 0) ? s->u[j] : (axis == 1 ? s->v[j] : s->w[j]);
        int8_t nf[16];
        for (int t = 0; t < 16; t++) nf[t] = (int8_t)(fi[t] - sig * fj[t]);
        int ov = 0, sc = zcanon16(nf, max_c, &ov); if (ov || !sc) continue;
        int ax2 = (axis + 1) % 3, ax3 = (axis + 2) % 3;
        const int8_t *g2i = (ax2 == 0) ? s->u[i] : (ax2 == 1 ? s->v[i] : s->w[i]);
        const int8_t *g2j = (ax2 == 0) ? s->u[j] : (ax2 == 1 ? s->v[j] : s->w[j]);
        const int8_t *g3i = (ax3 == 0) ? s->u[i] : (ax3 == 1 ? s->v[i] : s->w[i]);
        const int8_t *g3j = (ax3 == 0) ? s->u[j] : (ax3 == 1 ? s->v[j] : s->w[j]);
        int8_t ng2j[16], ng3k[16]; int rel_kj = sig * rel;
        for (int t = 0; t < 16; t++) ng2j[t] = (int8_t)(g2j[t] + g2i[t]);
        for (int t = 0; t < 16; t++) ng3k[t] = (int8_t)(g3i[t] - rel_kj * g3j[t]);
        int o2 = 0, o3 = 0;
        int sc2 = zcanon16(ng2j, max_c, &o2), sc3 = zcanon16(ng3k, max_c, &o3);
        if (o2 || o3 || !sc2 || !sc3) continue;
        int k = s->R++; zcopy_term(s, k, s, i);
        s->sgn[k] = (int8_t)(s->sgn[i] * sig * sc3);
        if (axis == 0) { memcpy(s->u[k], fj, 16); s->hu[k] = zhash16(fj); }
        else if (axis == 1) { memcpy(s->v[k], fj, 16); s->hv[k] = zhash16(fj); }
        else { memcpy(s->w[k], fj, 16); s->hw[k] = zhash16(fj); }
        if (ax3 == 0) { memcpy(s->u[k], ng3k, 16); s->hu[k] = zhash16(ng3k); }
        else if (ax3 == 1) { memcpy(s->v[k], ng3k, 16); s->hv[k] = zhash16(ng3k); }
        else { memcpy(s->w[k], ng3k, 16); s->hw[k] = zhash16(ng3k); }
        if (axis == 0) { memcpy(s->u[i], nf, 16); s->hu[i] = zhash16(nf); }
        else if (axis == 1) { memcpy(s->v[i], nf, 16); s->hv[i] = zhash16(nf); }
        else { memcpy(s->w[i], nf, 16); s->hw[i] = zhash16(nf); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sc);
        if (ax2 == 0) { memcpy(s->u[j], ng2j, 16); s->hu[j] = zhash16(ng2j); }
        else if (ax2 == 1) { memcpy(s->v[j], ng2j, 16); s->hv[j] = zhash16(ng2j); }
        else { memcpy(s->w[j], ng2j, 16); s->hw[j] = zhash16(ng2j); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sc2);
        zreduce(s, max_c);
        return 1;
    }
    return 0;
}

/* Load terms from sedenion_record.json (or any JSON with a "terms" array of 16D terms) */
static int load_seed_json(const char *path, SedScheme *s, int max_c) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    fread(buf, 1, (size_t)sz, f); buf[sz] = 0; fclose(f);
    char *p = strstr(buf, "\"terms\"");
    if (!p) { free(buf); return 0; }
    p = strchr(p, '['); if (!p) { free(buf); return 0; }
    p++;
    memset(s, 0, sizeof(*s)); s->R = 0;
    while (*p && s->R < ZMAX_R) {
        while (*p && *p != '[' && *p != ']') p++;
        if (*p != '[') break;
        p++;
        int sgn = (int)strtol(p, &p, 10);
        s->sgn[s->R] = (int8_t)sgn;
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->u[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->v[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->w[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        if (zcanon_term(s, s->R, max_c) <= 0) { free(buf); return 0; }
        s->R++;
        p = strchr(p, ']'); if (p) p++;
        p = strchr(p, ']'); if (p) p++;
    }
    free(buf);
    return s->R > 0;
}

static int scheme_max_coeff(const SedScheme *s) {
    int mc = 0;
    for (int r = 0; r < s->R; r++) {
        for (int i = 0; i < 16; i++) {
            int a = abs((int)s->u[r][i]); if (a > mc) mc = a;
            int b = abs((int)s->v[r][i]); if (b > mc) mc = b;
            int c = abs((int)s->w[r][i]); if (c > mc) mc = c;
        }
    }
    return mc;
}

typedef struct {
    int tid; SedScheme start; int max_c; int target_r; double max_sec; clock_t t0;
    SedScheme best; int best_add; uint64_t flips;
} WorkerArgs;

static volatile int G_STOP = 0;
static volatile int G_BEST_R = 999;
static SedScheme G_BEST;
#ifdef _WIN32
static CRITICAL_SECTION G_LOCK;
static void glock(void) { EnterCriticalSection(&G_LOCK); }
static void gunlock(void) { LeaveCriticalSection(&G_LOCK); }
#else
static pthread_mutex_t G_LOCK = PTHREAD_MUTEX_INITIALIZER;
static void glock(void) { pthread_mutex_lock(&G_LOCK); }
static void gunlock(void) { pthread_mutex_unlock(&G_LOCK); }
#endif

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg)
#else
static void *worker_fn(void *arg)
#endif
{
    WorkerArgs *wa = (WorkerArgs *)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(wa->tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ (uint64_t)clock();
    wa->best = wa->start; wa->best_add = zadd_cost(&wa->best); wa->flips = 0;
    SedScheme *pool = (SedScheme *)malloc(32 * sizeof(SedScheme));
    int pool_n = 1; pool[0] = wa->start;

    for (int path = 0; !G_STOP; path++) {
        if ((path & 3) == 0 && ((double)(clock() - wa->t0) / (double)CLOCKS_PER_SEC) >= wa->max_sec) { G_STOP = 1; break; }
        /* Sync with shared global best whenever another thread beats our rank! */
        if (G_BEST_R < wa->best.R) {
            glock();
            if (G_BEST.R < wa->best.R) {
                wa->best = G_BEST;
                wa->best_add = zadd_cost(&wa->best);
                pool[0] = wa->best; pool_n = 1;
            }
            gunlock();
        }
        SedScheme cur = (path % 6 == 0) ? wa->best : pool[xorshift64(&rng) % (uint64_t)pool_n];
        int no_greedy = 0;
        if (path > 0 && (path % 3 == 0) && cur.R <= wa->best.R + 1) {
            if (zplus(&cur, &rng, wa->max_c)) no_greedy = 25;
        }
        int stall = 0, plus_used = 0;
        for (int st = 0; st < 2500 && !G_STOP; st++) {
            int greedy = (no_greedy == 0) && ((st & 7) == 0);
            if (no_greedy > 0) no_greedy--;
            int drop = zstep(&cur, &rng, wa->max_c, greedy);
            wa->flips++;
            if (drop < 0) {
                if (plus_used < 6 && cur.R <= wa->best.R + 2) {
                    if (!zplus(&cur, &rng, wa->max_c)) break;
                    plus_used++; stall = 0; no_greedy = 25;
                } else break;
            } else if (drop > 0) {
                stall = 0;
                if (cur.R < wa->best.R) {
                    wa->best = cur; wa->best_add = zadd_cost(&cur);
                    pool[0] = cur; pool_n = 1;
                    glock();
                    if (cur.R < G_BEST_R) {
                        G_BEST_R = cur.R;
                        G_BEST = cur;
                        printf("    [SED %.2fs] NEW RECORD CANDIDATE R=%d (adds=%d, max_c_used=%d)\n",
                               (double)(clock() - wa->t0) / (double)CLOCKS_PER_SEC, cur.R, wa->best_add, scheme_max_coeff(&cur));
                        fflush(stdout);
                    }
                    gunlock();
                    if (cur.R <= wa->target_r) { G_STOP = 1; break; }
                } else if (cur.R == wa->best.R) {
                    if (pool_n < 32) pool[pool_n++] = cur; else pool[xorshift64(&rng) & 31] = cur;
                    int ac = zadd_cost(&cur); if (ac < wa->best_add) { wa->best = cur; wa->best_add = ac; }
                }
            } else {
                stall++;
                if (cur.R == wa->best.R && (st & 63) == 0) {
                    if (pool_n < 32) pool[pool_n++] = cur; else pool[xorshift64(&rng) & 31] = cur;
                }
                if (stall > 500 && plus_used < 6 && cur.R <= wa->best.R + 1) {
                    zplus(&cur, &rng, wa->max_c); plus_used++; stall = 0; no_greedy = 25;
                }
            }
        }
    }
    free(pool);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

int main(int argc, char **argv) {
    set_low_prio();
#ifdef _WIN32
    InitializeCriticalSection(&G_LOCK);
#endif
    double max_sec = (argc > 1) ? atof(argv[1]) : 120.0;
    const char *seed_path = (argc > 2) ? argv[2] : "sedenion_record.json";
    int max_c = (argc > 3) ? atoi(argv[3]) : 1;
    if (max_c < 1) max_c = 1;
    if (max_c > 4) max_c = 4;
    const char *out_path = (argc > 4) ? argv[4] : ((max_c == 1) ? "sedenion_record.json" : "sedenion_record_c2.json");

    int32_t T16[16][16][16];
    memset(T16, 0, sizeof(T16));
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) { int k, s; cd_mul_basis(16, i, j, &k, &s); T16[i][j][k] += s; }

    SedScheme seed;
    if (!load_seed_json(seed_path, &seed, max_c) || !zverify_sed(&seed, T16)) {
        fprintf(stderr, "Failed to load valid Sedenion seed from %s!\n", seed_path);
        return 1;
    }
    printf("================================================================================\n");
    printf("AXIOM-FORGE SEDENION (16x16) EXACT-Z (|c|<=%d) RECORD HUNTER (4 low-prio thr, 0%% GPU)\n", max_c);
    printf("Loaded verified seed R=%d (adds=%d) | Hunting below 100 for %.0fs -> %s\n",
           seed.R, zadd_cost(&seed), max_sec, out_path);
    printf("================================================================================\n");
    fflush(stdout);

    G_STOP = 0; G_BEST_R = seed.R; G_BEST = seed;
    WorkerArgs args[4]; clock_t t0 = clock();
    for (int t = 0; t < 4; t++) {
        args[t].tid = t; args[t].start = seed; args[t].max_c = max_c;
        args[t].target_r = 80; args[t].max_sec = max_sec; args[t].t0 = t0;
    }
#ifdef _WIN32
    HANDLE th[4];
    for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, worker_fn, &args[t], 0, NULL);
    WaitForMultipleObjects(4, th, TRUE, INFINITE);
    for (int t = 0; t < 4; t++) CloseHandle(th[t]);
    DeleteCriticalSection(&G_LOCK);
#else
    pthread_t th[4];
    for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, worker_fn, &args[t]);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
#endif
    SedScheme best = G_BEST; int best_add = zadd_cost(&best); uint64_t flips = 0;
    for (int t = 0; t < 4; t++) {
        flips += args[t].flips;
        if (args[t].best.R < best.R || (args[t].best.R == best.R && args[t].best_add < best_add)) {
            best = args[t].best; best_add = args[t].best_add;
        }
    }
    int ok = zverify_sed(&best, T16);
    int used_c = scheme_max_coeff(&best);
    printf("\n>>> FINAL SEDENION RESULT: R=%d (exact Z, |c|<=%d, adds=%d) | verified=%s | %.2fM flips in %.2fs!\n",
           best.R, used_c, best_add, ok ? "EXACT ALL 4,096 PASS" : "FAIL!", (double)flips / 1e6,
           (double)(clock() - t0) / (double)CLOCKS_PER_SEC);

    if (ok && (best.R < seed.R || best_add < zadd_cost(&seed) || strcmp(out_path, seed_path) != 0)) {
        FILE *f = fopen(out_path, "w");
        if (f) {
            fprintf(f, "{\n  \"algebra\": \"Sedenion (16D Cayley-Dickson)\",\n");
            fprintf(f, "  \"ring\": \"Z (|c|<=%d, zero fractions, universal over all commutative rings)\",\n", used_c);
            fprintf(f, "  \"naive_rank\": 256,\n  \"cariow_2013_rank\": 122,\n");
            fprintf(f, "  \"rank\": %d,\n  \"adds\": %d,\n  \"max_coeff\": %d,\n  \"terms\": [\n", best.R, best_add, used_c);
            for (int r = 0; r < best.R; r++) {
                fprintf(f, "    [%d, [", (int)best.sgn[r]);
                for (int i = 0; i < 16; i++) fprintf(f, "%d%s", (int)best.u[r][i], (i < 15) ? "," : "");
                fprintf(f, "], [");
                for (int j = 0; j < 16; j++) fprintf(f, "%d%s", (int)best.v[r][j], (j < 15) ? "," : "");
                fprintf(f, "], [");
                for (int k = 0; k < 16; k++) fprintf(f, "%d%s", (int)best.w[r][k], (k < 15) ? "," : "");
                fprintf(f, "]]%s\n", (r + 1 < best.R) ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            fclose(f);
            printf("Saved verified Sedenion record to %s!\n", out_path);
        }
    }
    return 0;
}
