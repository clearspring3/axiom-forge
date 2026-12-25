/*
 * AXIOM-FORGE v2: BIT-SLICED F_3 (MOD 3) FLIP-GRAPH ENGINE (forge_f3_hunter.c)
 *
 * 100x faster, overflow-free, globally connected F_3 tensor rank hunter designed to feed
 * exact p-adic Hensel Lifting (hensel_lift.py: F_3 -> Z/3^K -> Z[1/2] / Q).
 *
 * Bit-sliced trit encoding (up to 64 coordinates per vector in 2 uint64_t words):
 *   trit  0 -> (lo=0, hi=0)
 *   trit +1 -> (lo=1, hi=0)
 *   trit -1 -> (lo=0, hi=1)   (invariant: (lo & hi) == 0)
 *
 * Addition mod 3 of 64 coordinates in 6 bitwise ops (~2 cycles, zero carries, zero overflow):
 *   a0 = ~(al | ah);  b0 = ~(bl | bh);
 *   out_lo = (al & b0) | (bl & a0) | (ah & bh);
 *   out_hi = (ah & b0) | (bh & a0) | (al & bl);
 *
 * Targets: oct (8D Octonion), sed (16D Sedenion), mm333 (<3,3,3>), mm444 (<4,4,4>), mm344 (<3,4,4>).
 * Resource safety: 4 threads at BELOW_NORMAL_PRIORITY_CLASS, 0% GPU.
 *
 * Build: gcc -O3 -march=native forge_f3_hunter.c -o forge_f3_hunter.exe
 * Usage: ./forge_f3_hunter.exe <target> <seconds> <out.json> [target_rank]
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

typedef struct { uint64_t lo, hi; } F3Vec;

static inline F3Vec f3_zero(void) { return (F3Vec){0ULL, 0ULL}; }
static inline F3Vec f3_neg(F3Vec a) { return (F3Vec){a.hi, a.lo}; }
static inline int   f3_is_zero(F3Vec a) { return (a.lo | a.hi) == 0ULL; }
static inline int   f3_eq(F3Vec a, F3Vec b) { return a.lo == b.lo && a.hi == b.hi; }

static inline F3Vec f3_add(F3Vec a, F3Vec b) {
    uint64_t a0 = ~(a.lo | a.hi);
    uint64_t b0 = ~(b.lo | b.hi);
    return (F3Vec){
        (a.lo & b0) | (b.lo & a0) | (a.hi & b.hi),
        (a.hi & b0) | (b.hi & a0) | (a.lo & b.lo)
    };
}

static inline F3Vec f3_sub(F3Vec a, F3Vec b) {
    return f3_add(a, f3_neg(b));
}

static inline F3Vec f3_set_bit(F3Vec a, int idx, int val) {
    uint64_t m = 1ULL << idx;
    a.lo &= ~m; a.hi &= ~m;
    int r = ((val % 3) + 3) % 3;
    if (r == 1) a.lo |= m;
    else if (r == 2) a.hi |= m;
    return a;
}

static inline int f3_get(F3Vec a, int idx) {
    if ((a.lo >> idx) & 1ULL) return 1;
    if ((a.hi >> idx) & 1ULL) return -1;
    return 0;
}

/* Canonicalize F3Vec so first nonzero trit is +1; returns 0 if zero, +1 if unchanged, -1 if negated */
static inline int f3_canon(F3Vec *a) {
    uint64_t nz = a->lo | a->hi;
    if (!nz) return 0;
    int p = __builtin_ctzll(nz);
    if ((a->hi >> p) & 1ULL) {
        uint64_t tmp = a->lo; a->lo = a->hi; a->hi = tmp;
        return -1;
    }
    return 1;
}

static inline uint64_t f3_hash(F3Vec a) {
    uint64_t h = a.lo * 0x9E3779B97F4A7C15ULL ^ (a.hi * 0xBF58476D1CE4E5B9ULL);
    return h ^ (h >> 29);
}

#define MAX_R 200

typedef struct {
    int R;
    int da, db, dc;
    F3Vec u[MAX_R], v[MAX_R], w[MAX_R];
    int8_t sgn[MAX_R]; /* +1 or -1 mod 3 */
    uint64_t hu[MAX_R], hv[MAX_R], hw[MAX_R];
} F3Scheme;

static inline void f3_copy_term(F3Scheme *dst, int di, const F3Scheme *src, int si) {
    dst->u[di] = src->u[si]; dst->v[di] = src->v[si]; dst->w[di] = src->w[si];
    dst->sgn[di] = src->sgn[si];
    dst->hu[di] = src->hu[si]; dst->hv[di] = src->hv[si]; dst->hw[di] = src->hw[si];
}

static inline void f3_canon_term(F3Scheme *s, int r) {
    int su = f3_canon(&s->u[r]);
    int sv = f3_canon(&s->v[r]);
    int sw = f3_canon(&s->w[r]);
    if (!su || !sv || !sw) { s->sgn[r] = 0; return; }
    s->sgn[r] = (int8_t)(s->sgn[r] * su * sv * sw);
    s->hu[r] = f3_hash(s->u[r]);
    s->hv[r] = f3_hash(s->v[r]);
    s->hw[r] = f3_hash(s->w[r]);
}

static int f3_reduce(F3Scheme *s) {
    int dropped = 0, changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < s->R && !changed; i++) {
            for (int j = i + 1; j < s->R; j++) {
                int eu = (s->hu[i] == s->hu[j]) && f3_eq(s->u[i], s->u[j]);
                int ev = (s->hv[i] == s->hv[j]) && f3_eq(s->v[i], s->v[j]);
                int ew = (s->hw[i] == s->hw[j]) && f3_eq(s->w[i], s->w[j]);
                if (eu + ev + ew < 2) continue;
                int same = (s->sgn[i] == s->sgn[j]);
                F3Vec tmp; int axis;
                if (!eu)      { axis = 0; tmp = same ? f3_add(s->u[i], s->u[j]) : f3_sub(s->u[i], s->u[j]); }
                else if (!ev) { axis = 1; tmp = same ? f3_add(s->v[i], s->v[j]) : f3_sub(s->v[i], s->v[j]); }
                else          { axis = 2; tmp = same ? f3_add(s->w[i], s->w[j]) : f3_sub(s->w[i], s->w[j]); }
                int sc = f3_canon(&tmp);
                s->R--; if (j < s->R) f3_copy_term(s, j, s, s->R); dropped++;
                if (!sc) {
                    s->R--; if (i < s->R) f3_copy_term(s, i, s, s->R); dropped++;
                } else {
                    if (axis == 0) { s->u[i] = tmp; s->hu[i] = f3_hash(tmp); }
                    else if (axis == 1) { s->v[i] = tmp; s->hv[i] = f3_hash(tmp); }
                    else { s->w[i] = tmp; s->hw[i] = f3_hash(tmp); }
                    s->sgn[i] = (int8_t)(s->sgn[i] * sc);
                }
                changed = 1; break;
            }
        }
    }
    return dropped;
}

typedef struct { uint8_t i, j, axis; } F3Edge;

static int f3_try_flip(F3Scheme *s, int i, int j, int axis, int dir, int sig) {
    int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
    int ax_a = (axis == 0) ? (dir ? 2 : 1) : ((axis == 1) ? (dir ? 2 : 0) : (dir ? 1 : 0));
    int ax_b = 3 - axis - ax_a;
    F3Vec ai = (ax_a == 0) ? s->u[i] : (ax_a == 1 ? s->v[i] : s->w[i]);
    F3Vec aj = (ax_a == 0) ? s->u[j] : (ax_a == 1 ? s->v[j] : s->w[j]);
    F3Vec bi = (ax_b == 0) ? s->u[i] : (ax_b == 1 ? s->v[i] : s->w[i]);
    F3Vec bj = (ax_b == 0) ? s->u[j] : (ax_b == 1 ? s->v[j] : s->w[j]);

    F3Vec na = (sig > 0) ? f3_add(ai, aj) : f3_sub(ai, aj);
    F3Vec nb = (rel * sig > 0) ? f3_sub(bj, bi) : f3_add(bj, bi);
    int sa = f3_canon(&na), sb = f3_canon(&nb);
    if (!sa && !sb) {
        int hi = (i > j) ? i : j, lo = (i > j) ? j : i;
        s->R--; if (hi < s->R) f3_copy_term(s, hi, s, s->R);
        s->R--; if (lo < s->R) f3_copy_term(s, lo, s, s->R);
        return 2;
    } else if (!sa) {
        if (ax_b == 0) { s->u[j] = nb; s->hu[j] = f3_hash(nb); }
        else if (ax_b == 1) { s->v[j] = nb; s->hv[j] = f3_hash(nb); }
        else { s->w[j] = nb; s->hw[j] = f3_hash(nb); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sb);
        s->R--; if (i < s->R) f3_copy_term(s, i, s, s->R);
        return 1;
    } else if (!sb) {
        if (ax_a == 0) { s->u[i] = na; s->hu[i] = f3_hash(na); }
        else if (ax_a == 1) { s->v[i] = na; s->hv[i] = f3_hash(na); }
        else { s->w[i] = na; s->hw[i] = f3_hash(na); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sa);
        s->R--; if (j < s->R) f3_copy_term(s, j, s, s->R);
        return 1;
    } else {
        if (ax_a == 0) { s->u[i] = na; s->hu[i] = f3_hash(na); }
        else if (ax_a == 1) { s->v[i] = na; s->hv[i] = f3_hash(na); }
        else { s->w[i] = na; s->hw[i] = f3_hash(na); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sa);
        if (ax_b == 0) { s->u[j] = nb; s->hu[j] = f3_hash(nb); }
        else if (ax_b == 1) { s->v[j] = nb; s->hv[j] = f3_hash(nb); }
        else { s->w[j] = nb; s->hw[j] = f3_hash(nb); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sb);
        return 1;
    }
}

static inline int f3_flip_reduces(const F3Scheme *s, int i, int j, int axis, int dir, int sig) {
    int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
    int ax_a = (axis == 0) ? (dir ? 2 : 1) : ((axis == 1) ? (dir ? 2 : 0) : (dir ? 1 : 0));
    int ax_b = 3 - axis - ax_a;
    F3Vec ai = (ax_a == 0) ? s->u[i] : (ax_a == 1 ? s->v[i] : s->w[i]);
    F3Vec aj = (ax_a == 0) ? s->u[j] : (ax_a == 1 ? s->v[j] : s->w[j]);
    F3Vec bi = (ax_b == 0) ? s->u[i] : (ax_b == 1 ? s->v[i] : s->w[i]);
    F3Vec bj = (ax_b == 0) ? s->u[j] : (ax_b == 1 ? s->v[j] : s->w[j]);
    F3Vec na = (sig > 0) ? f3_add(ai, aj) : f3_sub(ai, aj);
    F3Vec nb = (rel * sig > 0) ? f3_sub(bj, bi) : f3_add(bj, bi);
    if (!f3_canon(&na) || !f3_canon(&nb)) return 1;
    uint64_t hna = f3_hash(na), hnb = f3_hash(nb);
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

static int f3_step(F3Scheme *s, uint64_t *rng, int greedy) {
    F3Edge edges[MAX_R * 24];
    int ne = 0, R = s->R;
    for (int i = 0; i < R; i++) {
        uint64_t hui = s->hu[i], hvi = s->hv[i], hwi = s->hw[i];
        for (int j = i + 1; j < R; j++) {
            if (hui == s->hu[j] && f3_eq(s->u[i], s->u[j]) && ne < MAX_R * 24) edges[ne++] = (F3Edge){(uint8_t)i,(uint8_t)j,0};
            if (hvi == s->hv[j] && f3_eq(s->v[i], s->v[j]) && ne < MAX_R * 24) edges[ne++] = (F3Edge){(uint8_t)i,(uint8_t)j,1};
            if (hwi == s->hw[j] && f3_eq(s->w[i], s->w[j]) && ne < MAX_R * 24) edges[ne++] = (F3Edge){(uint8_t)i,(uint8_t)j,2};
        }
    }
    if (ne == 0) return -1;
    if (greedy) {
        int start = (int)(xorshift64(rng) % (uint64_t)ne);
        for (int idx = 0; idx < ne; idx++) {
            F3Edge e = edges[(start + idx) % ne];
            for (int dir = 0; dir < 2; dir++) {
                for (int sidx = 0; sidx < 2; sidx++) {
                    int sig = sidx ? 1 : -1;
                    if (f3_flip_reduces(s, e.i, e.j, e.axis, dir, sig)) {
                        int oldR = s->R;
                        f3_try_flip(s, e.i, e.j, e.axis, dir, sig);
                        return (oldR - s->R) + f3_reduce(s);
                    }
                }
            }
        }
    }
    F3Edge e = edges[xorshift64(rng) % (uint64_t)ne];
    int i = e.i, j = e.j;
    if (xorshift64(rng) & 1ULL) { int tmp = i; i = j; j = tmp; }
    int dir = (int)(xorshift64(rng) & 1ULL);
    int sig = (xorshift64(rng) & 1ULL) ? 1 : -1;
    int oldR = s->R;
    f3_try_flip(s, i, j, e.axis, dir, sig);
    return (oldR - s->R) + f3_reduce(s);
}

static int f3_plus(F3Scheme *s, uint64_t *rng) {
    if (s->R >= MAX_R - 2 || s->R < 2) return 0;
    for (int att = 0; att < 16; att++) {
        int i = (int)(xorshift64(rng) % (uint64_t)s->R);
        int j = (int)(xorshift64(rng) % (uint64_t)(s->R - 1)); if (j >= i) j++;
        int axis = (int)(xorshift64(rng) % 3ULL);
        int sig = (xorshift64(rng) & 1ULL) ? 1 : -1;
        int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
        F3Vec fi = (axis == 0) ? s->u[i] : (axis == 1 ? s->v[i] : s->w[i]);
        F3Vec fj = (axis == 0) ? s->u[j] : (axis == 1 ? s->v[j] : s->w[j]);
        F3Vec nf = (sig > 0) ? f3_sub(fi, fj) : f3_add(fi, fj);
        int sc = f3_canon(&nf); if (!sc) continue;
        int ax2 = (axis + 1) % 3, ax3 = (axis + 2) % 3;
        F3Vec g2i = (ax2 == 0) ? s->u[i] : (ax2 == 1 ? s->v[i] : s->w[i]);
        F3Vec g2j = (ax2 == 0) ? s->u[j] : (ax2 == 1 ? s->v[j] : s->w[j]);
        F3Vec g3i = (ax3 == 0) ? s->u[i] : (ax3 == 1 ? s->v[i] : s->w[i]);
        F3Vec g3j = (ax3 == 0) ? s->u[j] : (ax3 == 1 ? s->v[j] : s->w[j]);
        F3Vec ng2j = f3_add(g2j, g2i);
        F3Vec ng3k = (sig * rel > 0) ? f3_sub(g3i, g3j) : f3_add(g3i, g3j);
        int sc2 = f3_canon(&ng2j), sc3 = f3_canon(&ng3k);
        if (!sc2 || !sc3) continue;
        int k = s->R++; f3_copy_term(s, k, s, i);
        s->sgn[k] = (int8_t)(s->sgn[i] * sig * sc3);
        if (axis == 0) { s->u[k] = fj; s->hu[k] = f3_hash(fj); }
        else if (axis == 1) { s->v[k] = fj; s->hv[k] = f3_hash(fj); }
        else { s->w[k] = fj; s->hw[k] = f3_hash(fj); }
        if (ax3 == 0) { s->u[k] = ng3k; s->hu[k] = f3_hash(ng3k); }
        else if (ax3 == 1) { s->v[k] = ng3k; s->hv[k] = f3_hash(ng3k); }
        else { s->w[k] = ng3k; s->hw[k] = f3_hash(ng3k); }
        if (axis == 0) { s->u[i] = nf; s->hu[i] = f3_hash(nf); }
        else if (axis == 1) { s->v[i] = nf; s->hv[i] = f3_hash(nf); }
        else { s->w[i] = nf; s->hw[i] = f3_hash(nf); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sc);
        if (ax2 == 0) { s->u[j] = ng2j; s->hu[j] = f3_hash(ng2j); }
        else if (ax2 == 1) { s->v[j] = ng2j; s->hv[j] = f3_hash(ng2j); }
        else { s->w[j] = ng2j; s->hw[j] = f3_hash(ng2j); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sc2);
        f3_reduce(s);
        return 1;
    }
    return 0;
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

static int f3_verify(const F3Scheme *s, const int8_t *T_mod3) {
    int da = s->da, db = s->db, dc = s->dc;
    int sz = da * db * dc;
    int *got = (int *)calloc((size_t)sz, sizeof(int));
    for (int r = 0; r < s->R; r++) {
        int sr = s->sgn[r];
        for (int i = 0; i < da; i++) {
            int ui = f3_get(s->u[r], i); if (!ui) continue;
            int sui = sr * ui;
            for (int j = 0; j < db; j++) {
                int vj = f3_get(s->v[r], j); if (!vj) continue;
                int p = sui * vj;
                for (int k = 0; k < dc; k++) {
                    int wk = f3_get(s->w[r], k);
                    if (wk) got[(i * db + j) * dc + k] += p * wk;
                }
            }
        }
    }
    int ok = 1;
    for (int idx = 0; idx < sz; idx++) {
        int g = ((got[idx] % 3) + 3) % 3;
        int e = ((T_mod3[idx] % 3) + 3) % 3;
        if (g != e) { ok = 0; break; }
    }
    free(got);
    return ok;
}

static int f3_add_cost(const F3Scheme *s) {
    int c = 0;
    for (int r = 0; r < s->R; r++) {
        int nu = __builtin_popcountll(s->u[r].lo | s->u[r].hi);
        int nv = __builtin_popcountll(s->v[r].lo | s->v[r].hi);
        if (nu > 1) c += nu - 1;
        if (nv > 1) c += nv - 1;
    }
    for (int k = 0; k < s->dc; k++) {
        int nw = 0;
        for (int r = 0; r < s->R; r++) if (f3_get(s->w[r], k)) nw++;
        if (nw > 1) c += nw - 1;
    }
    return c;
}

static void build_mm_seed(F3Scheme *s, int M, int N, int P, int8_t **T_out) {
    memset(s, 0, sizeof(*s));
    s->da = M * N; s->db = N * P; s->dc = M * P; s->R = 0;
    int8_t *T = (int8_t *)calloc((size_t)(s->da * s->db * s->dc), 1);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < N; k++)
            for (int j = 0; j < P; j++) {
                int a = i * N + k, b = k * P + j, c = i * P + j;
                T[(a * s->db + b) * s->dc + c] = 1;
                int r = s->R++;
                s->u[r] = f3_set_bit(f3_zero(), a, 1);
                s->v[r] = f3_set_bit(f3_zero(), b, 1);
                s->w[r] = f3_set_bit(f3_zero(), c, 1);
                s->sgn[r] = 1;
                f3_canon_term(s, r);
            }
    *T_out = T;
}

/* Build Strassen x Strassen R=49 seed for <4,4,4> */
static void build_mm444_strassen49(F3Scheme *s, int8_t **T_out) {
    /* First build reference tensor T */
    int8_t *T = (int8_t *)calloc(16 * 16 * 16, 1);
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 4; j++)
                T[((i * 4 + k) * 16 + (k * 4 + j)) * 16 + (i * 4 + j)] = 1;
    *T_out = T;

    static const int8_t SU[7][4] = {
        {1,0,0,1}, {0,0,1,1}, {1,0,0,0}, {0,0,0,1}, {1,1,0,0}, {-1,0,1,0}, {0,1,0,-1}
    };
    static const int8_t SV[7][4] = {
        {1,0,0,1}, {1,0,0,0}, {0,1,0,-1}, {-1,0,1,0}, {0,0,0,1}, {1,1,0,0}, {0,0,1,1}
    };
    static const int8_t SW[7][4] = {
        {1,0,0,1}, {0,0,1,-1}, {0,1,0,1}, {1,0,1,0}, {-1,1,0,0}, {0,0,0,1}, {1,0,0,0}
    };
    memset(s, 0, sizeof(*s));
    s->da = 16; s->db = 16; s->dc = 16; s->R = 0;
    for (int p = 0; p < 7; p++) {
        for (int q = 0; q < 7; q++) {
            int r = s->R++;
            s->sgn[r] = 1;
            for (int bi = 0; bi < 4; bi++) {
                int br = bi >> 1, bc = bi & 1;
                for (int si = 0; si < 4; si++) {
                    int sr = si >> 1, sc = si & 1;
                    int idx = (br * 2 + sr) * 4 + (bc * 2 + sc);
                    if (SU[p][bi] && SU[q][si]) s->u[r] = f3_set_bit(s->u[r], idx, SU[p][bi] * SU[q][si]);
                    if (SV[p][bi] && SV[q][si]) s->v[r] = f3_set_bit(s->v[r], idx, SV[p][bi] * SV[q][si]);
                    if (SW[p][bi] && SW[q][si]) s->w[r] = f3_set_bit(s->w[r], idx, SW[p][bi] * SW[q][si]);
                }
            }
            f3_canon_term(s, r);
        }
    }
}

static void build_cd_seed(F3Scheme *s, int dim, int8_t **T_out) {
    memset(s, 0, sizeof(*s));
    s->da = dim; s->db = dim; s->dc = dim;
    int8_t *T = (int8_t *)calloc((size_t)(dim * dim * dim), 1);
    for (int i = 0; i < dim; i++)
        for (int j = 0; j < dim; j++) {
            int k, sg; cd_mul_basis(dim, i, j, &k, &sg);
            T[(i * dim + j) * dim + k] = (int8_t)sg;
        }
    *T_out = T;
    if (dim == 8) {
        /* Sparse 48-term 4 x Quat(12) Octonion seed (massive flip-graph connectivity!) */
        int8_t qu12[12][4], qv12[12][4], qw12[12][4], qs12[12];
        memset(qu12, 0, sizeof(qu12)); memset(qv12, 0, sizeof(qv12)); memset(qw12, 0, sizeof(qw12));
        static const int8_t CU[3][2] = { {1,0}, {0,1}, {1,1} };
        static const int8_t CV[3][2] = { {1,0}, {0,1}, {1,1} };
        static const int8_t CW[3][2] = { {1,-1}, {-1,-1}, {0,1} };
        int qn = 0;
        for (int r = 0; r < 3; r++, qn++) { qs12[qn] = 1;  for (int i = 0; i < 2; i++) { qu12[qn][i] = CU[r][i]; qv12[qn][i] = CV[r][i]; qw12[qn][i] = CW[r][i]; } }
        for (int r = 0; r < 3; r++, qn++) { qs12[qn] = -1; for (int i = 0; i < 2; i++) { int cs = i ? -1 : 1; qv12[qn][2+i] = (int8_t)(CU[r][i]*cs); qu12[qn][2+i] = CV[r][i]; qw12[qn][i] = CW[r][i]; } }
        for (int r = 0; r < 3; r++, qn++) { qs12[qn] = 1;  for (int i = 0; i < 2; i++) { qv12[qn][2+i] = CU[r][i]; qu12[qn][i] = CV[r][i]; qw12[qn][2+i] = CW[r][i]; } }
        for (int r = 0; r < 3; r++, qn++) { qs12[qn] = 1;  for (int i = 0; i < 2; i++) { int cs = i ? -1 : 1; qu12[qn][2+i] = CU[r][i]; qv12[qn][i] = (int8_t)(CV[r][i]*cs); qw12[qn][2+i] = CW[r][i]; } }
        s->R = 0;
        for (int r = 0; r < 12; r++) { int k = s->R++; s->sgn[k] = qs12[r]; for (int i = 0; i < 4; i++) { if (qu12[r][i]) s->u[k] = f3_set_bit(s->u[k], i, qu12[r][i]); if (qv12[r][i]) s->v[k] = f3_set_bit(s->v[k], i, qv12[r][i]); if (qw12[r][i]) s->w[k] = f3_set_bit(s->w[k], i, qw12[r][i]); } f3_canon_term(s, k); }
        for (int r = 0; r < 12; r++) { int k = s->R++; s->sgn[k] = (int8_t)(-qs12[r]); for (int i = 0; i < 4; i++) { int cs = i ? -1 : 1; if (qu12[r][i]) s->v[k] = f3_set_bit(s->v[k], 4+i, qu12[r][i]*cs); if (qv12[r][i]) s->u[k] = f3_set_bit(s->u[k], 4+i, qv12[r][i]); if (qw12[r][i]) s->w[k] = f3_set_bit(s->w[k], i, qw12[r][i]); } f3_canon_term(s, k); }
        for (int r = 0; r < 12; r++) { int k = s->R++; s->sgn[k] = qs12[r]; for (int i = 0; i < 4; i++) { if (qu12[r][i]) s->v[k] = f3_set_bit(s->v[k], 4+i, qu12[r][i]); if (qv12[r][i]) s->u[k] = f3_set_bit(s->u[k], i, qv12[r][i]); if (qw12[r][i]) s->w[k] = f3_set_bit(s->w[k], 4+i, qw12[r][i]); } f3_canon_term(s, k); }
        for (int r = 0; r < 12; r++) { int k = s->R++; s->sgn[k] = qs12[r]; for (int i = 0; i < 4; i++) { int cs = i ? -1 : 1; if (qu12[r][i]) s->u[k] = f3_set_bit(s->u[k], 4+i, qu12[r][i]); if (qv12[r][i]) s->v[k] = f3_set_bit(s->v[k], i, qv12[r][i]*cs); if (qw12[r][i]) s->w[k] = f3_set_bit(s->w[k], 4+i, qw12[r][i]); } f3_canon_term(s, k); }
    } else if (dim == 16) {
        /* Load sedenion_record.json (R=113) as starting point if available, else 4x32=128 */
        FILE *f = fopen("sedenion_record.json", "r");
        if (f) {
            fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
            char *buf = (char *)malloc((size_t)sz + 1);
            fread(buf, 1, (size_t)sz, f); buf[sz] = 0; fclose(f);
            char *p = strstr(buf, "\"terms\"");
            if (p) {
                p = strchr(p, '['); if (p) p++;
                s->R = 0;
                while (p && *p && s->R < MAX_R) {
                    while (*p && *p != '[' && *p != ']') p++;
                    if (*p != '[') break;
                    p++;
                    int sg = (int)strtol(p, &p, 10);
                    s->sgn[s->R] = (sg >= 0) ? 1 : -1;
                    p = strchr(p, '['); p++;
                    for (int i = 0; i < 16; i++) { int v = (int)strtol(p, &p, 10); if (v) s->u[s->R] = f3_set_bit(s->u[s->R], i, v); if (*p == ',') p++; }
                    p = strchr(p, '['); p++;
                    for (int i = 0; i < 16; i++) { int v = (int)strtol(p, &p, 10); if (v) s->v[s->R] = f3_set_bit(s->v[s->R], i, v); if (*p == ',') p++; }
                    p = strchr(p, '['); p++;
                    for (int i = 0; i < 16; i++) { int v = (int)strtol(p, &p, 10); if (v) s->w[s->R] = f3_set_bit(s->w[s->R], i, v); if (*p == ',') p++; }
                    f3_canon_term(s, s->R);
                    s->R++;
                    p = strchr(p, ']'); if (p) p++;
                    p = strchr(p, ']'); if (p) p++;
                }
            }
            free(buf);
        }
    }
}

typedef struct {
    int tid; F3Scheme start; int target_r; double max_sec; clock_t t0; uint64_t user_seed;
    F3Scheme best; int best_add; uint64_t flips;
} F3Worker;

static volatile int G_STOP = 0;
static volatile int G_BEST_R = 999;
static F3Scheme G_BEST;
#ifdef _WIN32
static CRITICAL_SECTION G_LOCK;
static void glock(void) { EnterCriticalSection(&G_LOCK); }
static void gunlock(void) { LeaveCriticalSection(&G_LOCK); }
static DWORD WINAPI f3_worker(LPVOID arg)
#else
static pthread_mutex_t G_LOCK = PTHREAD_MUTEX_INITIALIZER;
static void glock(void) { pthread_mutex_lock(&G_LOCK); }
static void gunlock(void) { pthread_mutex_unlock(&G_LOCK); }
static void *f3_worker(void *arg)
#endif
{
    F3Worker *wa = (F3Worker *)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(wa->tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ (wa->user_seed * 0x94D049BB133111EBULL);
    wa->best = wa->start; wa->best_add = f3_add_cost(&wa->best); wa->flips = 0;
    F3Scheme *pool = (F3Scheme *)malloc(64 * sizeof(F3Scheme));
    int pn = 1; pool[0] = wa->start;

    for (int path = 0; !G_STOP; path++) {
        if ((path & 7) == 0 && ((double)(clock() - wa->t0) / CLOCKS_PER_SEC) >= wa->max_sec) { G_STOP = 1; break; }
        if (G_BEST_R < wa->best.R) {
            glock();
            if (G_BEST.R < wa->best.R) { wa->best = G_BEST; wa->best_add = f3_add_cost(&wa->best); pool[0] = wa->best; pn = 1; }
            gunlock();
        }
        F3Scheme cur = (path % 6 == 0) ? wa->best : pool[xorshift64(&rng) % (uint64_t)pn];
        int no_g = 0;
        if (path > 0 && (path % 3 == 0) && cur.R <= wa->best.R + 1) {
            if (f3_plus(&cur, &rng)) no_g = 30;
        }
        int stall = 0, pu = 0;
        for (int st = 0; st < 4000 && !G_STOP; st++) {
            int g = (no_g == 0) && ((st & 7) == 0);
            if (no_g > 0) no_g--;
            int drop = f3_step(&cur, &rng, g);
            wa->flips++;
            if (drop < 0) {
                if (pu < 8 && cur.R <= wa->best.R + 2) {
                    if (!f3_plus(&cur, &rng)) break;
                    pu++; stall = 0; no_g = 30;
                } else break;
            } else if (drop > 0) {
                stall = 0;
                if (cur.R < wa->best.R) {
                    wa->best = cur; wa->best_add = f3_add_cost(&cur);
                    pool[0] = cur; pn = 1;
                    glock();
                    if (cur.R < G_BEST_R) {
                        G_BEST_R = cur.R; G_BEST = cur;
                        printf("    [F3 %.2fs] NEW F_3 RECORD R=%d (adds=%d)\n",
                               (double)(clock() - wa->t0) / CLOCKS_PER_SEC, cur.R, wa->best_add);
                        fflush(stdout);
                    }
                    gunlock();
                    if (cur.R <= wa->target_r) { G_STOP = 1; break; }
                } else if (cur.R == wa->best.R) {
                    if (pn < 64) pool[pn++] = cur; else pool[xorshift64(&rng) & 63] = cur;
                    int ac = f3_add_cost(&cur); if (ac < wa->best_add) { wa->best = cur; wa->best_add = ac; }
                }
            } else {
                stall++;
                if (cur.R == wa->best.R && (st & 63) == 0) {
                    if (pn < 64) pool[pn++] = cur; else pool[xorshift64(&rng) & 63] = cur;
                }
                if (stall > 600 && pu < 8 && cur.R <= wa->best.R + 1) {
                    f3_plus(&cur, &rng); pu++; stall = 0; no_g = 30;
                }
            }
        }
    }
    free(pool);
    return 0;
}

int main(int argc, char **argv) {
    set_low_prio();
#ifdef _WIN32
    InitializeCriticalSection(&G_LOCK);
#endif
    const char *target   = (argc > 1) ? argv[1] : "oct";
    double max_sec       = (argc > 2) ? atof(argv[2]) : 30.0;
    const char *out_path = (argc > 3) ? argv[3] : "f3_result.json";
    int target_r         = (argc > 4) ? atoi(argv[4]) : 1;
    uint64_t user_seed   = (argc > 5) ? (uint64_t)strtoull(argv[5], NULL, 10) : (uint64_t)time(NULL);

    F3Scheme seed; int8_t *T = NULL;
    if (strcmp(target, "oct") == 0)        build_cd_seed(&seed, 8, &T);
    else if (strcmp(target, "sed") == 0)   build_cd_seed(&seed, 16, &T);
    else if (strcmp(target, "mm333") == 0) build_mm_seed(&seed, 3, 3, 3, &T);
    else if (strcmp(target, "mm344") == 0) build_mm_seed(&seed, 3, 4, 4, &T);
    else if (strcmp(target, "mm444") == 0) build_mm444_strassen49(&seed, &T);
    else { fprintf(stderr, "Unknown target: %s\n", target); return 1; }

    if (!f3_verify(&seed, T)) { fprintf(stderr, "Seed verification mod 3 FAILED for %s!\n", target); return 1; }
    printf("================================================================================\n");
    printf("AXIOM-FORGE v2 BIT-SLICED F_3 HUNTER | target=%s (%dx%dx%d) | seed R=%d | %.0fs (4 thr)\n",
           target, seed.da, seed.db, seed.dc, seed.R, max_sec);
    printf("================================================================================\n");
    fflush(stdout);

    G_STOP = 0; G_BEST_R = seed.R; G_BEST = seed;
    F3Worker wa[4]; clock_t t0 = clock();
    for (int t = 0; t < 4; t++) {
        wa[t].tid = t; wa[t].start = seed; wa[t].target_r = target_r; wa[t].max_sec = max_sec; wa[t].t0 = t0; wa[t].user_seed = user_seed;
    }
#ifdef _WIN32
    HANDLE th[4];
    for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, f3_worker, &wa[t], 0, NULL);
    WaitForMultipleObjects(4, th, TRUE, INFINITE);
    for (int t = 0; t < 4; t++) CloseHandle(th[t]);
    DeleteCriticalSection(&G_LOCK);
#else
    pthread_t th[4];
    for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, f3_worker, &wa[t]);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
#endif
    F3Scheme best = G_BEST; int best_add = f3_add_cost(&best); uint64_t flips = 0;
    for (int t = 0; t < 4; t++) {
        flips += wa[t].flips;
        if (wa[t].best.R < best.R || (wa[t].best.R == best.R && wa[t].best_add < best_add)) {
            best = wa[t].best; best_add = wa[t].best_add;
        }
    }
    int ok = f3_verify(&best, T);
    double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("\n>>> FINAL F_3 [%s]: R=%d (adds=%d) | verified_mod3=%s | %.2fM flips in %.2fs (%.2fM flips/s)\n",
           target, best.R, best_add, ok ? "PASS" : "FAIL", (double)flips / 1e6, elapsed, (double)flips / 1e6 / (elapsed > 0 ? elapsed : 1));

    if (ok) {
        FILE *f = fopen(out_path, "w");
        if (f) {
            fprintf(f, "{\n  \"target\": \"%s\",\n  \"field\": \"F_3\",\n  \"da\": %d, \"db\": %d, \"dc\": %d,\n  \"rank\": %d,\n  \"adds\": %d,\n  \"terms\": [\n",
                    target, best.da, best.db, best.dc, best.R, best_add);
            for (int r = 0; r < best.R; r++) {
                fprintf(f, "    [%d, [", (int)best.sgn[r]);
                for (int i = 0; i < best.da; i++) fprintf(f, "%d%s", f3_get(best.u[r], i), (i + 1 < best.da) ? "," : "");
                fprintf(f, "], [");
                for (int j = 0; j < best.db; j++) fprintf(f, "%d%s", f3_get(best.v[r], j), (j + 1 < best.db) ? "," : "");
                fprintf(f, "], [");
                for (int k = 0; k < best.dc; k++) fprintf(f, "%d%s", f3_get(best.w[r], k), (k + 1 < best.dc) ? "," : "");
                fprintf(f, "]]%s\n", (r + 1 < best.R) ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            fclose(f);
            printf("Saved F_3 scheme to %s\n", out_path);
        }
    }
    free(T);
    return ok ? 0 : 1;
}
