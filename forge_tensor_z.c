/*
 * AXIOM-FORGE FRONTIER C: Native Desktop Characteristic-0 (Signed Integer Z, {-1,0,+1})
 * Bilinear Tensor-Rank & Additive-Complexity Discoverer (forge_tensor_z.c)
 *
 * Implements high-speed Signed Flip-Graph + Plus-Transition + Additive-Complexity Search over Z
 * (exact over ALL commutative rings: R, C, FP32, FP64, INT64, prime fields F_p, and block matrices!).
 *
 * Strictly capped at <= 4 threads at BELOW_NORMAL_PRIORITY_CLASS (0% GPU).
 *
 * Build:
 *   gcc -O3 -march=native forge_tensor_z.c -o forge_tensor_z -lpthread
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

#define MAX_R   80
#define MAX_DIM 20 /* covers 4x4=16, 3x4=12, octonions=8, dual-quaternions=8, complex 2x2=8! */

typedef struct {
    int R;
    int da, db, dc;
    int8_t u[MAX_R][MAX_DIM];
    int8_t v[MAX_R][MAX_DIM];
    int8_t w[MAX_R][MAX_DIM];
    int8_t sgn[MAX_R]; /* +1 or -1; u, v, w are canonicalized so first nonzero entry > 0! */
    uint64_t hu[MAX_R];
    uint64_t hv[MAX_R];
    uint64_t hw[MAX_R];
} ZScheme;

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t hash_vec(const int8_t *a, int d) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < d; i++) {
        h ^= (uint8_t)a[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline int vec_eq(const int8_t *a, const int8_t *b, int d) {
    return memcmp(a, b, (size_t)d) == 0;
}

/* Canonicalize vector a[0..d-1] so its first non-zero entry is > 0.
 * Returns 0 if zero vector, +1 if kept, -1 if negated. Also checks max |val| <= max_c. */
static inline int canon_vec(int8_t *a, int d, int max_c, int *overflow_out) {
    int first = 0;
    int ov = 0;
    for (int i = 0; i < d; i++) {
        int v = a[i];
        if (v != 0) {
            if (first == 0) first = (v > 0) ? 1 : -1;
            int av = (v < 0) ? -v : v;
            if (av > max_c) ov = 1;
        }
    }
    if (overflow_out) *overflow_out = ov;
    if (first == 0) return 0;
    if (first < 0) {
        for (int i = 0; i < d; i++) a[i] = (int8_t)(-a[i]);
    }
    return first;
}

static inline int canon_term(ZScheme *s, int r, int max_c) {
    int ov1 = 0, ov2 = 0, ov3 = 0;
    int su = canon_vec(s->u[r], s->da, max_c, &ov1);
    if (su == 0) return 0;
    int sv = canon_vec(s->v[r], s->db, max_c, &ov2);
    if (sv == 0) return 0;
    int sw = canon_vec(s->w[r], s->dc, max_c, &ov3);
    if (sw == 0) return 0;
    if (ov1 || ov2 || ov3) return -1; /* coefficient bound exceeded */
    s->sgn[r] = (int8_t)(s->sgn[r] * su * sv * sw);
    s->hu[r] = hash_vec(s->u[r], s->da);
    s->hv[r] = hash_vec(s->v[r], s->db);
    s->hw[r] = hash_vec(s->w[r], s->dc);
    return 1;
}

static inline void copy_term(ZScheme *dst, int di, const ZScheme *src, int si) {
    memcpy(dst->u[di], src->u[si], (size_t)src->da);
    memcpy(dst->v[di], src->v[si], (size_t)src->db);
    memcpy(dst->w[di], src->w[si], (size_t)src->dc);
    dst->sgn[di] = src->sgn[si];
    dst->hu[di]  = src->hu[si];
    dst->hv[di]  = src->hv[si];
    dst->hw[di]  = src->hw[si];
}

/* Exact tensor check over Z (int32 accumulators — ZERO overflow!) */
static int verify_zscheme(const ZScheme *s, const int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    int32_t got[MAX_DIM][MAX_DIM][MAX_DIM];
    memset(got, 0, sizeof(got));
    for (int r = 0; r < s->R; r++) {
        int32_t sr = s->sgn[r];
        for (int i = 0; i < s->da; i++) {
            int32_t ui = s->u[r][i];
            if (!ui) continue;
            int32_t sui = sr * ui;
            for (int j = 0; j < s->db; j++) {
                int32_t vj = s->v[r][j];
                if (!vj) continue;
                int32_t p = sui * vj;
                for (int k = 0; k < s->dc; k++) {
                    int32_t wk = s->w[r][k];
                    if (wk) got[i][j][k] += p * wk;
                }
            }
        }
    }
    for (int i = 0; i < s->da; i++)
        for (int j = 0; j < s->db; j++)
            for (int k = 0; k < s->dc; k++)
                if (got[i][j][k] != T[i][j][k]) return 0;
    return 1;
}

/* Naive addition count (upper bound before CSE) */
static int zscheme_add_cost(const ZScheme *s) {
    int cost = 0;
    for (int r = 0; r < s->R; r++) {
        int nu = 0, nv = 0;
        for (int i = 0; i < s->da; i++) if (s->u[r][i]) nu++;
        for (int j = 0; j < s->db; j++) if (s->v[r][j]) nv++;
        if (nu > 1) cost += nu - 1;
        if (nv > 1) cost += nv - 1;
    }
    for (int k = 0; k < s->dc; k++) {
        int nw = 0;
        for (int r = 0; r < s->R; r++) if (s->w[r][k]) nw++;
        if (nw > 1) cost += nw - 1;
    }
    return cost;
}

static int zscheme_max_abs(const ZScheme *s) {
    int m = 0;
    for (int r = 0; r < s->R; r++) {
        for (int i = 0; i < s->da; i++) { int a = abs(s->u[r][i]); if (a > m) m = a; }
        for (int j = 0; j < s->db; j++) { int a = abs(s->v[r][j]); if (a > m) m = a; }
        for (int k = 0; k < s->dc; k++) { int a = abs(s->w[r][k]); if (a > m) m = a; }
    }
    return m;
}

/* Drop zero terms and merge any pair matching in >=2 canonical factors (exact rank reduction!).
 * Only merges if resulting coefficient stays within max_c! */
static int reduce_zscheme(ZScheme *s, int max_c) {
    int dropped = 0;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < s->R && !changed; i++) {
            for (int j = i + 1; j < s->R; j++) {
                int eq_u = (s->hu[i] == s->hu[j]) && vec_eq(s->u[i], s->u[j], s->da);
                int eq_v = (s->hv[i] == s->hv[j]) && vec_eq(s->v[i], s->v[j], s->db);
                int eq_w = (s->hw[i] == s->hw[j]) && vec_eq(s->w[i], s->w[j], s->dc);
                if (eq_u + eq_v + eq_w < 2) continue;

                /* sgn[i] * ui * vi * wi + sgn[j] * uj * vj * wj */
                int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
                int8_t tmp[MAX_DIM];
                int d, axis;
                if (!eq_u)      { axis = 0; d = s->da; for (int t = 0; t < d; t++) tmp[t] = (int8_t)(s->u[i][t] + rel * s->u[j][t]); }
                else if (!eq_v) { axis = 1; d = s->db; for (int t = 0; t < d; t++) tmp[t] = (int8_t)(s->v[i][t] + rel * s->v[j][t]); }
                else            { axis = 2; d = s->dc; for (int t = 0; t < d; t++) tmp[t] = (int8_t)(s->w[i][t] + rel * s->w[j][t]); }

                int ov = 0;
                int sc = canon_vec(tmp, d, max_c, &ov);
                if (ov) continue; /* keep separate if merge exceeds coefficient bound */

                /* Remove term j */
                s->R--;
                if (j < s->R) copy_term(s, j, s, s->R);
                dropped++;

                if (sc == 0) {
                    /* Exact cancellation — BOTH terms vanish! Rank drops by 2! */
                    s->R--;
                    if (i < s->R) copy_term(s, i, s, s->R);
                    dropped++;
                } else {
                    if (axis == 0)      { memcpy(s->u[i], tmp, (size_t)d); s->hu[i] = hash_vec(tmp, d); }
                    else if (axis == 1) { memcpy(s->v[i], tmp, (size_t)d); s->hv[i] = hash_vec(tmp, d); }
                    else                { memcpy(s->w[i], tmp, (size_t)d); s->hw[i] = hash_vec(tmp, d); }
                    s->sgn[i] = (int8_t)(s->sgn[i] * sc);
                }
                changed = 1;
                break;
            }
        }
    }
    return dropped;
}

/* =========================================================================
 * SIGNED EXACT FLIP OVER Z:
 * Suppose two terms (i, j) share canonical factor on `axis` (say u_i == u_j).
 * Let rel = sgn[i] * sgn[j] in {+1, -1}.
 * Then sgn[i]*(u*vi*wi + rel*u*vj*wj):
 * For choice of non-shared axis (swap v/w) and choice of sig in {+1, -1}:
 *   vi' = vi + sig * vj   (keep wi)
 *   wj' = wj - rel * sig * wi  (keep vj)
 * CHECK:
 *   sgn[i] * u * (vi + sig*vj) * wi + sgn[j] * u * vj * (wj - rel*sig*wi)
 *   cross terms = sgn[i]*sig*(u*vj*wi) - sgn[j]*rel*sig*(u*vj*wi)
 *   since sgn[j]*rel = sgn[j]*(sgn[i]*sgn[j]) = sgn[i], cross terms CANCEL IDENTICALLY!
 * ========================================================================= */
typedef struct { uint8_t i, j, axis; } ZEdge;

static int try_signed_flip(ZScheme *s, int i, int j, int axis, int dir, int sig, int max_c) {
    int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;
    int8_t na[MAX_DIM], nb[MAX_DIM];
    int da, db;
    /* Let a be the factor updated on term i, b be the factor updated on term j */
    int ax_a, ax_b;
    if (axis == 0) { ax_a = dir ? 2 : 1; ax_b = dir ? 1 : 2; }
    else if (axis == 1) { ax_a = dir ? 2 : 0; ax_b = dir ? 0 : 2; }
    else { ax_a = dir ? 1 : 0; ax_b = dir ? 0 : 1; }

    const int8_t *ai = (ax_a == 0) ? s->u[i] : (ax_a == 1 ? s->v[i] : s->w[i]);
    const int8_t *aj = (ax_a == 0) ? s->u[j] : (ax_a == 1 ? s->v[j] : s->w[j]);
    const int8_t *bi = (ax_b == 0) ? s->u[i] : (ax_b == 1 ? s->v[i] : s->w[i]);
    const int8_t *bj = (ax_b == 0) ? s->u[j] : (ax_b == 1 ? s->v[j] : s->w[j]);
    da = (ax_a == 0) ? s->da : (ax_a == 1 ? s->db : s->dc);
    db = (ax_b == 0) ? s->da : (ax_b == 1 ? s->db : s->dc);

    for (int t = 0; t < da; t++) na[t] = (int8_t)(ai[t] + sig * aj[t]);
    for (int t = 0; t < db; t++) nb[t] = (int8_t)(bj[t] - rel * sig * bi[t]);

    int ova = 0, ovb = 0;
    int sa = canon_vec(na, da, max_c, &ova);
    int sb = canon_vec(nb, db, max_c, &ovb);
    if (ova || ovb) return 0;

    /* Commit flip! (Handle exact zeroing of term i or j cleanly!) */
    if (sa == 0 && sb == 0) {
        /* Both vanished! Remove higher index first */
        int hi = (i > j) ? i : j, lo = (i > j) ? j : i;
        s->R--; if (hi < s->R) copy_term(s, hi, s, s->R);
        s->R--; if (lo < s->R) copy_term(s, lo, s, s->R);
        return 2;
    }
    if (sa == 0) {
        /* Update term j first, then remove term i */
        if (ax_b == 0)      { memcpy(s->u[j], nb, (size_t)db); s->hu[j] = hash_vec(nb, db); }
        else if (ax_b == 1) { memcpy(s->v[j], nb, (size_t)db); s->hv[j] = hash_vec(nb, db); }
        else                { memcpy(s->w[j], nb, (size_t)db); s->hw[j] = hash_vec(nb, db); }
        s->sgn[j] = (int8_t)(s->sgn[j] * sb);
        s->R--; if (i < s->R) copy_term(s, i, s, s->R);
        return 2;
    }
    if (sb == 0) {
        if (ax_a == 0)      { memcpy(s->u[i], na, (size_t)da); s->hu[i] = hash_vec(na, da); }
        else if (ax_a == 1) { memcpy(s->v[i], na, (size_t)da); s->hv[i] = hash_vec(na, da); }
        else                { memcpy(s->w[i], na, (size_t)da); s->hw[i] = hash_vec(na, da); }
        s->sgn[i] = (int8_t)(s->sgn[i] * sa);
        s->R--; if (j < s->R) copy_term(s, j, s, s->R);
        return 2;
    }

    if (ax_a == 0)      { memcpy(s->u[i], na, (size_t)da); s->hu[i] = hash_vec(na, da); }
    else if (ax_a == 1) { memcpy(s->v[i], na, (size_t)da); s->hv[i] = hash_vec(na, da); }
    else                { memcpy(s->w[i], na, (size_t)da); s->hw[i] = hash_vec(na, da); }
    s->sgn[i] = (int8_t)(s->sgn[i] * sa);

    if (ax_b == 0)      { memcpy(s->u[j], nb, (size_t)db); s->hu[j] = hash_vec(nb, db); }
    else if (ax_b == 1) { memcpy(s->v[j], nb, (size_t)db); s->hv[j] = hash_vec(nb, db); }
    else                { memcpy(s->w[j], nb, (size_t)db); s->hw[j] = hash_vec(nb, db); }
    s->sgn[j] = (int8_t)(s->sgn[j] * sb);
    return 1;
}

static int find_edges(const ZScheme *s, ZEdge *edges, int max_edges) {
    int n = 0;
    for (int i = 0; i < s->R; i++) {
        for (int j = i + 1; j < s->R; j++) {
            if (s->hu[i] == s->hu[j] && vec_eq(s->u[i], s->u[j], s->da)) {
                if (n < max_edges) { edges[n].i = (uint8_t)i; edges[n].j = (uint8_t)j; edges[n].axis = 0; n++; }
            }
            if (s->hv[i] == s->hv[j] && vec_eq(s->v[i], s->v[j], s->db)) {
                if (n < max_edges) { edges[n].i = (uint8_t)i; edges[n].j = (uint8_t)j; edges[n].axis = 1; n++; }
            }
            if (s->hw[i] == s->hw[j] && vec_eq(s->w[i], s->w[j], s->dc)) {
                if (n < max_edges) { edges[n].i = (uint8_t)i; edges[n].j = (uint8_t)j; edges[n].axis = 2; n++; }
            }
        }
    }
    return n;
}

/* Signed Plus-Transition over Z:
 * sgn[i]*ui*vi*wi + sgn[j]*uj*vj*wj
 * = sgn[i]*(ui - sig*uj)*vi*wi + sgn[j]*uj*(vj - rel*sig*vi)*wj + sgn[i]*sig*uj*vi*(wi + rel*wj)
 * WAIT — CHECK THAT IDENTITY FOR ALL sgn[i], sgn[j], sig in {+1,-1} with rel = sgn[i]*sgn[j]:
 *   Term 1: sgn[i]*ui*vi*wi - sgn[i]*sig*(uj*vi*wi)
 *   Term 2: sgn[j]*uj*vj*wj - sgn[j]*rel*sig*(uj*vi*wj)  [note sgn[j]*rel = sgn[i]!]
 *   Term 3: +sgn[i]*sig*(uj*vi*wi) + sgn[i]*sig*rel*(uj*vi*wj) -> Wait! We need +sgn[i]*sig*(uj*vi*wj)!
 *   So Term 3 is: sgn[i]*sig * uj * vi * (wi + wj) !!
 *   Let's re-verify:
 *   Term 1 cross: -sgn[i]*sig*(uj*vi*wi)
 *   Term 2 cross: -sgn[j]*rel*sig*(uj*vi*wj) = -sgn[i]*sig*(uj*vi*wj)
 *   Term 3:       +sgn[i]*sig*(uj*vi*wi) + sgn[i]*sig*(uj*vi*wj)
 *   SUM = sgn[i]*ui*vi*wi + sgn[j]*uj*vj*wj IDENTICALLY OVER Z!!
 */
static int do_signed_plus(ZScheme *s, uint64_t *rng, int max_c) {
    if (s->R >= MAX_R - 1 || s->R < 2) return 0;
    for (int tries = 0; tries < 24; tries++) {
        int i = (int)(xorshift64(rng) % (uint64_t)s->R);
        int j = (int)(xorshift64(rng) % (uint64_t)(s->R - 1));
        if (j >= i) j++;
        int axis = (int)(xorshift64(rng) % 3ULL);
        int sig = (xorshift64(rng) & 1ULL) ? 1 : -1;
        int rel = (s->sgn[i] == s->sgn[j]) ? 1 : -1;

        /* Permute (a,b,c) by axis */
        int ax0 = axis, ax1 = (axis + 1) % 3, ax2 = (axis + 2) % 3;
        int d0 = (ax0 == 0) ? s->da : (ax0 == 1 ? s->db : s->dc);
        int d1 = (ax1 == 0) ? s->da : (ax1 == 1 ? s->db : s->dc);
        int d2 = (ax2 == 0) ? s->da : (ax2 == 1 ? s->db : s->dc);

        const int8_t *a_i = (ax0 == 0) ? s->u[i] : (ax0 == 1 ? s->v[i] : s->w[i]);
        const int8_t *a_j = (ax0 == 0) ? s->u[j] : (ax0 == 1 ? s->v[j] : s->w[j]);
        const int8_t *b_i = (ax1 == 0) ? s->u[i] : (ax1 == 1 ? s->v[i] : s->w[i]);
        const int8_t *b_j = (ax1 == 0) ? s->u[j] : (ax1 == 1 ? s->v[j] : s->w[j]);
        const int8_t *c_i = (ax2 == 0) ? s->u[i] : (ax2 == 1 ? s->v[i] : s->w[i]);
        const int8_t *c_j = (ax2 == 0) ? s->u[j] : (ax2 == 1 ? s->v[j] : s->w[j]);

        int8_t na_i[MAX_DIM], nb_j[MAX_DIM], nc_k[MAX_DIM];
        for (int t = 0; t < d0; t++) na_i[t] = (int8_t)(a_i[t] - sig * a_j[t]);
        for (int t = 0; t < d1; t++) nb_j[t] = (int8_t)(b_j[t] - rel * sig * b_i[t]);
        for (int t = 0; t < d2; t++) nc_k[t] = (int8_t)(c_i[t] + c_j[t]);

        int ov0 = 0, ov1 = 0, ov2 = 0;
        int s0 = canon_vec(na_i, d0, max_c, &ov0);
        int s1 = canon_vec(nb_j, d1, max_c, &ov1);
        int s2 = canon_vec(nc_k, d2, max_c, &ov2);
        if (ov0 || ov1 || ov2) continue;

        /* Build new term k = (a_j, b_i, nc_k) with sign sgn[i]*sig*s2 */
        int k = s->R++;
        if (ax0 == 0)      { memcpy(s->u[k], a_j, (size_t)d0); s->hu[k] = hash_vec(a_j, d0); }
        else if (ax0 == 1) { memcpy(s->v[k], a_j, (size_t)d0); s->hv[k] = hash_vec(a_j, d0); }
        else               { memcpy(s->w[k], a_j, (size_t)d0); s->hw[k] = hash_vec(a_j, d0); }

        if (ax1 == 0)      { memcpy(s->u[k], b_i, (size_t)d1); s->hu[k] = hash_vec(b_i, d1); }
        else if (ax1 == 1) { memcpy(s->v[k], b_i, (size_t)d1); s->hv[k] = hash_vec(b_i, d1); }
        else               { memcpy(s->w[k], b_i, (size_t)d1); s->hw[k] = hash_vec(b_i, d1); }

        if (ax2 == 0)      { memcpy(s->u[k], nc_k, (size_t)d2); s->hu[k] = hash_vec(nc_k, d2); }
        else if (ax2 == 1) { memcpy(s->v[k], nc_k, (size_t)d2); s->hv[k] = hash_vec(nc_k, d2); }
        else               { memcpy(s->w[k], nc_k, (size_t)d2); s->hw[k] = hash_vec(nc_k, d2); }
        s->sgn[k] = (int8_t)(s->sgn[i] * sig * s2);

        /* Update term i and term j */
        if (ax0 == 0)      { memcpy(s->u[i], na_i, (size_t)d0); s->hu[i] = hash_vec(na_i, d0); }
        else if (ax0 == 1) { memcpy(s->v[i], na_i, (size_t)d0); s->hv[i] = hash_vec(na_i, d0); }
        else               { memcpy(s->w[i], na_i, (size_t)d0); s->hw[i] = hash_vec(na_i, d0); }
        s->sgn[i] = (int8_t)(s->sgn[i] * s0);

        if (ax1 == 0)      { memcpy(s->u[j], nb_j, (size_t)d1); s->hu[j] = hash_vec(nb_j, d1); }
        else if (ax1 == 1) { memcpy(s->v[j], nb_j, (size_t)d1); s->hv[j] = hash_vec(nb_j, d1); }
        else               { memcpy(s->w[j], nb_j, (size_t)d1); s->hw[j] = hash_vec(nb_j, d1); }
        s->sgn[j] = (int8_t)(s->sgn[j] * s1);

        /* Drop any zeroed terms cleanly (s0==0, s1==0, or s2==0) */
        for (int r = 0; r < s->R; ) {
            if (s->sgn[r] == 0) {
                s->R--;
                if (r < s->R) copy_term(s, r, s, s->R);
            } else {
                r++;
            }
        }
        reduce_zscheme(s, max_c);
        return 1;
    }
    return 0;
}

/* =========================================================================
 * TARGET BILINEAR TENSORS OVER EXACT Z ({-1, 0, +1})
 * ========================================================================= */
static void init_empty(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM], int da, int db, int dc) {
    memset(s, 0, sizeof(*s));
    memset(T, 0, sizeof(int32_t) * MAX_DIM * MAX_DIM * MAX_DIM);
    s->da = da; s->db = db; s->dc = dc;
}

static void add_term_raw(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM], int a, int b, int c, int8_t val) {
    T[a][b][c] += val;
    int r = s->R++;
    memset(s->u[r], 0, MAX_DIM);
    memset(s->v[r], 0, MAX_DIM);
    memset(s->w[r], 0, MAX_DIM);
    s->u[r][a] = 1;
    s->v[r][b] = 1;
    s->w[r][c] = 1;
    s->sgn[r] = (val > 0) ? 1 : -1;
    canon_term(s, r, 2);
}

static void build_matmul_z(int n, int m, int p, ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, n * m, m * p, n * p);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < m; k++)
            for (int j = 0; j < p; j++)
                add_term_raw(s, T, i * m + k, k * p + j, i * p + j, 1);
}

/* Complex 2x2 Matrix Multiplication C^{2x2} x C^{2x2} (8 real x 8 real -> 8 real; schoolbook 32, Strassen*Gauss 21!) */
static void build_cmm222(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 8, 8, 8);
    /* Re(A) at 0..3, Im(A) at 4..7; same for B, C */
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 2; k++)
            for (int j = 0; j < 2; j++) {
                int a = i * 2 + k, b = k * 2 + j, c = i * 2 + j;
                add_term_raw(s, T, a,     b,     c,      1); /* Re*Re -> +Re */
                add_term_raw(s, T, a + 4, b + 4, c,     -1); /* Im*Im -> -Re */
                add_term_raw(s, T, a,     b + 4, c + 4,  1); /* Re*Im -> +Im */
                add_term_raw(s, T, a + 4, b,     c + 4,  1); /* Im*Re -> +Im */
            }
}

/* Quaternion H (4x4->4, schoolbook 16 -> exact 8) */
static const int8_t QUAT_IDX[4][4] = {
    {0, 1, 2, 3},
    {1, 0, 3, 2},
    {2, 3, 0, 1},
    {3, 2, 1, 0}
};
static const int8_t QUAT_SGN[4][4] = {
    { 1,  1,  1,  1},
    { 1, -1,  1, -1},
    { 1, -1, -1,  1},
    { 1,  1, -1, -1}
};

static void build_quat(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 4, 4, 4);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            add_term_raw(s, T, i, j, QUAT_IDX[i][j], QUAT_SGN[i][j]);
}

/* Dual Quaternion H[e]/(e^2): (p + e*q)(r + e*s) = pr + e*(ps + qr) (8x8->8, schoolbook 48, naive 3*8=24!) */
static void build_dual_quat(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 8, 8, 8);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int c = QUAT_IDX[i][j];
            int8_t sg = QUAT_SGN[i][j];
            add_term_raw(s, T, i,     j,     c,     sg); /* p*r -> real */
            add_term_raw(s, T, i,     j + 4, c + 4, sg); /* p*s -> dual */
            add_term_raw(s, T, i + 4, j,     c + 4, sg); /* q*r -> dual */
        }
    }
}

/* Biquaternion C (x) H: (p + I*q)(r + I*s) = (pr - qs) + I*(ps + qr) (8x8->8, schoolbook 64, Gauss*Quat=24!) */
static void build_biquat(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 8, 8, 8);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int c = QUAT_IDX[i][j];
            int8_t sg = QUAT_SGN[i][j];
            add_term_raw(s, T, i,     j,     c,      sg);
            add_term_raw(s, T, i + 4, j + 4, c,     (int8_t)(-sg));
            add_term_raw(s, T, i,     j + 4, c + 4,  sg);
            add_term_raw(s, T, i + 4, j,     c + 4,  sg);
        }
    }
}

/* Cayley-Dickson Octonion (gamma=-1) or Split-Octonion (gamma=+1):
 * (p, q)(r, s) = (p*r + gamma * conj(s)*q, s*p + q*conj(r))
 * where conj(x0,x1,x2,x3) = (x0, -x1, -x2, -x3). */
static void build_octonion(int8_t gamma, ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 8, 8, 8);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int c = QUAT_IDX[i][j];
            int8_t sg = QUAT_SGN[i][j];
            int8_t conj_i = (i == 0) ? 1 : -1;
            int8_t conj_j = (j == 0) ? 1 : -1;
            /* p_i * r_j -> c (lo) */
            add_term_raw(s, T, i, j, c, sg);
            /* gamma * conj(s)_i * q_j -> c (lo): A index is q_j (j+4), B index is s_i (i+4)! */
            add_term_raw(s, T, j + 4, i + 4, c, (int8_t)(gamma * conj_i * sg));
            /* s_i * p_j -> c+4 (hi): A index is p_j (j), B index is s_i (i+4)! */
            add_term_raw(s, T, j, i + 4, c + 4, sg);
            /* q_i * conj(r)_j -> c+4 (hi): A index is q_i (i+4), B index is r_j (j)! */
            add_term_raw(s, T, i + 4, j, c + 4, (int8_t)(conj_j * sg));
        }
    }
}

/* Symmetric 3x3 (6 inputs) x General 3x3 (9 inputs) -> 3x3 (9 outputs) */
static void build_sym3_gen3(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    static const int sym_idx[3][3] = {{0,1,2},{1,3,4},{2,4,5}};
    init_empty(s, T, 6, 9, 9);
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 3; j++)
                add_term_raw(s, T, sym_idx[i][k], k * 3 + j, i * 3 + j, 1);
}

/* Symmetric 3x3 (6 inputs) x Symmetric 3x3 (6 inputs) -> 3x3 (9 outputs) */
static void build_sym3_sym3(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    static const int sym_idx[3][3] = {{0,1,2},{1,3,4},{2,4,5}};
    init_empty(s, T, 6, 6, 9);
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 3; j++)
                add_term_raw(s, T, sym_idx[i][k], sym_idx[k][j], i * 3 + j, 1);
}

/* Upper-Triangular 4x4 (10 inputs) x Upper-Triangular 4x4 (10 inputs) -> Upper-Triangular 4x4 (10 outputs, schoolbook=20) */
static void build_utri4(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    static const int uidx[4][4] = {
        { 0,  1,  2,  3},
        {-1,  4,  5,  6},
        {-1, -1,  7,  8},
        {-1, -1, -1,  9}
    };
    init_empty(s, T, 10, 10, 10);
    for (int i = 0; i < 4; i++)
        for (int k = i; k < 4; k++)
            for (int j = k; j < 4; j++)
                add_term_raw(s, T, uidx[i][k], uidx[k][j], uidx[i][j], 1);
}

/* Helper: embed a discovered small ZScheme `sub` (4x4->4 or 2x2->2) into `dst` with linear index maps & signs! */
static void embed_subscheme(ZScheme *dst, const ZScheme *sub,
                            const int *amap, const int8_t *asgn,
                            const int *bmap, const int8_t *bsgn,
                            const int *cmap, const int8_t *csgn,
                            int8_t global_sgn, int max_c) {
    for (int r = 0; r < sub->R; r++) {
        int dr = dst->R++;
        memset(dst->u[dr], 0, MAX_DIM);
        memset(dst->v[dr], 0, MAX_DIM);
        memset(dst->w[dr], 0, MAX_DIM);
        for (int i = 0; i < sub->da; i++) if (sub->u[r][i]) dst->u[dr][amap[i]] = (int8_t)(dst->u[dr][amap[i]] + sub->u[r][i] * asgn[i]);
        for (int j = 0; j < sub->db; j++) if (sub->v[r][j]) dst->v[dr][bmap[j]] = (int8_t)(dst->v[dr][bmap[j]] + sub->v[r][j] * bsgn[j]);
        for (int k = 0; k < sub->dc; k++) if (sub->w[r][k]) dst->w[dr][cmap[k]] = (int8_t)(dst->w[dr][cmap[k]] + sub->w[r][k] * csgn[k]);
        dst->sgn[dr] = (int8_t)(sub->sgn[r] * global_sgn);
        canon_term(dst, dr, max_c);
    }
}

/* Helper: embed subscheme for (A_lo + sa*A_hi) * (B_lo + sb*B_hi) -> sc_lo*C_lo + sc_hi*C_hi (for Karatsuba/Gauss lifting!) */
static void embed_subscheme_lin(ZScheme *dst, const ZScheme *sub,
                                const int *amap1, const int8_t *asgn1, const int *amap2, const int8_t *asgn2,
                                const int *bmap1, const int8_t *bsgn1, const int *bmap2, const int8_t *bsgn2,
                                const int *cmap1, const int8_t *csgn1, const int *cmap2, const int8_t *csgn2,
                                int8_t global_sgn, int max_c) {
    for (int r = 0; r < sub->R; r++) {
        int dr = dst->R++;
        memset(dst->u[dr], 0, MAX_DIM);
        memset(dst->v[dr], 0, MAX_DIM);
        memset(dst->w[dr], 0, MAX_DIM);
        for (int i = 0; i < sub->da; i++) {
            if (!sub->u[r][i]) continue;
            if (amap1) dst->u[dr][amap1[i]] = (int8_t)(dst->u[dr][amap1[i]] + sub->u[r][i] * asgn1[i]);
            if (amap2) dst->u[dr][amap2[i]] = (int8_t)(dst->u[dr][amap2[i]] + sub->u[r][i] * asgn2[i]);
        }
        for (int j = 0; j < sub->db; j++) {
            if (!sub->v[r][j]) continue;
            if (bmap1) dst->v[dr][bmap1[j]] = (int8_t)(dst->v[dr][bmap1[j]] + sub->v[r][j] * bsgn1[j]);
            if (bmap2) dst->v[dr][bmap2[j]] = (int8_t)(dst->v[dr][bmap2[j]] + sub->v[r][j] * bsgn2[j]);
        }
        for (int k = 0; k < sub->dc; k++) {
            if (!sub->w[r][k]) continue;
            if (cmap1) dst->w[dr][cmap1[k]] = (int8_t)(dst->w[dr][cmap1[k]] + sub->w[r][k] * csgn1[k]);
            if (cmap2) dst->w[dr][cmap2[k]] = (int8_t)(dst->w[dr][cmap2[k]] + sub->w[r][k] * csgn2[k]);
        }
        dst->sgn[dr] = (int8_t)(sub->sgn[r] * global_sgn);
        canon_term(dst, dr, max_c);
    }
}

/* Zorn's Vector-Matrix Split-Octonion Algebra O_s (exact Z {-1,0,+1}, 8x8 -> 8, schoolbook = 32!):
 * Element = (a, v0, v1, v2, b, w0, w1, w2) = [[a, v], [w, b]]
 * Product:
 *   a' = a1*a2 + v1.w2
 *   b' = b1*b2 + w1.v2
 *   v' = a1*v2 + b2*v1 + w1 x w2
 *   w' = b1*w2 + a2*w1 - v1 x v2
 * (100% isomorphic to Split-Octonions over Z[1/2], and ALREADY an exact composition algebra over Z!) */
static void build_zorn_oct(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 8, 8, 8);
    /* indices: 0=a, 1..3=v0..v2, 4=b, 5..7=w0..w2 */
    add_term_raw(s, T, 0, 0, 0, 1); /* a1*a2 -> a' */
    add_term_raw(s, T, 4, 4, 4, 1); /* b1*b2 -> b' */
    for (int i = 0; i < 3; i++) {
        add_term_raw(s, T, 1 + i, 5 + i, 0, 1); /* v1_i * w2_i -> a' */
        add_term_raw(s, T, 5 + i, 1 + i, 4, 1); /* w1_i * v2_i -> b' */
        add_term_raw(s, T, 0,     1 + i, 1 + i, 1); /* a1 * v2_i -> v'_i */
        add_term_raw(s, T, 1 + i, 4,     1 + i, 1); /* v1_i * b2 -> v'_i */
        add_term_raw(s, T, 4,     5 + i, 5 + i, 1); /* b1 * w2_i -> w'_i */
        add_term_raw(s, T, 5 + i, 0,     5 + i, 1); /* w1_i * a2 -> w'_i */
    }
    /* + (w1 x w2) -> v' */
    add_term_raw(s, T, 6, 7, 1,  1); add_term_raw(s, T, 7, 6, 1, -1);
    add_term_raw(s, T, 7, 5, 2,  1); add_term_raw(s, T, 5, 7, 2, -1);
    add_term_raw(s, T, 5, 6, 3,  1); add_term_raw(s, T, 6, 5, 3, -1);
    /* - (v1 x v2) -> w' */
    add_term_raw(s, T, 2, 3, 5, -1); add_term_raw(s, T, 3, 2, 5,  1);
    add_term_raw(s, T, 3, 1, 6, -1); add_term_raw(s, T, 1, 3, 6,  1);
    add_term_raw(s, T, 1, 2, 7, -1); add_term_raw(s, T, 2, 1, 7,  1);
}

/* Skew-Symmetric 4x4 (6 inputs) x Skew-Symmetric 4x4 (6 inputs) -> 4x4 (16 outputs, schoolbook 36!) */
static void build_skew4_skew4(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    /* Upper entries: (0,1)=0, (0,2)=1, (0,3)=2, (1,2)=3, (1,3)=4, (2,3)=5 */
    static const int idx[4][4] = {{-1,0,1,2},{0,-1,3,4},{1,3,-1,5},{2,4,5,-1}};
    static const int8_t sg[4][4] = {{0,1,1,1},{-1,0,1,1},{-1,-1,0,1},{-1,-1,-1,0}};
    init_empty(s, T, 6, 6, 16);
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++) {
            if (idx[i][k] < 0) continue;
            for (int j = 0; j < 4; j++) {
                if (idx[k][j] < 0) continue;
                add_term_raw(s, T, idx[i][k], idx[k][j], i * 4 + j, (int8_t)(sg[i][k] * sg[k][j]));
            }
        }
}

/* Symmetric 4x4 (10 inputs) x Symmetric 4x4 (10 inputs) -> 4x4 (16 outputs, schoolbook 64!) */
static void build_sym4_sym4(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    static const int idx[4][4] = {{0,1,2,3},{1,4,5,6},{2,5,7,8},{3,6,8,9}};
    init_empty(s, T, 10, 10, 16);
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 4; j++)
                add_term_raw(s, T, idx[i][k], idx[k][j], i * 4 + j, 1);
}

/* 2D Convolution F(2x2, 2x2): 3x3 input (9) * 2x2 filter (4) -> 2x2 output (4), schoolbook = 16! */
static void build_conv2d_22(ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, 9, 4, 4);
    for (int oy = 0; oy < 2; oy++)
        for (int ox = 0; ox < 2; ox++)
            for (int ky = 0; ky < 2; ky++)
                for (int kx = 0; kx < 2; kx++)
                    add_term_raw(s, T, (oy + ky) * 3 + (ox + kx), ky * 2 + kx, oy * 2 + ox, 1);
}

/* 3x3x2 Toeplitz / 2D 2x2-output x 2x2-filter Convolution? Wait: also 1D deg-3 x deg-3 poly mul (4x4->7, schoolbook 16 -> exact 7 Toom-Cook? Over Z {-1,0,+1}!) */
static void build_poly_z(int n, ZScheme *s, int32_t T[MAX_DIM][MAX_DIM][MAX_DIM]) {
    init_empty(s, T, n, n, 2 * n - 1);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            add_term_raw(s, T, i, j, i + j, 1);
}

/* =========================================================================
 * MULTI-THREADED WORKER (<= 4 LOW-PRIORITY CPU THREADS, 0% GPU)
 * ========================================================================= */
typedef struct {
    int tid;
    ZScheme start;
    int32_t T[MAX_DIM][MAX_DIM][MAX_DIM];
    int target_rank;
    int max_c;
    int max_paths;
    int path_len;
    int plus_limit;
    double max_sec;
    clock_t t_start;
    ZScheme best;
    int best_adds;
    uint64_t flips_done;
} ZWorkerArgs;

static volatile int G_STOP = 0;
static volatile int G_GLOBAL_BEST_R = 9999;

#ifdef _WIN32
static DWORD WINAPI zworker_fn(LPVOID arg)
#else
static void *zworker_fn(void *arg)
#endif
{
    ZWorkerArgs *wa = (ZWorkerArgs *)arg;
    uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)(wa->tid + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)time(NULL) << 17);
    ZEdge edges[1024];

    wa->best = wa->start;
    wa->best_adds = zscheme_add_cost(&wa->best);
    wa->flips_done = 0;

    ZScheme cur = wa->start;
    ZScheme pool[64];
    int pool_n = 1;
    pool[0] = wa->start;
    int pool_rank = wa->start.R;

    for (int path = 0; path < wa->max_paths && !G_STOP; path++) {
        double el = (double)(clock() - wa->t_start) / (double)CLOCKS_PER_SEC;
        if (el >= wa->max_sec) break;

        if (path % 11 == 10) {
            cur = wa->start; /* periodic fresh basin restart! */
        } else if (pool_n > 0 && (path % 5 != 0)) {
            cur = pool[xorshift64(&rng) % (uint64_t)pool_n];
        } else {
            cur = wa->best;
        }

        int plus_used = 0;
        int stagnant = 0;
        int best_in_path = cur.R;

        /* Occasional double-plus jump from best to cross rank-2 barriers! */
        if (path % 7 == 3 && cur.R < wa->start.R) {
            if (do_signed_plus(&cur, &rng, wa->max_c)) plus_used++;
            if (do_signed_plus(&cur, &rng, wa->max_c)) plus_used++;
        }

        for (int step = 0; step < wa->path_len && !G_STOP; step++) {
            int ne = find_edges(&cur, edges, 1024);
            int flipped = 0;
            if (ne > 0) {
                for (int tries = 0; tries < 8; tries++) {
                    ZEdge e = edges[xorshift64(&rng) % (uint64_t)ne];
                    int dir = (int)(xorshift64(&rng) & 1ULL);
                    int sig = (xorshift64(&rng) & 1ULL) ? 1 : -1;
                    int r_flip = try_signed_flip(&cur, e.i, e.j, e.axis, dir, sig, wa->max_c);
                    if (r_flip) {
                        wa->flips_done++;
                        flipped = 1;
                        reduce_zscheme(&cur, wa->max_c);
                        break;
                    }
                }
            }
            if (!flipped) {
                if (plus_used < wa->plus_limit && do_signed_plus(&cur, &rng, wa->max_c)) {
                    plus_used++;
                    stagnant = 0;
                    continue;
                }
                break;
            }

            if (cur.R < best_in_path) {
                best_in_path = cur.R;
                stagnant = 0;
            } else {
                stagnant++;
                if (stagnant > 700 && plus_used < wa->plus_limit) {
                    if (do_signed_plus(&cur, &rng, wa->max_c)) {
                        plus_used++;
                        stagnant = 0;
                    }
                }
            }

            if (cur.R < pool_rank) {
                pool_rank = cur.R;
                pool_n = 1;
                pool[0] = cur;
            } else if (cur.R == pool_rank && (step % 61 == 0)) {
                if (pool_n < 64) pool[pool_n++] = cur;
                else pool[xorshift64(&rng) % 64ULL] = cur;
            }

            if (cur.R < wa->best.R || (cur.R == wa->best.R && zscheme_add_cost(&cur) < wa->best_adds)) {
                wa->best = cur;
                wa->best_adds = zscheme_add_cost(&cur);
                if (cur.R < G_GLOBAL_BEST_R) {
                    G_GLOBAL_BEST_R = cur.R;
                    double now = (double)(clock() - wa->t_start) / (double)CLOCKS_PER_SEC;
                    printf("    [live %.2fs] new best R=%d (adds=%d, max|c|=%d)\n",
                           now, cur.R, wa->best_adds, zscheme_max_abs(&cur));
                    fflush(stdout);
                }
                if (wa->best.R <= wa->target_rank) {
                    G_STOP = 1;
                    break;
                }
            }
        }
    }

    /* Post-pass: if we found a great rank, do a quick 0.15s additive-complexity tightening walk! */
    ZScheme opt = wa->best;
    int opt_adds = wa->best_adds;
    for (int step = 0; step < 4000; step++) {
        int ne = find_edges(&opt, edges, 1024);
        if (ne == 0) break;
        ZScheme cand = opt;
        ZEdge e = edges[xorshift64(&rng) % (uint64_t)ne];
        int dir = (int)(xorshift64(&rng) & 1ULL);
        int sig = (xorshift64(&rng) & 1ULL) ? 1 : -1;
        if (try_signed_flip(&cand, e.i, e.j, e.axis, dir, sig, wa->max_c)) {
            reduce_zscheme(&cand, wa->max_c);
            if (cand.R < opt.R || (cand.R == opt.R && zscheme_add_cost(&cand) <= opt_adds)) {
                opt = cand;
                opt_adds = zscheme_add_cost(&opt);
                if (opt.R < wa->best.R || (opt.R == wa->best.R && opt_adds < wa->best_adds)) {
                    wa->best = opt;
                    wa->best_adds = opt_adds;
                }
            }
        }
    }

#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void save_zscheme_json(const char *path, const char *name, const ZScheme *s,
                              int start_r, int scale, double sec, uint64_t flips) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "{\n  \"name\": \"%s\",\n  \"da\": %d, \"db\": %d, \"dc\": %d, \"scale\": %d,\n",
            name, s->da, s->db, s->dc, scale);
    fprintf(f, "  \"start_rank\": %d, \"rank\": %d, \"add_cost\": %d, \"max_abs_coeff\": %d,\n",
            start_r, s->R, zscheme_add_cost(s), zscheme_max_abs(s));
    fprintf(f, "  \"seconds\": %.3f, \"flips\": %llu,\n  \"terms\": [\n",
            sec, (unsigned long long)flips);
    for (int r = 0; r < s->R; r++) {
        fprintf(f, "    {\"s\": %d, \"u\": [", (int)s->sgn[r]);
        for (int i = 0; i < s->da; i++) fprintf(f, "%d%s", (int)s->u[r][i], (i + 1 < s->da) ? "," : "");
        fprintf(f, "], \"v\": [");
        for (int j = 0; j < s->db; j++) fprintf(f, "%d%s", (int)s->v[r][j], (j + 1 < s->db) ? "," : "");
        fprintf(f, "], \"w\": [");
        for (int k = 0; k < s->dc; k++) fprintf(f, "%d%s", (int)s->w[r][k], (k + 1 < s->dc) ? "," : "");
        fprintf(f, "]}%s\n", (r + 1 < s->R) ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
}

/* =========================================================================
 * MULTI-BASIN BEAM DESCENT FOR Z-TENSORS (keeps top-K distinct low-rank basins!)
 * ========================================================================= */
#define ZBEAM_K 160
static uint64_t hash_zscheme(const ZScheme *s) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)s->R;
    /* Order-independent XOR/SUM of per-term hashes! */
    for (int r = 0; r < s->R; r++) {
        uint64_t th = s->hu[r] * 0xbf58476d1ce4e5b9ULL ^ s->hv[r] * 0x94d049bb133111ebULL ^ s->hw[r];
        h += (th ^ (th >> 31));
    }
    return h;
}

static ZScheme run_zbeam(const ZScheme *init, int target_rank, int max_c, double max_sec) {
    static ZScheme beam[ZBEAM_K], next_b[ZBEAM_K];
    static uint64_t next_h[ZBEAM_K];
    ZEdge edges[1024];
    uint64_t rng = 0xd1b54a32d192ed03ULL ^ ((uint64_t)time(NULL) * 0x9e3779b97f4a7c15ULL);
    clock_t t0 = clock();

    ZScheme best = *init;
    int best_adds = zscheme_add_cost(&best);
    int bn = 1;
    beam[0] = *init;
    int cur_rank = init->R;

    for (int round = 0; round < 500; round++) {
        double el = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        if (el >= max_sec || best.R <= target_rank) break;

        int nn = 0;
        int min_seen = cur_rank;

        /* Expand every beam member with random flip walks + plus transitions */
        for (int b = 0; b < bn; b++) {
            el = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
            if (el >= max_sec || best.R <= target_rank) break;
            int walks = (bn < 16) ? 16 : ((bn < 64) ? 6 : 3);
            for (int w = 0; w < walks; w++) {
                ZScheme s = beam[b];
                int plus_used = 0;
                int max_steps = 2500;
                if (w % 3 == 2) { do_signed_plus(&s, &rng, max_c); plus_used++; }
                for (int step = 0; step < max_steps; step++) {
                    int ne = find_edges(&s, edges, 1024);
                    int flipped = 0;
                    if (ne > 0) {
                        for (int tr = 0; tr < 6; tr++) {
                            ZEdge e = edges[xorshift64(&rng) % (uint64_t)ne];
                            int dir = (int)(xorshift64(&rng) & 1ULL);
                            int sig = (xorshift64(&rng) & 1ULL) ? 1 : -1;
                            if (try_signed_flip(&s, e.i, e.j, e.axis, dir, sig, max_c)) {
                                reduce_zscheme(&s, max_c);
                                flipped = 1;
                                break;
                            }
                        }
                    }
                    if (!flipped) {
                        if (plus_used < 5 && do_signed_plus(&s, &rng, max_c)) { plus_used++; continue; }
                        break;
                    }
                    if (s.R < best.R || (s.R == best.R && zscheme_add_cost(&s) < best_adds)) {
                        best = s;
                        best_adds = zscheme_add_cost(&best);
                        double now = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
                        printf("    [beam %.2fs] new best R=%d (adds=%d, max|c|=%d)\n",
                               now, best.R, best_adds, zscheme_max_abs(&best));
                        fflush(stdout);
                        if (best.R <= target_rank) return best;
                    }
                    if (s.R < min_seen) {
                        min_seen = s.R;
                        nn = 0;
                    }
                    if (s.R == min_seen && (step % 41 == 0 || s.R < cur_rank)) {
                        uint64_t h = hash_zscheme(&s);
                        int dup = 0;
                        for (int k = 0; k < nn; k++) if (next_h[k] == h) { dup = 1; break; }
                        if (!dup) {
                            if (nn < ZBEAM_K) { next_b[nn] = s; next_h[nn] = h; nn++; }
                            else { int rep = (int)(xorshift64(&rng) % ZBEAM_K); next_b[rep] = s; next_h[rep] = h; }
                        }
                    }
                }
            }
        }
        if (nn > 0) {
            memcpy(beam, next_b, (size_t)nn * sizeof(ZScheme));
            bn = nn;
            cur_rank = min_seen;
        }
    }
    return best;
}

/* Self-bootstrap an exact rank-8 Quaternion or rank-7 Strassen scheme reliably! */
static ZScheme bootstrap_small(const char *kind) {
    ZScheme s0;
    int32_t T0[MAX_DIM][MAX_DIM][MAX_DIM];
    int tr = 8;
    if (strcmp(kind, "quat") == 0) { build_quat(&s0, T0); tr = 8; }
    else { build_matmul_z(2, 2, 2, &s0, T0); tr = 7; }
    for (int attempt = 0; attempt < 20; attempt++) {
        ZWorkerArgs w;
        memset(&w, 0, sizeof(w));
        w.tid = 77 + attempt * 13; w.start = s0; memcpy(w.T, T0, sizeof(T0));
        w.target_rank = tr; w.max_c = 1; w.max_paths = 5000; w.path_len = 5000;
        w.plus_limit = 6; w.max_sec = 2.0; w.t_start = clock();
        G_STOP = 0; G_GLOBAL_BEST_R = 9999;
        zworker_fn(&w);
        if (w.best.R <= tr) return w.best;
    }
    return s0;
}

int main(int argc, char **argv) {
    set_low_prio();
    if (argc < 2) {
        printf("Usage: %s <target> [target_rank] [max_sec] [max_c=1] [scale=1] [out.json]\n", argv[0]);
        printf("Targets: mm222 mm233 mm333 mm234 mm244 mm334 quat dual_quat dual_quat_q8 biquat biquat_q8 oct oct_q8 split_oct split_oct_q8 cmm222 cmm222_s7 sym3_gen3 sym3_sym3 utri4 poly4\n");
        return 0;
    }

    const char *tgt = argv[1];
    ZScheme start;
    int32_t T[MAX_DIM][MAX_DIM][MAX_DIM];
    int target_rank = 1, max_c = 1, scale = 1, max_paths = 120000, path_len = 12000, plus_limit = 12;
    double max_sec = 8.0;

    if (argc >= 5) max_c = atoi(argv[4]);
    if (argc >= 6) scale = atoi(argv[5]);

    static const int LO4[4] = {0,1,2,3}, HI4[4] = {4,5,6,7};
    static const int8_t POS4[4] = {1,1,1,1}, NEG4[4] = {-1,-1,-1,-1}, CONJ4[4] = {1,-1,-1,-1};

    if      (strcmp(tgt, "mm222") == 0)     { build_matmul_z(2,2,2, &start, T); target_rank = 7;  max_sec = 2.0; }
    else if (strcmp(tgt, "mm233") == 0)     { build_matmul_z(2,3,3, &start, T); target_rank = 15; max_sec = 3.0; }
    else if (strcmp(tgt, "mm333") == 0)     { build_matmul_z(3,3,3, &start, T); target_rank = 23; max_sec = 8.0; }
    else if (strcmp(tgt, "mm234") == 0)     { build_matmul_z(2,3,4, &start, T); target_rank = 20; max_sec = 6.0; }
    else if (strcmp(tgt, "mm244") == 0)     { build_matmul_z(2,4,4, &start, T); target_rank = 26; max_sec = 10.0; }
    else if (strcmp(tgt, "mm334") == 0)     { build_matmul_z(3,3,4, &start, T); target_rank = 29; max_sec = 12.0; }
    else if (strcmp(tgt, "quat") == 0)      { build_quat(&start, T);            target_rank = 8;  max_sec = 2.0; }
    else if (strcmp(tgt, "dual_quat") == 0) { build_dual_quat(&start, T);       target_rank = 16; max_sec = 12.0; }
    else if (strcmp(tgt, "dual_quat_q8") == 0) {
        ZScheme q8 = bootstrap_small("quat");
        build_dual_quat(&start, T); /* sets exact T */
        start.R = 0;
        /* (p + e*q)(r + e*s) = pr + e*(ps + qr) -> 3*8 = 24 terms with massive shared p and r! */
        embed_subscheme(&start, &q8, LO4, POS4, LO4, POS4, LO4, POS4, 1, max_c);
        embed_subscheme(&start, &q8, LO4, POS4, HI4, POS4, HI4, POS4, 1, max_c);
        embed_subscheme(&start, &q8, HI4, POS4, LO4, POS4, HI4, POS4, 1, max_c);
        target_rank = 16; max_sec = 12.0;
    }
    else if (strcmp(tgt, "biquat") == 0)    { build_biquat(&start, T);          target_rank = 16; max_sec = 12.0; }
    else if (strcmp(tgt, "biquat_q8") == 0) {
        ZScheme q8 = bootstrap_small("quat");
        build_biquat(&start, T);
        start.R = 0;
        /* 4*8 = 32 terms with massive shared factors (or Gauss 3*8 = 24)! Let's start from 32 so flips are rich! */
        embed_subscheme(&start, &q8, LO4, POS4, LO4, POS4, LO4, POS4,  1, max_c);
        embed_subscheme(&start, &q8, HI4, POS4, HI4, POS4, LO4, POS4, -1, max_c);
        embed_subscheme(&start, &q8, LO4, POS4, HI4, POS4, HI4, POS4,  1, max_c);
        embed_subscheme(&start, &q8, HI4, POS4, LO4, POS4, HI4, POS4,  1, max_c);
        target_rank = 16; max_sec = 12.0;
    }
    else if (strcmp(tgt, "oct") == 0)       { build_octonion(-1, &start, T);    target_rank = 24; max_sec = 15.0; }
    else if (strcmp(tgt, "oct_q8") == 0) {
        ZScheme q8 = bootstrap_small("quat");
        build_octonion(-1, &start, T);
        start.R = 0;
        /* Cayley-Dickson: (p*r - conj(s)*q, s*p + q*conj(r)) -> 4*8 = 32 terms!
         * Note: conj(s)*q has A=q(HI4), B=conj(s)(HI4), so we swap u<->v of q8! */
        embed_subscheme(&start, &q8, LO4, POS4, LO4, POS4, LO4, POS4, 1, max_c); /* p * r -> lo */
        embed_subscheme(&start, &q8, HI4, POS4, LO4, CONJ4, HI4, POS4, 1, max_c); /* q * conj(r) -> hi */
        /* For conj(s)*q and s*p, swap q8's u and v so A is on the right! */
        ZScheme q8sw = q8;
        for (int r = 0; r < q8sw.R; r++) {
            int8_t tmp[MAX_DIM]; memcpy(tmp, q8sw.u[r], MAX_DIM);
            memcpy(q8sw.u[r], q8sw.v[r], MAX_DIM); memcpy(q8sw.v[r], tmp, MAX_DIM);
        }
        embed_subscheme(&start, &q8sw, HI4, POS4, HI4, CONJ4, LO4, POS4, -1, max_c); /* -conj(s) * q -> lo */
        embed_subscheme(&start, &q8sw, LO4, POS4, HI4, POS4,  HI4, POS4,  1, max_c); /* s * p -> hi */
        target_rank = 24; max_sec = 15.0;
    }
    else if (strcmp(tgt, "split_oct") == 0) { build_octonion( 1, &start, T);    target_rank = 20; max_sec = 15.0; }
    else if (strcmp(tgt, "split_oct_q8") == 0) {
        ZScheme q8 = bootstrap_small("quat");
        build_octonion( 1, &start, T);
        start.R = 0;
        embed_subscheme(&start, &q8, LO4, POS4, LO4, POS4, LO4, POS4, 1, max_c);
        embed_subscheme(&start, &q8, HI4, POS4, LO4, CONJ4, HI4, POS4, 1, max_c);
        ZScheme q8sw = q8;
        for (int r = 0; r < q8sw.R; r++) {
            int8_t tmp[MAX_DIM]; memcpy(tmp, q8sw.u[r], MAX_DIM);
            memcpy(q8sw.u[r], q8sw.v[r], MAX_DIM); memcpy(q8sw.v[r], tmp, MAX_DIM);
        }
        embed_subscheme(&start, &q8sw, HI4, POS4, HI4, CONJ4, LO4, POS4,  1, max_c); /* +conj(s) * q -> lo */
        embed_subscheme(&start, &q8sw, LO4, POS4, HI4, POS4,  HI4, POS4,  1, max_c); /* s * p -> hi */
        target_rank = 20; max_sec = 15.0;
    }
    else if (strcmp(tgt, "cmm222") == 0)    { build_cmm222(&start, T);          target_rank = 18; max_sec = 12.0; }
    else if (strcmp(tgt, "cmm222_s7") == 0) {
        ZScheme s7 = bootstrap_small("mm222");
        build_cmm222(&start, T);
        start.R = 0;
        /* Gauss-3 x Strassen-7 = 21 terms! Wait: M1 = Ar*Br -> +Cr,-Ci; M2 = Ai*Bi -> -Cr,-Ci; M3 = (Ar+Ai)*(Br+Bi) -> +Ci! */
        embed_subscheme_lin(&start, &s7, LO4, POS4, NULL, NULL, LO4, POS4, NULL, NULL, LO4, POS4, HI4, NEG4, 1, max_c);
        embed_subscheme_lin(&start, &s7, HI4, POS4, NULL, NULL, HI4, POS4, NULL, NULL, LO4, NEG4, HI4, NEG4, 1, max_c);
        embed_subscheme_lin(&start, &s7, LO4, POS4, HI4, POS4, LO4, POS4, HI4, POS4, HI4, POS4, NULL, NULL, 1, max_c);
        target_rank = 18; max_sec = 12.0;
    }
    else if (strcmp(tgt, "cmm222_4s7") == 0) {
        ZScheme s7 = bootstrap_small("mm222");
        build_cmm222(&start, T);
        start.R = 0;
        /* 4 x Strassen-7 = 28 terms with massive shared Ar, Ai, Br, Bi factors! */
        embed_subscheme(&start, &s7, LO4, POS4, LO4, POS4, LO4, POS4,  1, max_c);
        embed_subscheme(&start, &s7, HI4, POS4, HI4, POS4, LO4, POS4, -1, max_c);
        embed_subscheme(&start, &s7, LO4, POS4, HI4, POS4, HI4, POS4,  1, max_c);
        embed_subscheme(&start, &s7, HI4, POS4, LO4, POS4, HI4, POS4,  1, max_c);
        target_rank = 18; max_sec = 12.0;
    }
    else if (strcmp(tgt, "sym3_gen3") == 0) { build_sym3_gen3(&start, T);       target_rank = 14; max_sec = 8.0; }
    else if (strcmp(tgt, "sym3_sym3") == 0) { build_sym3_sym3(&start, T);       target_rank = 12; max_sec = 8.0; }
    else if (strcmp(tgt, "sym4_sym4") == 0) { build_sym4_sym4(&start, T);       target_rank = 24; max_sec = 12.0; }
    else if (strcmp(tgt, "skew4_skew4") == 0) { build_skew4_skew4(&start, T);   target_rank = 12; max_sec = 10.0; }
    else if (strcmp(tgt, "zorn_oct") == 0)  { build_zorn_oct(&start, T);        target_rank = 18; max_sec = 15.0; }
    else if (strcmp(tgt, "conv2d_22") == 0) { build_conv2d_22(&start, T);       target_rank = 9;  max_sec = 6.0; }
    else if (strcmp(tgt, "utri4") == 0)     { build_utri4(&start, T);           target_rank = 12; max_sec = 8.0; }
    else if (strcmp(tgt, "poly4") == 0)     { build_poly_z(4, &start, T);       target_rank = 7;  max_sec = 5.0; }
    else { fprintf(stderr, "Unknown target %s\n", tgt); return 1; }

    /* Optional exact dyadic scaling (scale=2 -> search for 2*T over Z, i.e., exact Z[1/2]!) */
    if (scale == 2) {
        if (max_c < 2) max_c = 2;
        for (int i = 0; i < start.da; i++)
            for (int j = 0; j < start.db; j++)
                for (int k = 0; k < start.dc; k++)
                    T[i][j][k] *= 2;
        for (int r = 0; r < start.R; r++) {
            for (int k = 0; k < start.dc; k++) start.w[r][k] = (int8_t)(start.w[r][k] * 2);
            canon_term(&start, r, max_c);
        }
    }

    if (argc >= 3) target_rank = atoi(argv[2]);
    if (argc >= 4) max_sec = atof(argv[3]);
    const char *out_path = (argc >= 7) ? argv[6] : NULL;
    int use_beam = (argc >= 8 && strcmp(argv[7], "beam") == 0);

    if (!verify_zscheme(&start, T)) { fprintf(stderr, "FATAL: initial scheme invalid!\n"); return 2; }
    int start_r = start.R;

    if (use_beam) {
        clock_t t0 = clock();
        ZScheme best = run_zbeam(&start, target_rank, max_c, max_sec);
        double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        int ok = verify_zscheme(&best, T);
        printf("[%s] %-10s | Z-BEAM(|c|<=%d,s=%d) | R0=%2d -> DISCOVERED R=%2d (adds=%3d, max|c|=%d) | verified=%s | %.2fs\n",
               ok ? "FOUND" : "BUG", tgt, max_c, scale, start_r, best.R, zscheme_add_cost(&best), zscheme_max_abs(&best),
               ok ? "EXACT_Z" : "FAIL", sec);
        if (!ok) return 3;
        if (out_path && strcmp(out_path, "-") != 0) save_zscheme_json(out_path, tgt, &best, start_r, scale, sec, 0);
        return 0;
    }

    const int NTH = 4; /* strictly <= 4 low-priority CPU threads, 0% GPU */
    ZWorkerArgs wa[4];
    G_STOP = 0;
    G_GLOBAL_BEST_R = start_r;
    clock_t t0 = clock();

#ifdef _WIN32
    HANDLE th[4];
    for (int i = 0; i < NTH; i++) {
        wa[i].tid = i; wa[i].start = start; memcpy(wa[i].T, T, sizeof(T));
        wa[i].target_rank = target_rank; wa[i].max_c = max_c;
        wa[i].max_paths = max_paths; wa[i].path_len = path_len;
        wa[i].plus_limit = plus_limit; wa[i].max_sec = max_sec; wa[i].t_start = t0;
        th[i] = CreateThread(NULL, 0, zworker_fn, &wa[i], 0, NULL);
        SetThreadPriority(th[i], THREAD_PRIORITY_BELOW_NORMAL);
    }
    WaitForMultipleObjects(NTH, th, TRUE, INFINITE);
    for (int i = 0; i < NTH; i++) CloseHandle(th[i]);
#else
    pthread_t th[4];
    for (int i = 0; i < NTH; i++) {
        wa[i].tid = i; wa[i].start = start; memcpy(wa[i].T, T, sizeof(T));
        wa[i].target_rank = target_rank; wa[i].max_c = max_c;
        wa[i].max_paths = max_paths; wa[i].path_len = path_len;
        wa[i].plus_limit = plus_limit; wa[i].max_sec = max_sec; wa[i].t_start = t0;
        pthread_create(&th[i], NULL, zworker_fn, &wa[i]);
    }
    for (int i = 0; i < NTH; i++) pthread_join(th[i], NULL);
#endif

    double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    ZScheme best = wa[0].best;
    int best_adds = wa[0].best_adds;
    uint64_t total_flips = 0;
    for (int i = 0; i < NTH; i++) {
        total_flips += wa[i].flips_done;
        if (wa[i].best.R < best.R || (wa[i].best.R == best.R && wa[i].best_adds < best_adds)) {
            best = wa[i].best; best_adds = wa[i].best_adds;
        }
    }

    int ok = verify_zscheme(&best, T);
    printf("[%s] %-10s | Z(|c|<=%d) | R0=%2d -> DISCOVERED R=%2d (adds=%3d, max|c|=%d) | verified=%s | %.2fs | %.2fM flips\n",
           ok ? "FOUND" : "BUG", tgt, max_c, start_r, best.R, best_adds, zscheme_max_abs(&best),
           ok ? "EXACT_Z" : "FAIL", sec, (double)total_flips / 1e6);
    if (!ok) return 3;
    if (out_path) save_zscheme_json(out_path, tgt, &best, start_r, scale, sec, total_flips);
    return 0;
}
