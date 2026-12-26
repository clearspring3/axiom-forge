/*
 * AXIOM-FORGE v3 BEAM: O(1)-PER-FLIP LEVEL-BY-LEVEL BEAM SEARCH + WARM-CLOUD TUNNELING OVER F_3
 *
 * Combines:
 *   - O(1) incremental hash-bucket F_3 flip engine (~30-40M flips/s on 4 low-prio threads)
 *   - True breadth-first level-by-level Beam Search (pool_size=200 per rank level)
 *   - Optional Warm-Cloud Saddle Tunneling: load a Z/Q SOTA seed at rank R0, expand to a
 *     diverse 200-scheme cloud at R0 + lift_k (after random walks), then beam-descend below R0!
 *
 * Usage:
 *   forge_f3_beam.exe <target> <max_sec> <out.json> [target_r=1] [pool_size=200] [seed.json] [lift_k=0]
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
static inline int   f3_eq(F3Vec a, F3Vec b) { return a.lo == b.lo && a.hi == b.hi; }
static inline F3Vec f3_add(F3Vec a, F3Vec b) {
    uint64_t a0 = ~(a.lo | a.hi), b0 = ~(b.lo | b.hi);
    return (F3Vec){ (a.lo & b0) | (b.lo & a0) | (a.hi & b.hi),
                    (a.hi & b0) | (b.hi & a0) | (a.lo & b.lo) };
}
static inline F3Vec f3_sub(F3Vec a, F3Vec b) { return f3_add(a, f3_neg(b)); }
static inline F3Vec f3_set_bit(F3Vec a, int idx, int val) {
    uint64_t m = 1ULL << idx;
    a.lo &= ~m; a.hi &= ~m;
    int r = ((val % 3) + 3) % 3;
    if (r == 1) a.lo |= m; else if (r == 2) a.hi |= m;
    return a;
}
static inline int f3_get(F3Vec a, int idx) {
    if ((a.lo >> idx) & 1ULL) return 1;
    if ((a.hi >> idx) & 1ULL) return -1;
    return 0;
}
static inline int f3_canon(F3Vec *a) {
    uint64_t nz = a->lo | a->hi;
    if (!nz) return 0;
    int p = __builtin_ctzll(nz);
    if ((a->hi >> p) & 1ULL) { uint64_t t = a->lo; a->lo = a->hi; a->hi = t; return -1; }
    return 1;
}
static inline uint64_t f3_hash(F3Vec a) {
    uint64_t h = a.lo * 0x9E3779B97F4A7C15ULL ^ (a.hi * 0xBF58476D1CE4E5B9ULL);
    return h ^ (h >> 29);
}

#define MAX_R 240
#define HT_SIZE 1024
#define HT_MASK 1023
#define BUCKET_CAP 64

typedef struct {
    int R, da, db, dc;
    F3Vec f[3][MAX_R];
    int8_t sgn[MAX_R];
    uint64_t h[3][MAX_R];
} F3Scheme;

typedef struct {
    F3Vec key[HT_SIZE];
    uint64_t hash[HT_SIZE];
    uint8_t cnt[HT_SIZE];
    uint8_t list[HT_SIZE][BUCKET_CAP];
    int16_t fl_pos[HT_SIZE];
    uint16_t flippable[MAX_R];
    int n_flip;
} AxisHT;

typedef struct {
    F3Scheme s;
    AxisHT ht[3];
} TurboState;

static inline void ht_clear(AxisHT *ht) { memset(ht->cnt, 0, sizeof(ht->cnt)); ht->n_flip = 0; }
static inline int ht_find(const AxisHT *ht, F3Vec v, uint64_t hv) {
    int slot = (int)(hv & HT_MASK);
    while (ht->cnt[slot] > 0) {
        if (ht->hash[slot] == hv && f3_eq(ht->key[slot], v)) return slot;
        slot = (slot + 1) & HT_MASK;
    }
    return -1;
}
static inline int ht_add(AxisHT *ht, int r, F3Vec v, uint64_t hv) {
    int slot = (int)(hv & HT_MASK);
    while (ht->cnt[slot] > 0) {
        if (ht->hash[slot] == hv && f3_eq(ht->key[slot], v)) {
            int c = ht->cnt[slot];
            if (c < BUCKET_CAP) {
                ht->list[slot][c] = (uint8_t)r;
                ht->cnt[slot] = (uint8_t)(c + 1);
                if (c == 1) {
                    ht->fl_pos[slot] = (int16_t)ht->n_flip;
                    ht->flippable[ht->n_flip++] = (uint16_t)slot;
                }
            }
            return slot;
        }
        slot = (slot + 1) & HT_MASK;
    }
    ht->key[slot] = v; ht->hash[slot] = hv; ht->cnt[slot] = 1;
    ht->list[slot][0] = (uint8_t)r; ht->fl_pos[slot] = -1;
    return slot;
}
static inline void ht_del(AxisHT *ht, int r, F3Vec v, uint64_t hv) {
    int slot = ht_find(ht, v, hv);
    if (slot < 0) return;
    int c = ht->cnt[slot], found = -1;
    for (int i = 0; i < c; i++) if (ht->list[slot][i] == (uint8_t)r) { found = i; break; }
    if (found < 0) return;
    c--; ht->list[slot][found] = ht->list[slot][c]; ht->cnt[slot] = (uint8_t)c;
    if (c == 1) {
        int fp = ht->fl_pos[slot];
        if (fp >= 0) {
            ht->n_flip--;
            if (fp < ht->n_flip) {
                uint16_t ls = ht->flippable[ht->n_flip];
                ht->flippable[fp] = ls; ht->fl_pos[ls] = (int16_t)fp;
            }
            ht->fl_pos[slot] = -1;
        }
    } else if (c == 0) {
        int hole = slot;
        for (int cur = (slot + 1) & HT_MASK; ht->cnt[cur] > 0; cur = (cur + 1) & HT_MASK) {
            int ideal = (int)(ht->hash[cur] & HT_MASK);
            if (((cur - ideal) & HT_MASK) >= ((cur - hole) & HT_MASK)) {
                ht->key[hole] = ht->key[cur]; ht->hash[hole] = ht->hash[cur];
                ht->cnt[hole] = ht->cnt[cur]; memcpy(ht->list[hole], ht->list[cur], ht->cnt[cur]);
                ht->fl_pos[hole] = ht->fl_pos[cur];
                if (ht->fl_pos[hole] >= 0) ht->flippable[ht->fl_pos[hole]] = (uint16_t)hole;
                hole = cur;
            }
        }
        ht->cnt[hole] = 0; ht->fl_pos[hole] = -1;
    }
}
static void turbo_rebuild_ht(TurboState *ts) {
    for (int ax = 0; ax < 3; ax++) {
        ht_clear(&ts->ht[ax]);
        for (int r = 0; r < ts->s.R; r++) ht_add(&ts->ht[ax], r, ts->s.f[ax][r], ts->s.h[ax][r]);
    }
}
static inline void turbo_remove_term(TurboState *ts, int idx) {
    int last = ts->s.R - 1;
    for (int ax = 0; ax < 3; ax++) ht_del(&ts->ht[ax], idx, ts->s.f[ax][idx], ts->s.h[ax][idx]);
    if (idx < last) {
        for (int ax = 0; ax < 3; ax++) {
            ht_del(&ts->ht[ax], last, ts->s.f[ax][last], ts->s.h[ax][last]);
            ts->s.f[ax][idx] = ts->s.f[ax][last]; ts->s.h[ax][idx] = ts->s.h[ax][last];
            ht_add(&ts->ht[ax], idx, ts->s.f[ax][idx], ts->s.h[ax][idx]);
        }
        ts->s.sgn[idx] = ts->s.sgn[last];
    }
    ts->s.R = last;
}
static inline void turbo_set_factor(TurboState *ts, int idx, int ax, F3Vec nv, int sc) {
    ht_del(&ts->ht[ax], idx, ts->s.f[ax][idx], ts->s.h[ax][idx]);
    uint64_t nh = f3_hash(nv);
    ts->s.f[ax][idx] = nv; ts->s.h[ax][idx] = nh;
    ts->s.sgn[idx] = (int8_t)(ts->s.sgn[idx] * sc);
    ht_add(&ts->ht[ax], idx, nv, nh);
}
static int turbo_reduce_term(TurboState *ts, int idx) {
    int dropped = 0, q[32], qn = 0;
    if (idx >= 0 && idx < ts->s.R) q[qn++] = idx;
    while (qn > 0) {
        int i = q[--qn];
        if (i < 0 || i >= ts->s.R) continue;
        int merged = 0;
        for (int ax = 0; ax < 3 && !merged; ax++) {
            int slot = ht_find(&ts->ht[ax], ts->s.f[ax][i], ts->s.h[ax][i]);
            if (slot < 0 || ts->ht[ax].cnt[slot] < 2) continue;
            int ax1 = (ax + 1) % 3, ax2 = (ax + 2) % 3;
            for (int m = 0; m < ts->ht[ax].cnt[slot]; m++) {
                int j = ts->ht[ax].list[slot][m];
                if (j == i) continue;
                int e1 = (ts->s.h[ax1][i] == ts->s.h[ax1][j]) && f3_eq(ts->s.f[ax1][i], ts->s.f[ax1][j]);
                int e2 = (ts->s.h[ax2][i] == ts->s.h[ax2][j]) && f3_eq(ts->s.f[ax2][i], ts->s.f[ax2][j]);
                if (!e1 && !e2) continue;
                int same = (ts->s.sgn[i] == ts->s.sgn[j]);
                int diff_ax = !e1 ? ax1 : ax2;
                F3Vec nv = same ? f3_add(ts->s.f[diff_ax][i], ts->s.f[diff_ax][j])
                                : f3_sub(ts->s.f[diff_ax][i], ts->s.f[diff_ax][j]);
                int sc = f3_canon(&nv);
                int keep = (i < j) ? i : j, drop = (i < j) ? j : i;
                int keep_sgn = ts->s.sgn[i];
                turbo_remove_term(ts, drop); dropped++;
                if (!sc) { turbo_remove_term(ts, keep); dropped++; }
                else {
                    ts->s.sgn[keep] = (int8_t)keep_sgn;
                    turbo_set_factor(ts, keep, diff_ax, nv, sc);
                    if (qn < 30) q[qn++] = keep;
                }
                merged = 1; break;
            }
        }
    }
    return dropped;
}
static int turbo_reduce_all(TurboState *ts) {
    int total = 0, d;
    do { d = 0; for (int i = 0; i < ts->s.R; i++) { int dd = turbo_reduce_term(ts, i); if (dd) { d += dd; break; } } total += d; } while (d > 0);
    return total;
}
static inline int turbo_flip(TurboState *ts, uint64_t *rng) {
    int n0 = ts->ht[0].n_flip, n1 = ts->ht[1].n_flip, n2 = ts->ht[2].n_flip, tot = n0 + n1 + n2;
    if (tot == 0) return -1;
    uint64_t r = xorshift64(rng);
    int pick = (int)(r % (uint64_t)tot);
    int axis = (pick < n0) ? 0 : ((pick < n0 + n1) ? 1 : 2);
    int fidx = (axis == 0) ? pick : ((axis == 1) ? pick - n0 : pick - n0 - n1);
    int slot = ts->ht[axis].flippable[fidx], c = ts->ht[axis].cnt[slot];
    r >>= 16; int a_idx = (int)(r % (uint64_t)c);
    r >>= 8;  int b_idx = (int)(r % (uint64_t)(c - 1)); if (b_idx >= a_idx) b_idx++;
    int i = ts->ht[axis].list[slot][a_idx], j = ts->ht[axis].list[slot][b_idx];
    r = xorshift64(rng);
    int dir = (int)(r & 1ULL), sig = (r & 2ULL) ? 1 : -1;
    int rel = (ts->s.sgn[i] == ts->s.sgn[j]) ? 1 : -1;
    int ax_a = (axis == 0) ? (dir ? 2 : 1) : ((axis == 1) ? (dir ? 2 : 0) : (dir ? 1 : 0));
    int ax_b = 3 - axis - ax_a;
    F3Vec na = (sig > 0) ? f3_add(ts->s.f[ax_a][i], ts->s.f[ax_a][j]) : f3_sub(ts->s.f[ax_a][i], ts->s.f[ax_a][j]);
    F3Vec nb = (rel * sig > 0) ? f3_sub(ts->s.f[ax_b][j], ts->s.f[ax_b][i]) : f3_add(ts->s.f[ax_b][j], ts->s.f[ax_b][i]);
    int sa = f3_canon(&na), sb = f3_canon(&nb), oldR = ts->s.R;
    if (!sa && !sb) { int hi = (i > j) ? i : j, lo = (i > j) ? j : i; turbo_remove_term(ts, hi); turbo_remove_term(ts, lo); }
    else if (!sa) { turbo_set_factor(ts, j, ax_b, nb, sb); int last = ts->s.R - 1; turbo_remove_term(ts, i); turbo_reduce_term(ts, (j == last) ? i : j); }
    else if (!sb) { turbo_set_factor(ts, i, ax_a, na, sa); int last = ts->s.R - 1; turbo_remove_term(ts, j); turbo_reduce_term(ts, (i == last) ? j : i); }
    else {
        turbo_set_factor(ts, i, ax_a, na, sa); turbo_set_factor(ts, j, ax_b, nb, sb);
        int d1 = turbo_reduce_term(ts, i);
        if (d1 == 0 && j < ts->s.R) turbo_reduce_term(ts, j);
        else if (d1 > 0) turbo_reduce_all(ts);
    }
    return oldR - ts->s.R;
}
/* Fast O(edges) 1-step world-record scanner using AxisHT hash tables!
 * If ANY single flip from current state reduces rank (either zeroing na/nb or colliding with an existing term on 2 axes),
 * executes it immediately and returns rank drop (> 0); else returns 0 without modifying state. */
static int turbo_greedy_reduce(TurboState *ts) {
    for (int axis = 0; axis < 3; axis++) {
        int nf = ts->ht[axis].n_flip;
        for (int fidx = 0; fidx < nf; fidx++) {
            int slot = ts->ht[axis].flippable[fidx];
            int c = ts->ht[axis].cnt[slot];
            int lim = (c > 8) ? 8 : c;
            for (int a_idx = 0; a_idx < lim; a_idx++) {
                int i = ts->ht[axis].list[slot][a_idx];
                for (int b_idx = a_idx + 1; b_idx < lim; b_idx++) {
                    int j = ts->ht[axis].list[slot][b_idx];
                    int rel = (ts->s.sgn[i] == ts->s.sgn[j]) ? 1 : -1;
                    for (int ord = 0; ord < 2; ord++) {
                        int ii = ord ? j : i, jj = ord ? i : j;
                        for (int dir = 0; dir < 2; dir++) {
                            int ax_a = (axis == 0) ? (dir ? 2 : 1) : ((axis == 1) ? (dir ? 2 : 0) : (dir ? 1 : 0));
                            int ax_b = 3 - axis - ax_a;
                            for (int sidx = 0; sidx < 2; sidx++) {
                                int sig = sidx ? 1 : -1;
                                F3Vec na = (sig > 0) ? f3_add(ts->s.f[ax_a][ii], ts->s.f[ax_a][jj])
                                                     : f3_sub(ts->s.f[ax_a][ii], ts->s.f[ax_a][jj]);
                                F3Vec nb = (rel * sig > 0) ? f3_sub(ts->s.f[ax_b][jj], ts->s.f[ax_b][ii])
                                                           : f3_add(ts->s.f[ax_b][jj], ts->s.f[ax_b][ii]);
                                int sa = f3_canon(&na), sb = f3_canon(&nb);
                                int hit = (!sa || !sb);
                                if (!hit) {
                                    uint64_t hna = f3_hash(na);
                                    int sa_slot = ht_find(&ts->ht[ax_a], na, hna);
                                    if (sa_slot >= 0) {
                                        for (int m = 0; m < ts->ht[ax_a].cnt[sa_slot]; m++) {
                                            int k = ts->ht[ax_a].list[sa_slot][m];
                                            if (k == ii || k == jj) continue;
                                            if ((ts->s.h[axis][k] == ts->s.h[axis][ii] && f3_eq(ts->s.f[axis][k], ts->s.f[axis][ii])) ||
                                                (ts->s.h[ax_b][k] == ts->s.h[ax_b][ii] && f3_eq(ts->s.f[ax_b][k], ts->s.f[ax_b][ii]))) {
                                                hit = 1; break;
                                            }
                                        }
                                    }
                                }
                                if (!hit) {
                                    uint64_t hnb = f3_hash(nb);
                                    int sb_slot = ht_find(&ts->ht[ax_b], nb, hnb);
                                    if (sb_slot >= 0) {
                                        for (int m = 0; m < ts->ht[ax_b].cnt[sb_slot]; m++) {
                                            int k = ts->ht[ax_b].list[sb_slot][m];
                                            if (k == ii || k == jj) continue;
                                            if ((ts->s.h[axis][k] == ts->s.h[axis][jj] && f3_eq(ts->s.f[axis][k], ts->s.f[axis][jj])) ||
                                                (ts->s.h[ax_a][k] == ts->s.h[ax_a][jj] && f3_eq(ts->s.f[ax_a][k], ts->s.f[ax_a][jj]))) {
                                                hit = 1; break;
                                            }
                                        }
                                    }
                                }
                                if (hit) {
                                    int oldR = ts->s.R;
                                    if (!sa && !sb) {
                                        int hi = (ii > jj) ? ii : jj, lo = (ii > jj) ? jj : ii;
                                        turbo_remove_term(ts, hi); turbo_remove_term(ts, lo);
                                    } else if (!sa) {
                                        turbo_set_factor(ts, jj, ax_b, nb, sb);
                                        int last = ts->s.R - 1; turbo_remove_term(ts, ii);
                                        turbo_reduce_term(ts, (jj == last) ? ii : jj);
                                    } else if (!sb) {
                                        turbo_set_factor(ts, ii, ax_a, na, sa);
                                        int last = ts->s.R - 1; turbo_remove_term(ts, jj);
                                        turbo_reduce_term(ts, (ii == last) ? jj : ii);
                                    } else {
                                        turbo_set_factor(ts, ii, ax_a, na, sa);
                                        turbo_set_factor(ts, jj, ax_b, nb, sb);
                                        turbo_reduce_all(ts);
                                    }
                                    if (ts->s.R < oldR) return oldR - ts->s.R;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int turbo_plus(TurboState *ts, uint64_t *rng) {
    if (ts->s.R >= MAX_R - 2 || ts->s.R < 2) return 0;
    for (int att = 0; att < 16; att++) {
        int i = (int)(xorshift64(rng) % (uint64_t)ts->s.R);
        int j = (int)(xorshift64(rng) % (uint64_t)(ts->s.R - 1)); if (j >= i) j++;
        uint64_t r = xorshift64(rng);
        int axis = (int)(r % 3ULL), sig = (r & 4ULL) ? 1 : -1, sig2 = (r & 8ULL) ? 1 : -1;
        int rel = (ts->s.sgn[i] == ts->s.sgn[j]) ? 1 : -1;
        int ax2 = (axis + 1) % 3, ax3 = (axis + 2) % 3;
        F3Vec fi = ts->s.f[axis][i], fj = ts->s.f[axis][j];
        F3Vec nf = (sig > 0) ? f3_sub(fi, fj) : f3_add(fi, fj);
        int sc = f3_canon(&nf); if (!sc) continue;
        F3Vec g2i = ts->s.f[ax2][i], g2j = ts->s.f[ax2][j], g3i = ts->s.f[ax3][i], g3j = ts->s.f[ax3][j];
        F3Vec ng2j = (sig2 > 0) ? f3_add(g2j, g2i) : f3_sub(g2j, g2i);
        F3Vec ng3k = (sig * sig2 * rel > 0) ? f3_sub(g3i, g3j) : f3_add(g3i, g3j);
        int sc2 = f3_canon(&ng2j), sc3 = f3_canon(&ng3k); if (!sc2 || !sc3) continue;
        int k = ts->s.R++;
        ts->s.f[axis][k] = fj; ts->s.h[axis][k] = f3_hash(fj);
        ts->s.f[ax2][k] = g2i; ts->s.h[ax2][k] = f3_hash(g2i);
        ts->s.f[ax3][k] = ng3k; ts->s.h[ax3][k] = f3_hash(ng3k);
        ts->s.sgn[k] = (int8_t)(ts->s.sgn[i] * sig * sc3);
        for (int a = 0; a < 3; a++) ht_add(&ts->ht[a], k, ts->s.f[a][k], ts->s.h[a][k]);
        turbo_set_factor(ts, i, axis, nf, sc); turbo_set_factor(ts, j, ax2, ng2j, sc2);
        turbo_reduce_all(ts);
        return 1;
    }
    return 0;
}

static int sym_pack(int i, int j, int n) { int a = i < j ? i : j, b = i < j ? j : i; return (a * (2 * n - a - 1)) / 2 + b; }
static int skew_pack(int i, int j, int n) { int a = i < j ? i : j, b = i < j ? j : i; return (a * (2 * n - a - 1)) / 2 + (b - a - 1); }
static int struct_dim(char st, int n) { return st == 'g' ? n * n : (st == 'k' ? n * (n - 1) / 2 : n * (n + 1) / 2); }
static int left_policy(char st, int i, int j, int n, int *alpha, int *sgn) {
    if (st == 'g') { *alpha = i * n + j; *sgn = 1; return 1; }
    if (st == 'u') { *alpha = sym_pack(i, j, n); *sgn = 1; return j >= i; }
    if (st == 'l') { *alpha = sym_pack(i, j, n); *sgn = 1; return j <= i; }
    if (st == 's') { *alpha = sym_pack(i, j, n); *sgn = 1; return 1; }
    if (st == 'k') { if (i == j) return 0; *alpha = skew_pack(i, j, n); *sgn = (i < j) ? 1 : -1; return 1; }
    if (st == 'w') { *alpha = sym_pack(i, j, n); *sgn = (i <= j) ? 1 : -1; return 1; }
    return 0;
}
static int right_policy(char st, int j, int k, int n, int *beta, int *sgn) {
    if (st == 'g') { *beta = j * n + k; *sgn = 1; return 1; }
    if (st == 'u') { *beta = sym_pack(j, k, n); *sgn = 1; return j <= k; }
    if (st == 'l') { *beta = sym_pack(j, k, n); *sgn = 1; return j >= k; }
    if (st == 's') { *beta = sym_pack(j, k, n); *sgn = 1; return 1; }
    if (st == 'k') { if (j == k) return 0; *beta = skew_pack(j, k, n); *sgn = (j < k) ? 1 : -1; return 1; }
    if (st == 'w') { *beta = sym_pack(j, k, n); *sgn = (j <= k) ? 1 : -1; return 1; }
    return 0;
}
static inline void canon_term(F3Scheme *s, int r) {
    int s0 = f3_canon(&s->f[0][r]), s1 = f3_canon(&s->f[1][r]), s2 = f3_canon(&s->f[2][r]);
    if (!s0 || !s1 || !s2) { s->sgn[r] = 0; return; }
    s->sgn[r] = (int8_t)(s->sgn[r] * s0 * s1 * s2);
    for (int a = 0; a < 3; a++) s->h[a][r] = f3_hash(s->f[a][r]);
}
static int build_struct_mm_seed(F3Scheme *s, const char *target, int8_t **T_out) {
    if (strlen(target) != 3) return 0;
    char op0 = target[0], op1 = target[1]; int n = target[2] - '0';
    if (n < 2 || n > 8 || !strchr("gulskw", op0)) return 0;
    int is_t = (op1 == 't'); if (!is_t && !strchr("gulskw", op1)) return 0;
    int da = struct_dim(op0, n), db = is_t ? da : struct_dim(op1, n);
    int packed_c = is_t || (op0 == 'u' && op1 == 'u');
    int dc = packed_c ? (n * (n + 1) / 2) : (n * n);
    if (da > 64 || db > 64 || dc > 64) return 0;
    memset(s, 0, sizeof(*s)); s->da = da; s->db = db; s->dc = dc; s->R = 0;
    int8_t *T = (int8_t *)calloc((size_t)(da * db * dc), 1);
    if (is_t) {
        for (int i = 0; i < n; i++) for (int k = i; k < n; k++) {
            int g = sym_pack(i, k, n);
            for (int j = 0; j < n; j++) { int a, sa, b, sb; if (left_policy(op0, i, j, n, &a, &sa) && left_policy(op0, k, j, n, &b, &sb)) T[(a * db + b) * dc + g] += (int8_t)(sa * sb); }
        }
    } else {
        for (int i = 0; i < n; i++) for (int k = 0; k < n; k++) {
            if (packed_c && i > k) continue;
            int g = packed_c ? sym_pack(i, k, n) : (i * n + k);
            for (int j = 0; j < n; j++) { int a, sa, b, sb; if (left_policy(op0, i, j, n, &a, &sa) && right_policy(op1, j, k, n, &b, &sb)) T[(a * db + b) * dc + g] += (int8_t)(sa * sb); }
        }
    }
    for (int a = 0; a < da; a++) for (int b = 0; b < db; b++) for (int c = 0; c < dc; c++) {
        int v = ((T[(a * db + b) * dc + c] % 3) + 3) % 3; if (!v) continue;
        if (s->R >= MAX_R) continue;
        int r = s->R++;
        s->f[0][r] = f3_set_bit(f3_zero(), a, 1); s->f[1][r] = f3_set_bit(f3_zero(), b, 1); s->f[2][r] = f3_set_bit(f3_zero(), c, 1);
        s->sgn[r] = (v == 1) ? 1 : -1; canon_term(s, r);
    }
    *T_out = T; return 1;
}
static int f3_verify(const F3Scheme *s, const int8_t *T);
static char *parse_f3_terms_array(char *p, F3Scheme *s) {
    s->R = 0;
    while (p && *p && s->R < MAX_R) {
        while (*p && *p != '[' && *p != ']') p++;
        if (*p != '[') break;
        p++;
        int sg = (int)strtol(p, &p, 10);
        s->f[0][s->R] = f3_zero(); s->f[1][s->R] = f3_zero(); s->f[2][s->R] = f3_zero(); s->sgn[s->R] = (sg >= 0) ? 1 : -1;
        p = strchr(p, '['); if (!p) break; p++;
        for (int i = 0; i < s->da; i++) { int v = (int)strtol(p, &p, 10); if (v) s->f[0][s->R] = f3_set_bit(s->f[0][s->R], i, v); if (*p == ',') p++; }
        p = strchr(p, '['); if (!p) break; p++;
        for (int i = 0; i < s->db; i++) { int v = (int)strtol(p, &p, 10); if (v) s->f[1][s->R] = f3_set_bit(s->f[1][s->R], i, v); if (*p == ',') p++; }
        p = strchr(p, '['); if (!p) break; p++;
        for (int i = 0; i < s->dc; i++) { int v = (int)strtol(p, &p, 10); if (v) s->f[2][s->R] = f3_set_bit(s->f[2][s->R], i, v); if (*p == ',') p++; }
        canon_term(s, s->R); if (s->sgn[s->R] != 0) s->R++;
        p = strchr(p, ']'); if (p) p++; p = strchr(p, ']'); if (p) p++;
    }
    if (p && *p == ']') p++;
    return p;
}

static int load_f3_json_pool(const F3Scheme *tmpl, const char *path, F3Scheme *out, int max_n, const int8_t *T) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1); size_t nr = fread(buf, 1, (size_t)sz, f); buf[nr] = 0; fclose(f);
    int n = 0;
    char *p = strstr(buf, "\"terms\"");
    if (p) {
        p = strchr(p, '['); if (p) p++;
        F3Scheme s = *tmpl;
        parse_f3_terms_array(p, &s);
        if (s.R > 0 && f3_verify(&s, T) && n < max_n) out[n++] = s;
    }
    p = strstr(buf, "\"extra_candidates\"");
    if (p) {
        p = strchr(p, '['); if (p) p++;
        while (p && *p && n < max_n) {
            while (*p && *p != '[' && *p != ']') p++;
            if (*p != '[') break;
            p++;
            F3Scheme s = *tmpl;
            p = parse_f3_terms_array(p, &s);
            if (s.R > 0 && f3_verify(&s, T)) out[n++] = s;
        }
    }
    free(buf); return n;
}
static int f3_verify(const F3Scheme *s, const int8_t *T) {
    int da = s->da, db = s->db, dc = s->dc, sz = da * db * dc;
    int *got = (int *)calloc((size_t)sz, sizeof(int));
    for (int r = 0; r < s->R; r++) {
        int sr = s->sgn[r];
        for (int i = 0; i < da; i++) { int ui = f3_get(s->f[0][r], i); if (!ui) continue; int sui = sr * ui;
            for (int j = 0; j < db; j++) { int vj = f3_get(s->f[1][r], j); if (!vj) continue; int p = sui * vj;
                for (int k = 0; k < dc; k++) { int wk = f3_get(s->f[2][r], k); if (wk) got[(i * db + j) * dc + k] += p * wk; } } }
    }
    int ok = 1; for (int idx = 0; idx < sz; idx++) if (((got[idx] % 3) + 3) % 3 != ((T[idx] % 3) + 3) % 3) { ok = 0; break; }
    free(got); return ok;
}
static int f3_add_cost(const F3Scheme *s) {
    int c = 0;
    for (int r = 0; r < s->R; r++) {
        int nu = __builtin_popcountll(s->f[0][r].lo | s->f[0][r].hi), nv = __builtin_popcountll(s->f[1][r].lo | s->f[1][r].hi);
        if (nu > 1) c += nu - 1;
        if (nv > 1) c += nv - 1;
    }
    for (int k = 0; k < s->dc; k++) { int nw = 0; for (int r = 0; r < s->R; r++) if (f3_get(s->f[2][r], k)) nw++; if (nw > 1) c += nw - 1; }
    return c;
}
static uint64_t f3_sig(const F3Scheme *s) {
    uint64_t h = (uint64_t)s->R * 0x9E3779B97F4A7C15ULL;
    for (int r = 0; r < s->R; r++) {
        uint64_t th = s->h[0][r] ^ (s->h[1][r] * 0xBF58476D1CE4E5B9ULL) ^ (s->h[2][r] * 0x94D049BB133111EBULL);
        if (s->sgn[r] < 0) th ^= 0xD1B54A32D192ED03ULL;
        h += th ^ (th >> 23);
    }
    return h;
}

/* Shared level state for Beam Search */
#define MAX_POOL 512
static F3Scheme *G_CUR_POOL = NULL;
static int G_CUR_N = 0;
static F3Scheme *G_NEXT_POOL = NULL;
static uint64_t G_NEXT_SIGS[MAX_POOL];
static int G_NEXT_N = 0;
static int G_POOL_CAP = 200;
static int G_LEVEL_R = 0;
static int G_PATH_LIM = 300000;
static int G_PLUS_LIM = 40000;
static int G_USE_PLUS = 0;
static int G_MAX_ATT = 600;
static volatile int G_ATT = 0;
static volatile int G_STOP_LVL = 0;
static double G_MAX_SEC = 30.0;
static clock_t G_T0 = 0;
static uint64_t G_TOTAL_FLIPS = 0;

#ifdef _WIN32
static CRITICAL_SECTION G_LOCK;
static void glock(void) { EnterCriticalSection(&G_LOCK); }
static void gunlock(void) { LeaveCriticalSection(&G_LOCK); }
static DWORD WINAPI beam_worker(LPVOID arg)
#else
static pthread_mutex_t G_LOCK = PTHREAD_MUTEX_INITIALIZER;
static void glock(void) { pthread_mutex_lock(&G_LOCK); }
static void gunlock(void) { pthread_mutex_unlock(&G_LOCK); }
static void *beam_worker(void *arg)
#endif
{
    uint64_t tid = (uint64_t)(uintptr_t)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)clock() * 0x94D049BB133111EBULL) ^ ((uint64_t)G_LEVEL_R * 0xD1B54A32D192ED03ULL);
    TurboState *ts = (TurboState *)malloc(sizeof(TurboState));
    uint64_t my_flips = 0;

    while (!G_STOP_LVL) {
        if (((double)(clock() - G_T0) / CLOCKS_PER_SEC) >= G_MAX_SEC) { G_STOP_LVL = 1; break; }
        int att;
        glock();
        if (G_NEXT_N >= G_POOL_CAP || G_ATT >= G_MAX_ATT) { G_STOP_LVL = 1; gunlock(); break; }
        att = G_ATT++;
        int pick = (int)(xorshift64(&rng) % (uint64_t)G_CUR_N);
        ts->s = G_CUR_POOL[pick];
        gunlock();
        (void)att;

        turbo_rebuild_ht(ts);
        int cur_best = ts->s.R;
        int since_imp = 0;
        for (int st = 0; st < G_PATH_LIM && !G_STOP_LVL; st++) {
            if ((st & 16383) == 0 && ((double)(clock() - G_T0) / CLOCKS_PER_SEC) >= G_MAX_SEC) { G_STOP_LVL = 1; break; }
            int drop;
            if (ts->s.R == G_LEVEL_R && (st & 63) == 0) {
                drop = turbo_greedy_reduce(ts);
                if (drop == 0) drop = turbo_flip(ts, &rng);
            } else {
                drop = turbo_flip(ts, &rng);
            }
            my_flips++;
            if (drop < 0) {
                if (G_USE_PLUS && turbo_plus(ts, &rng)) { since_imp = 0; continue; }
                break;
            }
            if (ts->s.R < G_LEVEL_R) {
                uint64_t sg = f3_sig(&ts->s);
                glock();
                int dup = 0;
                for (int k = 0; k < G_NEXT_N; k++) if (G_NEXT_SIGS[k] == sg) { dup = 1; break; }
                if (!dup && G_NEXT_N < G_POOL_CAP) {
                    G_NEXT_POOL[G_NEXT_N] = ts->s;
                    G_NEXT_SIGS[G_NEXT_N] = sg;
                    G_NEXT_N++;
                    if (G_NEXT_N >= G_POOL_CAP) G_STOP_LVL = 1;
                }
                gunlock();
                break;
            }
            if (ts->s.R < cur_best) { cur_best = ts->s.R; since_imp = 0; }
            else since_imp++;
            if (G_USE_PLUS && since_imp >= G_PLUS_LIM && ts->s.R <= G_LEVEL_R + 4) {
                turbo_plus(ts, &rng);
                since_imp = 0;
            }
        }
    }
    glock(); G_TOTAL_FLIPS += my_flips; gunlock();
    free(ts);
    return 0;
}

int main(int argc, char **argv) {
    set_low_prio();
#ifdef _WIN32
    InitializeCriticalSection(&G_LOCK);
#endif
    const char *target   = (argc > 1) ? argv[1] : "kk4";
    G_MAX_SEC            = (argc > 2) ? atof(argv[2]) : 20.0;
    const char *out_path = (argc > 3) ? argv[3] : "beam_f3.json";
    int target_r         = (argc > 4) ? atoi(argv[4]) : 1;
    G_POOL_CAP           = (argc > 5) ? atoi(argv[5]) : 200;
    if (G_POOL_CAP > MAX_POOL) G_POOL_CAP = MAX_POOL;
    const char *seed_j   = (argc > 6 && argv[6][0] && strcmp(argv[6], "-") != 0) ? argv[6] : NULL;
    int lift_k           = (argc > 7) ? atoi(argv[7]) : 0;

    F3Scheme init; int8_t *T = NULL;
    if (!build_struct_mm_seed(&init, target, &T)) { fprintf(stderr, "Bad target %s\n", target); return 1; }
    G_CUR_POOL = (F3Scheme *)malloc(MAX_POOL * sizeof(F3Scheme));
    G_NEXT_POOL = (F3Scheme *)malloc(MAX_POOL * sizeof(F3Scheme));
    TurboState *ts0 = (TurboState *)malloc(sizeof(TurboState));
    F3Scheme *loaded = (F3Scheme *)malloc(MAX_POOL * sizeof(F3Scheme));
    int n_loaded = 0;
    if (seed_j) {
        n_loaded = load_f3_json_pool(&init, seed_j, loaded, G_POOL_CAP, T);
        if (n_loaded == 0) { fprintf(stderr, "Failed loading %s\n", seed_j); return 1; }
        for (int i = 0; i < n_loaded; i++) {
            ts0->s = loaded[i]; turbo_rebuild_ht(ts0); turbo_reduce_all(ts0); loaded[i] = ts0->s;
        }
        init = loaded[0];
        printf("Loaded %d verified F_3 scheme(s) from %s (R=%d)\n", n_loaded, seed_j, init.R);
    } else {
        ts0->s = init; turbo_rebuild_ht(ts0); turbo_reduce_all(ts0); init = ts0->s;
        loaded[0] = init; n_loaded = 1;
    }
    if (!f3_verify(&init, T)) { fprintf(stderr, "Init verification FAILED!\n"); return 1; }

    G_T0 = clock();

    if (lift_k > 0) {
        /* Warm-Cloud Saddle Expansion: scatter G_POOL_CAP diverse schemes across ALL loaded seeds! */
        uint64_t rng = 0x123456789ABCDEFULL ^ (uint64_t)time(NULL);
        G_CUR_N = 0;
        for (int c = 0; c < G_POOL_CAP; c++) {
            ts0->s = loaded[c % n_loaded]; turbo_rebuild_ht(ts0);
            for (int k = 0; k < lift_k; k++) {
                turbo_plus(ts0, &rng);
                for (int w = 0; w < 200; w++) turbo_flip(ts0, &rng);
            }
            for (int w = 0; w < 1500; w++) {
                turbo_flip(ts0, &rng);
                if (ts0->s.R < init.R) break;
            }
            G_CUR_POOL[G_CUR_N++] = ts0->s;
        }
        int maxR = 0, minR = 999;
        for (int c = 0; c < G_CUR_N; c++) { if (G_CUR_POOL[c].R > maxR) maxR = G_CUR_POOL[c].R; if (G_CUR_POOL[c].R < minR) minR = G_CUR_POOL[c].R; }
        if (minR < init.R) {
            int keep = 0;
            for (int c = 0; c < G_CUR_N; c++) if (G_CUR_POOL[c].R == minR) G_CUR_POOL[keep++] = G_CUR_POOL[c];
            G_CUR_N = keep; G_LEVEL_R = minR;
        } else {
            G_LEVEL_R = maxR;
        }
        printf("Warm-Cloud expanded from %d seed(s) at R=%d (+%d kicks) -> %d schemes (minR=%d, start level=%d)\n",
               n_loaded, init.R, lift_k, G_CUR_N, minR, G_LEVEL_R);
    } else {
        for (int i = 0; i < n_loaded; i++) G_CUR_POOL[i] = loaded[i];
        G_CUR_N = n_loaded; G_LEVEL_R = init.R;
    }
    free(loaded);
    free(ts0);

    printf("================================================================================\n");
    printf("AXIOM-FORGE v3 BEAM O(1) F_3 | target=%s (%dx%dx%d) | start R=%d | pool=%d | %.0fs\n",
           target, init.da, init.db, init.dc, G_LEVEL_R, G_POOL_CAP, G_MAX_SEC);
    printf("================================================================================\n");
    fflush(stdout);

    F3Scheme *best_pool = (F3Scheme *)malloc(MAX_POOL * sizeof(F3Scheme));
    int best_r = G_CUR_POOL[0].R;
    for (int i = 0; i < G_CUR_N; i++) if (G_CUR_POOL[i].R < best_r) best_r = G_CUR_POOL[i].R;
    int best_pool_n = 0;
    for (int i = 0; i < G_CUR_N; i++) if (G_CUR_POOL[i].R == best_r) best_pool[best_pool_n++] = G_CUR_POOL[i];

    while (G_LEVEL_R > target_r && ((double)(clock() - G_T0) / CLOCKS_PER_SEC) < G_MAX_SEC) {
        G_NEXT_N = 0; G_ATT = 0; G_STOP_LVL = 0;
        /* Pure flip descent (no plus!) until we stall or reach frontier — matches flip-cpd's sparsity preservation! */
        int near_frontier = (lift_k > 0 && G_LEVEL_R <= init.R);
        G_USE_PLUS = near_frontier ? 1 : 0;
        G_PATH_LIM = near_frontier ? 400000 : 80000;
        G_PLUS_LIM = 25000;
        G_MAX_ATT  = near_frontier ? 5000 : 1200;

#ifdef _WIN32
        HANDLE th[4];
        for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, beam_worker, (LPVOID)(uintptr_t)t, 0, NULL);
        WaitForMultipleObjects(4, th, TRUE, INFINITE);
        for (int t = 0; t < 4; t++) CloseHandle(th[t]);
#else
        pthread_t th[4];
        for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, beam_worker, (void *)(uintptr_t)t);
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
#endif
        /* If pure-flip descent stalled (0 reductions), automatically retry this level with plus-transitions! */
        if (G_NEXT_N == 0 && !G_USE_PLUS && ((double)(clock() - G_T0) / CLOCKS_PER_SEC) < G_MAX_SEC) {
            printf("  [BEAM %.2fs] Pure-flip stalled at R=%d -> retrying with plus-transitions...\n",
                   (double)(clock() - G_T0) / CLOCKS_PER_SEC, G_LEVEL_R);
            fflush(stdout);
            G_USE_PLUS = 1; G_ATT = 0; G_STOP_LVL = 0; G_PATH_LIM = 300000; G_PLUS_LIM = 30000; G_MAX_ATT = 2500;
#ifdef _WIN32
            for (int t = 0; t < 4; t++) th[t] = CreateThread(NULL, 0, beam_worker, (LPVOID)(uintptr_t)t, 0, NULL);
            WaitForMultipleObjects(4, th, TRUE, INFINITE);
            for (int t = 0; t < 4; t++) CloseHandle(th[t]);
#else
            for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, beam_worker, (void *)(uintptr_t)t);
            for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
#endif
        }
        if (G_NEXT_N == 0) {
            printf("  [BEAM %.2fs] Level R=%d -> no reduction after %d attempts. Stopping.\n",
                   (double)(clock() - G_T0) / CLOCKS_PER_SEC, G_LEVEL_R, G_ATT);
            fflush(stdout);
            break;
        }
        int min_next = 999;
        for (int i = 0; i < G_NEXT_N; i++) if (G_NEXT_POOL[i].R < min_next) min_next = G_NEXT_POOL[i].R;
        /* Keep schemes at min_next if plenty, else all G_NEXT_POOL */
        int cnt_min = 0;
        for (int i = 0; i < G_NEXT_N; i++) if (G_NEXT_POOL[i].R == min_next) cnt_min++;
        if (cnt_min >= 8 || min_next == G_LEVEL_R - 1) {
            int k = 0;
            for (int i = 0; i < G_NEXT_N; i++) if (G_NEXT_POOL[i].R == min_next) G_CUR_POOL[k++] = G_NEXT_POOL[i];
            G_CUR_N = k; G_LEVEL_R = min_next;
        } else {
            memcpy(G_CUR_POOL, G_NEXT_POOL, (size_t)G_NEXT_N * sizeof(F3Scheme));
            G_CUR_N = G_NEXT_N; G_LEVEL_R = G_LEVEL_R - 1;
        }
        printf("  [BEAM %.2fs] Reached R=%d (pool=%d, att=%d, %.1fM flips)\n",
               (double)(clock() - G_T0) / CLOCKS_PER_SEC, G_LEVEL_R, G_CUR_N, G_ATT, (double)G_TOTAL_FLIPS / 1e6);
        fflush(stdout);
        if (min_next < best_r) {
            best_r = min_next;
            best_pool_n = 0;
            for (int i = 0; i < G_CUR_N; i++) if (G_CUR_POOL[i].R == best_r) best_pool[best_pool_n++] = G_CUR_POOL[i];
        }
    }

    /* Pick sparsest verified scheme in best_pool and save up to 32 distinct candidates */
    int best_idx = 0, best_add = 999999;
    for (int i = 0; i < best_pool_n; i++) {
        int ac = f3_add_cost(&best_pool[i]);
        if (ac < best_add) { best_add = ac; best_idx = i; }
    }
    F3Scheme best = best_pool[best_idx];
    int ok = f3_verify(&best, T);
    double elapsed = (double)(clock() - G_T0) / CLOCKS_PER_SEC;
    printf("\n>>> FINAL BEAM F_3 [%s]: R=%d (adds=%d, pool=%d) | verified_mod3=%s | %.2fM flips in %.2fs (%.2fM flips/s)\n",
           target, best.R, best_add, best_pool_n, ok ? "PASS" : "FAIL",
           (double)G_TOTAL_FLIPS / 1e6, elapsed, (double)G_TOTAL_FLIPS / 1e6 / (elapsed > 0 ? elapsed : 1));

    if (ok) {
        FILE *f = fopen(out_path, "w");
        if (f) {
            int n_extra = (best_pool_n - 1 < 64) ? (best_pool_n - 1) : 64;
            fprintf(f, "{\n  \"target\": \"%s\",\n  \"field\": \"F_3\",\n  \"da\": %d, \"db\": %d, \"dc\": %d,\n  \"rank\": %d,\n  \"adds\": %d,\n  \"terms\": [\n",
                    target, best.da, best.db, best.dc, best.R, best_add);
            for (int r = 0; r < best.R; r++) {
                fprintf(f, "    [%d, [", (int)best.sgn[r]);
                for (int i = 0; i < best.da; i++) fprintf(f, "%d%s", f3_get(best.f[0][r], i), (i + 1 < best.da) ? "," : "");
                fprintf(f, "], [");
                for (int j = 0; j < best.db; j++) fprintf(f, "%d%s", f3_get(best.f[1][r], j), (j + 1 < best.db) ? "," : "");
                fprintf(f, "], [");
                for (int k = 0; k < best.dc; k++) fprintf(f, "%d%s", f3_get(best.f[2][r], k), (k + 1 < best.dc) ? "," : "");
                fprintf(f, "]]%s\n", (r + 1 < best.R) ? "," : "");
            }
            fprintf(f, "  ],\n  \"extra_candidates\": [\n");
            int written = 0;
            for (int c = 0; c < best_pool_n && written < n_extra; c++) {
                if (c == best_idx || !f3_verify(&best_pool[c], T)) continue;
                const F3Scheme *cs = &best_pool[c];
                fprintf(f, "    [\n");
                for (int r = 0; r < cs->R; r++) {
                    fprintf(f, "      [%d, [", (int)cs->sgn[r]);
                    for (int i = 0; i < cs->da; i++) fprintf(f, "%d%s", f3_get(cs->f[0][r], i), (i + 1 < cs->da) ? "," : "");
                    fprintf(f, "], [");
                    for (int j = 0; j < cs->db; j++) fprintf(f, "%d%s", f3_get(cs->f[1][r], j), (j + 1 < cs->db) ? "," : "");
                    fprintf(f, "], [");
                    for (int k = 0; k < cs->dc; k++) fprintf(f, "%d%s", f3_get(cs->f[2][r], k), (k + 1 < cs->dc) ? "," : "");
                    fprintf(f, "]]%s\n", (r + 1 < cs->R) ? "," : "");
                }
                written++;
                fprintf(f, "    ]%s\n", (written < n_extra) ? "," : "");
            }
            fprintf(f, "  ]\n}\n");
            fclose(f);
            printf("Saved BEAM F_3 (+ %d distinct candidates at R=%d) to %s\n", written, best.R, out_path);
        }
    }
    free(G_CUR_POOL); free(G_NEXT_POOL); free(best_pool); free(T);
#ifdef _WIN32
    DeleteCriticalSection(&G_LOCK);
#endif
    return ok ? 0 : 1;
}
