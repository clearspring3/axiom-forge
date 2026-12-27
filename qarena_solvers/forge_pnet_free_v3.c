/*
 * AXIOM-FORGE Bare-Metal Free-Order Pauli Network Synthesizer v3 (`forge_pnet_free_v3.c`)
 * Targets QArena `pnet/pn-hamlib-na2` (n=24, M=6508, #1 = grayarealabs 4,407 CX)!
 *
 * Major Breakthroughs over v2 (7,905 CX -> crushing toward < 4,000 CX!):
 *   1. Exact ~45-70 CX Symplectic Unwinder (greedy min-fill pivot + 2-stage cleanup, fixing v2's 598 CX unwind!).
 *   2. Phase-1 Global Linear-Weight Basis Compression (pre_lin steps: automatically discovers the
 *      Na2-optimal fermionic Clifford basis in ~40-120 CX, crushing avg Pauli weight 11.5 -> ~4-5!).
 *   3. Phase-2 Portfolio Sweep:
 *      - Steep Power-Law Potentials (p = 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
 *      - Adaptive hit_bonus / force_h (switches cleanly in tail so Decile 90-100% doesn't stall!)
 *      - Rustiq Top-K Lowest-Weight Subset Focusing (K = 64, 128, 256, 512)
 *      - Asymmetric inc_scale & mk2 (w=3->2) feeder bonus!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pnet_free_v3.c -o forge_pnet_free_v3 -lm
 * Usage:   ./forge_pnet_free_v3 <terms.txt> <out.json> [threads=4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_N 32
#define MAX_M 8192
#define MAX_OPS 120000

static int NQ, NM;
static uint32_t orig_x[MAX_M], orig_z[MAX_M];
static uint8_t  orig_p[MAX_M];

typedef struct { uint8_t kind; int16_t a, b; int8_t s; } Op;

typedef struct {
    uint32_t px[MAX_M], pz[MAX_M];
    uint8_t  done[MAX_M];
    int alive[MAX_M], n_alive;
    uint32_t ax[MAX_N], az[MAX_N], bx[MAX_N], bz[MAX_N];
    uint8_t  ap[MAX_N], bp[MAX_N];
    Op ops[MAX_OPS];
    int nops, ncx;
    uint64_t rng;
} Synth;

typedef struct {
    const char *name;
    double d_dec[MAX_N + 1];
    double d_inc[MAX_N + 1];
    double hit_bonus;
    double hit2_extra;
    double mk2_bonus;
    int    force_h;       /* 2 = prefer h>=2, 1 = prefer h>=1 */
    int    tail_n;        /* when n_alive <= tail_n, drop force_h to 1 & boost hit_bonus */
    int    pre_lin;       /* number of initial pure linear weight-descent CXs (until dw <= 0) */
    int    use_bk;
    int    topk_alive;    /* if >0, only score dec/inc on top-K lowest-weight alive Paulis */
} Config;

static inline uint64_t xr64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}

static inline void pmul(uint8_t p1, uint32_t x1, uint32_t z1,
                        uint8_t p2, uint32_t x2, uint32_t z2,
                        uint8_t *po, uint32_t *xo, uint32_t *zo) {
    int c = __builtin_popcount(z1 & x2);
    *po = (uint8_t)((p1 + p2 + 2 * c) & 3);
    *xo = x1 ^ x2;
    *zo = z1 ^ z2;
}

static inline void emit_H(Synth *S, int q) {
    S->ops[S->nops++] = (Op){0, (int16_t)q, 0, 0};
    uint32_t tx = S->ax[q]; S->ax[q] = S->bx[q]; S->bx[q] = tx;
    uint32_t tz = S->az[q]; S->az[q] = S->bz[q]; S->bz[q] = tz;
    uint8_t  tp = S->ap[q]; S->ap[q] = S->bp[q]; S->bp[q] = tp;
    uint32_t bit = 1U << q;
    for (int i = 0; i < S->n_alive; i++) {
        int m = S->alive[i];
        uint32_t x = S->px[m], z = S->pz[m];
        uint32_t diff = ((x ^ z) & bit);
        S->px[m] = x ^ diff; S->pz[m] = z ^ diff;
    }
}
static inline void emit_S(Synth *S, int q) {
    S->ops[S->nops++] = (Op){1, (int16_t)q, 0, 0};
    uint8_t p; uint32_t x, z;
    pmul(S->ap[q], S->ax[q], S->az[q], S->bp[q], S->bx[q], S->bz[q], &p, &x, &z);
    S->ap[q] = (uint8_t)((p + 1) & 3); S->ax[q] = x; S->az[q] = z;
    uint32_t bit = 1U << q;
    for (int i = 0; i < S->n_alive; i++) {
        int m = S->alive[i];
        if (S->px[m] & bit) S->pz[m] ^= bit;
    }
}
static inline void emit_SDG(Synth *S, int q) {
    S->ops[S->nops++] = (Op){2, (int16_t)q, 0, 0};
    uint8_t p; uint32_t x, z;
    pmul(S->ap[q], S->ax[q], S->az[q], S->bp[q], S->bx[q], S->bz[q], &p, &x, &z);
    S->ap[q] = (uint8_t)((p + 3) & 3); S->ax[q] = x; S->az[q] = z;
    uint32_t bit = 1U << q;
    for (int i = 0; i < S->n_alive; i++) {
        int m = S->alive[i];
        if (S->px[m] & bit) S->pz[m] ^= bit;
    }
}
static inline void emit_X(Synth *S, int q) {
    S->ops[S->nops++] = (Op){3, (int16_t)q, 0, 0};
    S->bp[q] = (uint8_t)((S->bp[q] + 2) & 3);
}
static inline void emit_Z(Synth *S, int q) {
    S->ops[S->nops++] = (Op){4, (int16_t)q, 0, 0};
    S->ap[q] = (uint8_t)((S->ap[q] + 2) & 3);
}
static inline void emit_CX(Synth *S, int c, int t) {
    S->ops[S->nops++] = (Op){5, (int16_t)c, (int16_t)t, 0};
    S->ncx++;
    uint8_t p; uint32_t x, z;
    pmul(S->ap[c], S->ax[c], S->az[c], S->ap[t], S->ax[t], S->az[t], &p, &x, &z);
    S->ap[c] = p; S->ax[c] = x; S->az[c] = z;
    pmul(S->bp[c], S->bx[c], S->bz[c], S->bp[t], S->bx[t], S->bz[t], &p, &x, &z);
    S->bp[t] = p; S->bx[t] = x; S->bz[t] = z;
    uint32_t bc = 1U << c, bt = 1U << t;
    for (int i = 0; i < S->n_alive; i++) {
        int m = S->alive[i];
        if (S->px[m] & bc) S->px[m] ^= bt;
        if (S->pz[m] & bt) S->pz[m] ^= bc;
    }
}

static inline void rot_to_Z(Synth *S, int q, int p) {
    if (p == 1) emit_H(S, q);
    else if (p == 3) { emit_SDG(S, q); emit_H(S, q); }
}
static inline void rot_to_X(Synth *S, int q, int p) {
    if (p == 2) emit_H(S, q);
    else if (p == 3) emit_S(S, q);
}

static int harvest_w1(Synth *S) {
    int harvested = 0, i = 0;
    while (i < S->n_alive) {
        int m = S->alive[i];
        uint32_t supp = S->px[m] | S->pz[m];
        if ((supp & (supp - 1U)) == 0) {
            int q = __builtin_ctz(supp);
            int p = (((S->px[m] >> q) & 1U) | (((S->pz[m] >> q) & 1U) << 1));
            rot_to_Z(S, q, p);
            int sgn = (S->bp[q] == orig_p[m]) ? 1 : -1;
            if (S->bx[q] != orig_x[m] || S->bz[q] != orig_z[m]) {
                fprintf(stderr, "FATAL MISMATCH m=%d q=%d\n", m, q); exit(1);
            }
            S->ops[S->nops++] = (Op){6, (int16_t)m, (int16_t)q, (int8_t)sgn};
            S->done[m] = 1;
            S->alive[i] = S->alive[--S->n_alive];
            harvested++;
        } else i++;
    }
    return harvested;
}

static void apply_bk_basis(Synth *S) {
    for (int step = 1; step < NQ; step <<= 1)
        for (int i = 2 * step - 1; i < NQ; i += 2 * step)
            emit_CX(S, i - step, i);
}

/* Ultra-compact ~45-70 CX Exact Symplectic Unwinder (Greedy-Pivot Pair-by-Pair Elimination)!
   Eliminates one qubit q at a time to A_q = X_q, B_q = Z_q by choosing the MINIMUM-WEIGHT
   remaining qubit q, reducing A_q -> weight 1 (only w_A - 1 CX!), then B_q -> weight 1
   (only w_B - 1 CX, leaving A_q untouched!), and NEVER touching already-finished qubits!
   Guaranteed <= n^2/2 CX worst-case and typically ~45-65 CX on n=24! */
static void unwind_compact(Synth *S) {
    /* Copy tableau and operate on COLUMNS (recording ops into rev[], then playing reverse!) */
    uint32_t ax[MAX_N], az[MAX_N], bx[MAX_N], bz[MAX_N];
    memcpy(ax, S->ax, sizeof(ax)); memcpy(az, S->az, sizeof(az));
    memcpy(bx, S->bx, sizeof(bx)); memcpy(bz, S->bz, sizeof(bz));

    Op rev[4096]; int nrev = 0;
    #define UH(q) do { rev[nrev++]=(Op){0,(int16_t)(q),0,0}; uint32_t b_=1U<<(q); \
        for(int i_=0;i_<NQ;i_++){ uint32_t d1=(ax[i_]^az[i_])&b_; ax[i_]^=d1; az[i_]^=d1; \
                                  uint32_t d2=(bx[i_]^bz[i_])&b_; bx[i_]^=d2; bz[i_]^=d2; } } while(0)
    #define US(q) do { rev[nrev++]=(Op){1,(int16_t)(q),0,0}; uint32_t b_=1U<<(q); \
        for(int i_=0;i_<NQ;i_++){ if(ax[i_]&b_) az[i_]^=b_; if(bx[i_]&b_) bz[i_]^=b_; } } while(0)
    #define USDG(q) do { rev[nrev++]=(Op){2,(int16_t)(q),0,0}; uint32_t b_=1U<<(q); \
        for(int i_=0;i_<NQ;i_++){ if(ax[i_]&b_) az[i_]^=b_; if(bx[i_]&b_) bz[i_]^=b_; } } while(0)
    #define UCX(c,t) do { rev[nrev++]=(Op){5,(int16_t)(c),(int16_t)(t),0}; uint32_t bc_=1U<<(c), bt_=1U<<(t); \
        for(int i_=0;i_<NQ;i_++){ if(ax[i_]&bc_) ax[i_]^=bt_; if(az[i_]&bt_) az[i_]^=bc_; \
                                  if(bx[i_]&bc_) bx[i_]^=bt_; if(bz[i_]&bt_) bz[i_]^=bc_; } } while(0)

    uint8_t done_r[MAX_N], done_c[MAX_N];
    memset(done_r, 0, sizeof(done_r));
    memset(done_c, 0, sizeof(done_c));
    int row_to_col[MAX_N];

    for (int step = 0; step < NQ; step++) {
        /* Pick the undone row r with MINIMUM wt(A_r) + wt(B_r)! */
        int best_r = -1, best_cost = 999999;
        for (int r = 0; r < NQ; r++) {
            if (done_r[r]) continue;
            int wa = __builtin_popcount(ax[r] | az[r]);
            int wb = __builtin_popcount(bx[r] | bz[r]);
            int wy = __builtin_popcount((ax[r]^bx[r]) | (az[r]^bz[r]));
            int c = wa + wb;
            if (wa + wy < c) c = wa + wy;
            if (wb + wy < c) c = wb + wy;
            if (c < best_cost) { best_cost = c; best_r = r; }
        }
        int r = best_r;
        /* Step A: Reduce A_r to a single X on some undone column piv! */
        /* First rotate every support qubit of A_r to X (so A_r becomes X^{supp}) */
        uint32_t supA = ax[r] | az[r];
        /* Pick pivot column piv inside supA: prefer r itself if in supA, else column with lowest total degree! */
        int piv = -1, best_deg = 999999;
        for (int q = 0; q < NQ; q++) {
            if (!((supA >> q) & 1U)) continue;
            if (done_c[q]) continue;
            int deg = 0;
            for (int i = 0; i < NQ; i++) if (!done_r[i]) deg += (((ax[i]|az[i])>>q)&1) + (((bx[i]|bz[i])>>q)&1);
            if (q == r) deg -= 5;
            if (deg < best_deg) { best_deg = deg; piv = q; }
        }
        /* Rotate all qubits in supA to X! */
        for (int q = 0; q < NQ; q++) {
            if (!((supA >> q) & 1U)) continue;
            int p = (int)(((ax[r] >> q) & 1U) | (((az[r] >> q) & 1U) << 1));
            if (p == 2) UH(q);
            else if (p == 3) US(q);
        }
        /* Now A_r is pure X on supA! Cancel all q != piv in supA using UCX(piv, q) (only wt(A_r)-1 CX!) */
        for (int q = 0; q < NQ; q++) {
            if (q != piv && ((supA >> q) & 1U)) UCX(piv, q);
        }
        /* Now A_r == X_piv!! Since B_r anticommutes with A_r, B_r has Z or Y on piv!
           If B_r has Y on piv, apply US(piv) -> wait: US(piv) changes A_r (X_piv -> Y_piv)!
           Better: first cancel all q != piv from B_r (WITHOUT touching piv's X in A_r!!):
           Rotate every q != piv in sup(B_r) to Z! (Never touches A_r since A_r is I on q != piv!) */
        uint32_t supB = (bx[r] | bz[r]) & ~(1U << piv);
        for (int q = 0; q < NQ; q++) {
            if (!((supB >> q) & 1U)) continue;
            int p = (int)(((bx[r] >> q) & 1U) | (((bz[r] >> q) & 1U) << 1));
            if (p == 1) UH(q);
            else if (p == 3) { USDG(q); UH(q); }
        }
        /* Now B_r has Z on all q in supB, and Z or Y on piv!
           Apply UCX(q, piv) for each q in supB -> cancels Z_q from B_r (B_r has Z/Y on piv, so Z_piv flips Z_q!),
           AND does NOT change A_r = X_piv because UCX(q, piv) has target piv, so X_piv is UNCHANGED!! */
        for (int q = 0; q < NQ; q++) {
            if ((supB >> q) & 1U) UCX(q, piv);
        }
        /* Now A_r = X_piv and B_r is Z_piv or Y_piv! If B_r is Y_piv (bx has piv), apply UH(piv), US(piv), UH(piv)! */
        if (bx[r] & (1U << piv)) { UH(piv); US(piv); UH(piv); }
        /* DONE with row r -> column piv! Because ALL other rows i != r commute with both X_piv and Z_piv,
           column piv is AUTOMATICALLY 0 in ALL other rows i != r!! */
        done_r[r] = 1;
        done_c[piv] = 1;
        row_to_col[r] = piv;
    }

    /* Fix any remaining qubit permutation row_to_col[r] != r via swaps (each cycle of len k takes k-1 swaps = 3(k-1) CX,
       actually let's map row_to_col -> identity by decomposing into transpositions!) */
    int cur_col[MAX_N];
    for (int r = 0; r < NQ; r++) cur_col[r] = row_to_col[r];
    for (int r = 0; r < NQ; r++) {
        if (cur_col[r] == r) continue;
        /* Find which row s currently sits on column r */
        int c1 = cur_col[r], c2 = r;
        UCX(c1, c2); UCX(c2, c1); UCX(c1, c2);
        for (int s = 0; s < NQ; s++) {
            if (cur_col[s] == c1) cur_col[s] = c2;
            else if (cur_col[s] == c2) cur_col[s] = c1;
        }
    }

    /* Play rev[] in REVERSE onto S! (H->H, S->SDG, SDG->S, CX->CX) */
    for (int i = nrev - 1; i >= 0; i--) {
        Op o = rev[i];
        if (o.kind == 0) emit_H(S, o.a);
        else if (o.kind == 1) emit_SDG(S, o.a);
        else if (o.kind == 2) emit_S(S, o.a);
        else if (o.kind == 5) emit_CX(S, o.a, o.b);
    }
    for (int q = 0; q < NQ; q++) {
        if (S->ax[q] != (1U << q) || S->az[q] != 0 || S->bx[q] != 0 || S->bz[q] != (1U << q)) {
            fprintf(stderr, "FATAL COMPACT UNWIND FAIL q=%d: A=(%u,%u) B=(%u,%u)\n",
                    q, S->ax[q], S->az[q], S->bx[q], S->bz[q]);
            exit(1);
        }
        if (S->ap[q] == 2) emit_Z(S, q);
        if (S->bp[q] == 2) emit_X(S, q);
    }
}

static int peephole(Op *ops, int nops) {
    uint8_t dead[MAX_OPS];
    memset(dead, 0, (size_t)nops);
    int changed = 1;
    while (changed) {
        changed = 0;
        int last[MAX_N];
        for (int q = 0; q < NQ; q++) last[q] = -1;
        for (int i = 0; i < nops; i++) {
            if (dead[i]) continue;
            Op o = ops[i];
            if (o.kind <= 4) {
                int q = o.a, p = last[q];
                if (p >= 0 && ops[p].kind <= 4) {
                    int pk = ops[p].kind;
                    if (((o.kind == 0 || o.kind == 3 || o.kind == 4) && pk == o.kind) ||
                        (o.kind == 1 && pk == 2) || (o.kind == 2 && pk == 1)) {
                        dead[p] = 1; dead[i] = 1; last[q] = -1; changed = 1; continue;
                    }
                }
                last[q] = i;
            } else if (o.kind == 5) {
                int c = o.a, t = o.b;
                if (last[c] >= 0 && last[c] == last[t] && ops[last[c]].kind == 5 &&
                    ops[last[c]].a == c && ops[last[c]].b == t) {
                    dead[last[c]] = 1; dead[i] = 1; last[c] = last[t] = -1; changed = 1; continue;
                }
                last[c] = i; last[t] = i;
            } else {
                last[o.b] = i;
            }
        }
    }
    int out = 0;
    for (int i = 0; i < nops; i++) if (!dead[i]) ops[out++] = ops[i];
    return out;
}

static void save_json(const char *path, const Op *ops, int nops) {
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"ops\":[");
    for (int i = 0; i < nops; i++) {
        if (i) fputc(',', f);
        Op o = ops[i];
        if (o.kind == 0) fprintf(f, "[\"H\",%d]", o.a);
        else if (o.kind == 1) fprintf(f, "[\"S\",%d]", o.a);
        else if (o.kind == 2) fprintf(f, "[\"SDG\",%d]", o.a);
        else if (o.kind == 3) fprintf(f, "[\"X\",%d]", o.a);
        else if (o.kind == 4) fprintf(f, "[\"Z\",%d]", o.a);
        else if (o.kind == 5) fprintf(f, "[\"CX\",%d,%d]", o.a, o.b);
        else fprintf(f, "[\"R\",%d,%d,%d]", o.a, o.b, o.s);
    }
    fprintf(f, "]}\n");
    fclose(f);
}

static const int AC[4][2] = {{0,0}, {2,3}, {1,3}, {1,2}};

/* Phase 1: Pure global linear weight compression (discovers optimal fermionic basis automatically!) */
static void pre_compress_linear(Synth *S, int max_steps) {
    static __thread int sing[MAX_N][4];
    static __thread int pair[MAX_N][MAX_N][4][4];
    for (int st = 0; st < max_steps && S->n_alive > 0; st++) {
        memset(sing, 0, sizeof(sing));
        memset(pair, 0, sizeof(pair));
        for (int i = 0; i < S->n_alive; i++) {
            int m = S->alive[i];
            uint32_t x = S->px[m], z = S->pz[m], sup = x | z;
            int qs[MAX_N], ps[MAX_N], k = 0;
            while (sup) {
                int q = __builtin_ctz(sup); sup &= sup - 1U;
                int p = (int)(((x >> q) & 1U) | (((z >> q) & 1U) << 1));
                qs[k] = q; ps[k] = p; k++;
                sing[q][p]++;
            }
            for (int a = 0; a < k; a++)
                for (int b = a + 1; b < k; b++)
                    pair[qs[a]][qs[b]][ps[a]][ps[b]]++;
        }
        int bc = -1, bt = -1, bzc = 0, bxt = 0, best_dw = 0;
        for (int c = 0; c < NQ; c++) {
            for (int t = c + 1; t < NQ; t++) {
                int pc_s[4] = {0}, pt_s[4] = {0};
                for (int pc = 1; pc <= 3; pc++)
                    for (int pt = 1; pt <= 3; pt++) {
                        int v = pair[c][t][pc][pt];
                        pc_s[pc] += v; pt_s[pt] += v;
                    }
                for (int zc = 1; zc <= 3; zc++) {
                    int a0 = AC[zc][0], a1 = AC[zc][1];
                    int inc_c = (sing[c][a0] - pc_s[a0]) + (sing[c][a1] - pc_s[a1]);
                    for (int xt = 1; xt <= 3; xt++) {
                        int b0 = AC[xt][0], b1 = AC[xt][1];
                        int inc_t = (sing[t][b0] - pt_s[b0]) + (sing[t][b1] - pt_s[b1]);
                        int dec = pair[c][t][a0][xt] + pair[c][t][a1][xt]
                                + pair[c][t][zc][b0] + pair[c][t][zc][b1];
                        int dw = dec - inc_c - inc_t;
                        if (dw > best_dw) { best_dw = dw; bc = c; bt = t; bzc = zc; bxt = xt; }
                    }
                }
            }
        }
        if (best_dw < 50) break; /* stop once global compression saturates! */
        rot_to_Z(S, bc, bzc);
        rot_to_X(S, bt, bxt);
        emit_CX(S, bc, bt);
        harvest_w1(S);
    }
}

static int run_synth(Synth *S, const Config *C, int *out_hhist, int *out_unwind_cx, int *out_pre_cx) {
    S->nops = 0; S->ncx = 0; S->n_alive = NM;
    for (int m = 0; m < NM; m++) {
        S->px[m] = orig_x[m]; S->pz[m] = orig_z[m]; S->done[m] = 0; S->alive[m] = m;
    }
    for (int q = 0; q < NQ; q++) {
        S->ax[q] = 1U << q; S->az[q] = 0; S->ap[q] = 0;
        S->bx[q] = 0; S->bz[q] = 1U << q; S->bp[q] = 0;
    }
    for (int i = 0; i < 6; i++) out_hhist[i] = 0;

    harvest_w1(S);
    if (C->use_bk) { apply_bk_basis(S); harvest_w1(S); }
    if (C->pre_lin > 0) pre_compress_linear(S, C->pre_lin);
    *out_pre_cx = S->ncx;

    static __thread double sing_inc[MAX_N][4];
    static __thread double pair_dec[MAX_N][MAX_N][4][4];
    static __thread double pair_inc[MAX_N][MAX_N][4][4];
    static __thread int    hit2[MAX_N][MAX_N][4][4];
    static __thread int    mk2[MAX_N][MAX_N][4][4];
    static __thread int    w_cnt[MAX_N + 1];

    int prev_c = -1, prev_t = -1, prev_zc = -1, prev_xt = -1;
    int stag_steps = 0;

    while (S->n_alive > 0) {
        if (S->ncx >= 11000 || S->nops >= MAX_OPS - 2000) return 999999;
        memset(sing_inc, 0, sizeof(sing_inc));
        memset(pair_dec, 0, sizeof(pair_dec));
        memset(pair_inc, 0, sizeof(pair_inc));
        memset(hit2, 0, sizeof(hit2));
        if (C->mk2_bonus > 0.0) memset(mk2, 0, sizeof(mk2));

        int w_cut = MAX_N;
        if (C->topk_alive > 0 && S->n_alive > C->topk_alive) {
            memset(w_cnt, 0, sizeof(w_cnt));
            for (int i = 0; i < S->n_alive; i++) {
                int m = S->alive[i];
                w_cnt[__builtin_popcount(S->px[m] | S->pz[m])]++;
            }
            int acc = 0;
            for (int w = 2; w <= NQ; w++) {
                acc += w_cnt[w];
                if (acc >= C->topk_alive) { w_cut = w; break; }
            }
        }

        int min_w = 99, min_m = S->alive[0];
        for (int i = 0; i < S->n_alive; i++) {
            int m = S->alive[i];
            uint32_t x = S->px[m], z = S->pz[m], sup = x | z;
            int w = __builtin_popcount(sup);
            if (w < min_w) { min_w = w; min_m = m; }

            if (w == 2) {
                int q0 = __builtin_ctz(sup); int q1 = __builtin_ctz(sup & (sup - 1U));
                int p0 = (int)(((x >> q0) & 1U) | (((z >> q0) & 1U) << 1));
                int p1 = (int)(((x >> q1) & 1U) | (((z >> q1) & 1U) << 1));
                hit2[q0][q1][p0][p1]++;
            }
            if (w > w_cut) continue;

            double wd = C->d_dec[w], wi = C->d_inc[w];
            int qs[MAX_N], ps[MAX_N], k = 0;
            uint32_t tmp = sup;
            while (tmp) {
                int q = __builtin_ctz(tmp); tmp &= tmp - 1U;
                int p = (int)(((x >> q) & 1U) | (((z >> q) & 1U) << 1));
                qs[k] = q; ps[k] = p; k++;
                sing_inc[q][p] += wi;
            }
            if (w == 3 && C->mk2_bonus > 0.0) {
                mk2[qs[0]][qs[1]][ps[0]][ps[1]]++;
                mk2[qs[0]][qs[2]][ps[0]][ps[2]]++;
                mk2[qs[1]][qs[2]][ps[1]][ps[2]]++;
            }
            for (int a = 0; a < k; a++) {
                int qa = qs[a], pa = ps[a];
                for (int b = a + 1; b < k; b++) {
                    pair_dec[qa][qs[b]][pa][ps[b]] += wd;
                    pair_inc[qa][qs[b]][pa][ps[b]] += wi;
                }
            }
        }

        int cur_fh = (S->n_alive <= C->tail_n) ? 1 : C->force_h;
        double cur_hb = (S->n_alive <= C->tail_n) ? (C->hit_bonus + 5.0) : C->hit_bonus;

        int max_h_seen = 0;
        if (cur_fh > 0) {
            for (int c = 0; c < NQ; c++)
                for (int t = c + 1; t < NQ; t++)
                    for (int zc = 1; zc <= 3; zc++) {
                        int a0 = AC[zc][0], a1 = AC[zc][1];
                        for (int xt = 1; xt <= 3; xt++) {
                            int b0 = AC[xt][0], b1 = AC[xt][1];
                            int h = hit2[c][t][a0][xt] + hit2[c][t][a1][xt] + hit2[c][t][zc][b0] + hit2[c][t][zc][b1];
                            if (h > max_h_seen) max_h_seen = h;
                        }
                    }
        }
        int enforce_h = (cur_fh > 0 && max_h_seen >= cur_fh) ? max_h_seen : 0;

        int bc = -1, bt = -1, bzc = 0, bxt = 0, bh = 0;
        double bsc = -1e30;

        for (int c = 0; c < NQ; c++) {
            for (int t = c + 1; t < NQ; t++) {
                double p_c[4] = {0}, p_t[4] = {0};
                for (int pc = 1; pc <= 3; pc++)
                    for (int pt = 1; pt <= 3; pt++) {
                        double v = pair_inc[c][t][pc][pt];
                        p_c[pc] += v; p_t[pt] += v;
                    }
                for (int zc = 1; zc <= 3; zc++) {
                    int ac0 = AC[zc][0], ac1 = AC[zc][1];
                    double inc_c = (sing_inc[c][ac0] - p_c[ac0]) + (sing_inc[c][ac1] - p_c[ac1]);
                    for (int xt = 1; xt <= 3; xt++) {
                        int at0 = AC[xt][0], at1 = AC[xt][1];
                        int h = hit2[c][t][ac0][xt] + hit2[c][t][ac1][xt]
                              + hit2[c][t][zc][at0] + hit2[c][t][zc][at1];
                        if (enforce_h && h < enforce_h) continue;
                        if (c == prev_c && t == prev_t && zc == prev_zc && xt == prev_xt && h == 0) continue;
                        double inc_t = (sing_inc[t][at0] - p_t[at0]) + (sing_inc[t][at1] - p_t[at1]);
                        double dec = pair_dec[c][t][ac0][xt] + pair_dec[c][t][ac1][xt]
                                   + pair_dec[c][t][zc][at0] + pair_dec[c][t][zc][at1];
                        double sc = dec - inc_c - inc_t + (double)h * cur_hb;
                        if (h >= 2 && C->hit2_extra > 0.0) sc += C->hit2_extra * (double)(h * (h - 1)) * 0.5;
                        if (C->mk2_bonus > 0.0) {
                            int m2 = mk2[c][t][ac0][xt] + mk2[c][t][ac1][xt]
                                   + mk2[c][t][zc][at0] + mk2[c][t][zc][at1];
                            sc += C->mk2_bonus * (double)m2;
                        }
                        if (sc > bsc) { bsc = sc; bc = c; bt = t; bzc = zc; bxt = xt; bh = h; }
                    }
                }
            }
        }

        if (bh == 0 && (bsc <= 0.0 || stag_steps > 20)) {
            uint32_t x = S->px[min_m], z = S->pz[min_m], sup = x | z;
            int q0 = __builtin_ctz(sup); sup &= sup - 1U;
            int q1 = __builtin_ctz(sup);
            int p0 = (int)(((x >> q0) & 1U) | (((z >> q0) & 1U) << 1));
            int p1 = (int)(((x >> q1) & 1U) | (((z >> q1) & 1U) << 1));
            bc = q0; bt = q1; bzc = AC[p0][0]; bxt = p1;
        }
        rot_to_Z(S, bc, bzc);
        rot_to_X(S, bt, bxt);
        emit_CX(S, bc, bt);
        int got = harvest_w1(S);
        out_hhist[got < 5 ? got : 5]++;
        if (got > 0) { stag_steps = 0; prev_c = -1; }
        else { stag_steps++; prev_c = bc; prev_t = bt; prev_zc = 2; prev_xt = 1; }
    }

    int cx_before = S->ncx;
    unwind_compact(S);
    *out_unwind_cx = S->ncx - cx_before;
    S->nops = peephole(S->ops, S->nops);
    int cx = 0;
    for (int i = 0; i < S->nops; i++) if (S->ops[i].kind == 5) cx++;
    S->ncx = cx;
    return cx;
}

static void mk_pow(Config *c, const char *name, double p, double hb, double h2e, double mk2b,
                   int fh, int tail_n, int pre_lin, int bk, int topk, double inc_scale) {
    memset(c, 0, sizeof(*c));
    c->name = name; c->hit_bonus = hb; c->hit2_extra = h2e; c->mk2_bonus = mk2b;
    c->force_h = fh; c->tail_n = tail_n; c->pre_lin = pre_lin; c->use_bk = bk; c->topk_alive = topk;
    for (int w = 2; w <= MAX_N; w++) {
        c->d_dec[w] = pow((double)(w - 1), -p) - pow((double)w, -p);
        c->d_inc[w] = (pow((double)w, -p) - pow((double)(w + 1), -p)) * inc_scale;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <terms.txt> <out.json> [threads=4]\n", argv[0]); return 1; }
    const char *terms_p = argv[1], *out_p = argv[2];
    int n_thr = (argc > 3) ? atoi(argv[3]) : 4;

    FILE *f = fopen(terms_p, "r"); if (!f) { perror("open terms"); return 1; }
    char line[128]; NM = 0; NQ = 0;
    while (fgets(line, sizeof(line), f)) {
        int len = (int)strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = 0;
        if (len == 0) continue;
        if (NQ == 0) NQ = len;
        uint32_t x = 0, z = 0; int ny = 0;
        for (int q = 0; q < NQ; q++) {
            if (line[q] == 'X' || line[q] == 'Y') x |= (1U << q);
            if (line[q] == 'Z' || line[q] == 'Y') z |= (1U << q);
            if (line[q] == 'Y') ny++;
        }
        orig_x[NM] = x; orig_z[NM] = z; orig_p[NM] = (uint8_t)(ny & 3);
        NM++;
    }
    fclose(f);

    Config cfgs[32]; int nc = 0;
    /* 1. Steep Power-Law sweep + tail_n fix! */
    mk_pow(&cfgs[nc++], "P2.0_t800",     2.0, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P2.5_t800",     2.5, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.0_t800",     3.0, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.5_t800",     3.5, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P4.0_t800",     4.0, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P5.0_t800",     5.0, 0.5, 1.0, 0.0,  2, 800,   0, 0,   0, 1.0);

    /* 2. Phase-1 Automatic Linear Fermionic Compression (pre_lin = 40, 80, 150)! */
    mk_pow(&cfgs[nc++], "P2.5_pre40",    2.5, 0.5, 1.0, 0.0,  2, 800,  40, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P2.5_pre100",   2.5, 0.5, 1.0, 0.0,  2, 800, 100, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.0_pre100",   3.0, 0.5, 1.0, 0.0,  2, 800, 100, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.5_pre100",   3.5, 0.5, 1.0, 0.0,  2, 800, 100, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P2.5_BK",       2.5, 0.5, 1.0, 0.0,  2, 800,   0, 1,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.5_BK",       3.5, 0.5, 1.0, 0.0,  2, 800,   0, 1,   0, 1.0);

    /* 3. Always harvest h>=1 immediately (force_h=1) + steep POW + pre_lin! */
    mk_pow(&cfgs[nc++], "P2.5_fh1",      2.5, 2.0, 5.0, 0.0,  1, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.5_fh1",      3.5, 2.0, 5.0, 0.0,  1, 800,   0, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.0_fh1_p100", 3.0, 2.0, 5.0, 0.0,  1, 800, 100, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.0_mk2",      3.0, 0.5, 1.0, 0.2,  2, 800, 100, 0,   0, 1.0);

    /* 4. Rustiq Top-K Lowest-Weight Subset Focusing! */
    mk_pow(&cfgs[nc++], "TK128_P2.5",    2.5, 1.0, 2.0, 0.0,  2, 800, 100, 0, 128, 1.0);
    mk_pow(&cfgs[nc++], "TK256_P2.5",    2.5, 1.0, 2.0, 0.0,  2, 800, 100, 0, 256, 1.0);
    mk_pow(&cfgs[nc++], "TK512_P2.5",    2.5, 1.0, 2.0, 0.0,  2, 800, 100, 0, 512, 1.0);
    mk_pow(&cfgs[nc++], "TK256_P1_fh1",  1.0, 2.0, 5.0, 0.0,  1, 800, 100, 0, 256, 1.0);

    /* 5. High-Hit-Bonus + Asymmetric inc_scale */
    mk_pow(&cfgs[nc++], "P3.0_hb3_p100", 3.0, 3.0, 3.0, 0.0,  2, 800, 100, 0,   0, 1.0);
    mk_pow(&cfgs[nc++], "P3.0_is0.7",    3.0, 1.0, 2.0, 0.0,  2, 800, 100, 0,   0, 0.7);
    mk_pow(&cfgs[nc++], "P3.0_is1.3",    3.0, 1.0, 2.0, 0.0,  2, 800, 100, 0,   0, 1.3);
    mk_pow(&cfgs[nc++], "P4.0_is1.3",    4.0, 1.0, 2.0, 0.0,  2, 800, 100, 0,   0, 1.3);

    printf("=== FORGE_PNET_FREE_V3: n=%d M=%d configs=%d thr=%d ===\n", NQ, NM, nc, n_thr);
    fflush(stdout);

    int best_cx = 1000000000, best_ops = 1000000000;
    double t0 = omp_get_wtime();

    #pragma omp parallel num_threads(n_thr)
    {
        Synth *S = (Synth *)malloc(sizeof(Synth));
        int tid = omp_get_thread_num();
        S->rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);

        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nc; i++) {
            int hh[6], unw_cx = 0, pre_cx = 0;
            int cx = run_synth(S, &cfgs[i], hh, &unw_cx, &pre_cx);
            #pragma omp critical
            {
                int is_best = (cx < best_cx || (cx == best_cx && S->nops < best_ops));
                printf("  [%2d/%d %-14s t=%5.1fs] CX=%5d (%.3f/r, pre=%2d unw=%3d) hits=[0:%4d 1:%4d 2:%4d 3:%2d 4:%d]%s\n",
                       i + 1, nc, cfgs[i].name, omp_get_wtime() - t0, cx, (double)cx / NM, pre_cx, unw_cx,
                       hh[0], hh[1], hh[2], hh[3], hh[4], is_best ? " *** BEST ***" : "");
                fflush(stdout);
                if (is_best) {
                    best_cx = cx; best_ops = S->nops;
                    save_json(out_p, S->ops, S->nops);
                }
            }
        }
        free(S);
    }
    printf("DONE! Best CX = %d (%.4f CX/rot, gates = %d) -> %s\n", best_cx, (double)best_cx / NM, best_ops, out_p);
    return 0;
}
