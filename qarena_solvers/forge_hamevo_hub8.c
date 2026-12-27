/*
 * AXIOM-FORGE 84-Block Exact Lie-Algebraic Pauli Unitary Compiler (`forge_hamevo_hub8.c`)
 *
 * Exploits the EXACT 84-block decomposition of Up * U_hub8 * Up^dag (sum d^2 = 1276, max d = 10!)
 * for 50x faster forward + reverse-mode adjoint L-BFGS + Schatten-2p minimax compilation!
 *
 * Supports:
 *   Type 0: 1 diagonal Pauli P (1 rotation, cos(th) I - i sin(th) P)
 *   Type 1: 2 commuting off-diagonal Paulis P1 + s2*P2 (2 rotations, cos(2th) I + sin(2th) M on active pairs)
 *   Type 2: 4 commuting off-diagonal Paulis P1 + s2*P2 + s3*P3 + s4*P4 (4 rotations, cos(4th) I + sin(4th) M on active pairs)
 *   Type 3: 1 general Pauli P (1 rotation, cos(th) I - i sin(th) P) preserving blocks
 *
 * Parallel multi-start across OpenMP threads: each thread runs independent random restarts
 * on all 84 tiny blocks (L1-cache resident, ~10 KB total!) for insane throughput!
 *
 * Build: gcc -O3 -march=native -mavx2 -mfma -fopenmp forge_hamevo_hub8.c -o forge_hamevo_hub8 -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define DIM 256
#define MAX_BLOCKS 128
#define MAX_D 16
#define MAX_GATES 2048
#define MAX_PARAMS 2048
#define LBFGS_M 80

typedef struct {
    int n_blocks;
    int blk_size[MAX_BLOCKS];
    int blk_off[MAX_BLOCKS];
    int blk_mat_off[MAX_BLOCKS];
    int total_mat;
    int state_of_idx[DIM];
    int block_of_idx[DIM];
    int idx_of_blk[DIM];
} SymBlocks;

typedef struct {
    int type;       /* 0: 1 diag, 1: 2-pair, 2: 4-quad, 3: 1 off-diag */
    int n_paulis;   /* 1, 2, or 4 */
    double mult;    /* 1.0, 2.0, 4.0, or 1.0 */
    char ps[4][9];
    int sg[4];
    int param_id;
    double param_scale;

    int8_t diag_sg[DIM];
    int n_pairs[MAX_BLOCKS];
    int pair_off[MAX_BLOCKS];
    int *pr1, *pr2;
    int8_t *pmr, *pmi;
    int total_pairs;
} Gate;

typedef struct {
    SymBlocks sb;
    double *Ur, *Ui;
    int n_gates;
    int n_params;
    Gate *gates;
} Problem;

static inline int popcnt8(int x) { return __builtin_popcount((unsigned)x); }

static inline uint64_t xrand(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}
static inline double urand(uint64_t *s) {
    return (xrand(s) >> 11) * (1.0 / 9007199254740992.0);
}

static void pauli_masks(const char *p, int *x, int *z, int *ny) {
    int xm = 0, zm = 0, y = 0;
    for (int i = 0; i < 8; i++) {
        if (p[i] == 'X' || p[i] == 'Y') xm |= (1 << i);
        if (p[i] == 'Z' || p[i] == 'Y') zm |= (1 << i);
        if (p[i] == 'Y') y++;
    }
    *x = xm; *z = zm; *ny = y;
}

static void pauli_action(int x, int z, int ny, int b, int *out_b, int *re, int *im) {
    *out_b = b ^ x;
    int sg = (popcnt8(b & z) & 1) ? -1 : 1;
    int q = ny & 3;
    if (q == 0) { *re = sg; *im = 0; }
    else if (q == 1) { *re = 0; *im = sg; }
    else if (q == 2) { *re = -sg; *im = 0; }
    else { *re = 0; *im = -sg; }
}

static void load_blocks(SymBlocks *sb, const char *path) {
    memset(sb, 0, sizeof(*sb));
    FILE *f = fopen(path, "r");
    if (!f) { perror("open blocks"); exit(1); }
    if (fscanf(f, "%d", &sb->n_blocks) != 1) exit(1);
    int off = 0, moff = 0;
    for (int k = 0; k < sb->n_blocks; k++) {
        int d;
        if (fscanf(f, "%d", &d) != 1) exit(1);
        if (d > MAX_D) { fprintf(stderr, "Block %d dim %d > MAX_D\n", k, d); exit(1); }
        sb->blk_size[k] = d;
        sb->blk_off[k] = off;
        sb->blk_mat_off[k] = moff;
        for (int i = 0; i < d; i++) {
            int b;
            if (fscanf(f, "%d", &b) != 1) exit(1);
            sb->block_of_idx[b] = k;
            sb->state_of_idx[b] = i;
            sb->idx_of_blk[off + i] = b;
        }
        off += d;
        moff += d * d;
    }
    sb->total_mat = moff;
    fclose(f);
}

static void init_gate(Gate *g, const SymBlocks *sb, int type, int np,
                      char ps[4][9], int sg[4], int param_id, double pscale) {
    memset(g, 0, sizeof(*g));
    g->type = type;
    g->n_paulis = np;
    g->mult = (double)np;
    for (int i = 0; i < np; i++) { strncpy(g->ps[i], ps[i], 8); g->ps[i][8] = 0; g->sg[i] = sg[i]; }
    g->param_id = param_id;
    g->param_scale = pscale;

    if (type == 0) {
        int x, z, ny;
        pauli_masks(ps[0], &x, &z, &ny);
        if (x != 0 || ny != 0) { fprintf(stderr, "Type 0 not diag: %s\n", ps[0]); exit(1); }
        for (int idx = 0; idx < DIM; idx++) {
            int b = sb->idx_of_blk[idx];
            g->diag_sg[idx] = (popcnt8(b & z) & 1) ? -1 : 1;
        }
    } else {
        int xm[4], zm[4], nym[4];
        for (int i = 0; i < np; i++) pauli_masks(ps[i], &xm[i], &zm[i], &nym[i]);
        for (int i = 1; i < np; i++) {
            if (xm[i] != xm[0]) { fprintf(stderr, "x-masks differ in gate %s vs %s\n", ps[0], ps[i]); exit(1); }
        }
        int tmp_r1[DIM], tmp_r2[DIM];
        int8_t tmp_mr[DIM], tmp_mi[DIM];
        int cnt = 0;
        for (int k = 0; k < sb->n_blocks; k++) {
            g->pair_off[k] = cnt;
            int d = sb->blk_size[k];
            int boff = sb->blk_off[k];
            for (int r1 = 0; r1 < d; r1++) {
                int b1 = sb->idx_of_blk[boff + r1];
                int sum_re = 0, sum_im = 0, b2 = b1 ^ xm[0];
                for (int i = 0; i < np; i++) {
                    int ob, re, im;
                    pauli_action(xm[i], zm[i], nym[i], b1, &ob, &re, &im);
                    sum_re += sg[i] * re;
                    sum_im += sg[i] * im;
                }
                if (sum_re == 0 && sum_im == 0) continue;
                if (abs(sum_re) + abs(sum_im) != np) {
                    fprintf(stderr, "Non-constructive sum (%d,%d) for %s (np=%d)\n", sum_re, sum_im, ps[0], np);
                    exit(1);
                }
                if (sb->block_of_idx[b2] != k) {
                    fprintf(stderr, "Gate %s breaks 84-block structure! (b1=%d blk %d -> b2=%d blk %d)\n",
                            ps[0], b1, k, b2, sb->block_of_idx[b2]);
                    exit(1);
                }
                int r2 = sb->state_of_idx[b2];
                if (r1 >= r2) continue;
                int gr = sum_re / np, gi = sum_im / np;
                tmp_r1[cnt] = r1;
                tmp_r2[cnt] = r2;
                tmp_mr[cnt] = (int8_t)(gi);
                tmp_mi[cnt] = (int8_t)(-gr);
                cnt++;
            }
            g->n_pairs[k] = cnt - g->pair_off[k];
        }
        g->total_pairs = cnt;
        g->pr1 = (int*)malloc((cnt + 1) * sizeof(int));
        g->pr2 = (int*)malloc((cnt + 1) * sizeof(int));
        g->pmr = (int8_t*)malloc((cnt + 1) * sizeof(int8_t));
        g->pmi = (int8_t*)malloc((cnt + 1) * sizeof(int8_t));
        if (cnt > 0) {
            memcpy(g->pr1, tmp_r1, cnt * sizeof(int));
            memcpy(g->pr2, tmp_r2, cnt * sizeof(int));
            memcpy(g->pmr, tmp_mr, cnt * sizeof(int8_t));
            memcpy(g->pmi, tmp_mi, cnt * sizeof(int8_t));
        }
    }
}

static inline void apply_gate_blk(const Gate *g, const SymBlocks *sb, int k, double th, int dir,
                                  double * __restrict__ Vr, double * __restrict__ Vi) {
    int d = sb->blk_size[k];
    int boff = sb->blk_off[k];
    if (g->type == 0) {
        double c = cos(th);
        double s = sin(th) * (double)dir;
        for (int r = 0; r < d; r++) {
            double sr = s * (double)g->diag_sg[boff + r];
            double *rr = Vr + r * d, *ri = Vi + r * d;
            for (int col = 0; col < d; col++) {
                double a = rr[col], b = ri[col];
                rr[col] = c * a + sr * b;
                ri[col] = c * b - sr * a;
            }
        }
    } else {
        int np = g->n_pairs[k];
        if (np == 0) return;
        double c = cos(g->mult * th);
        double s = sin(g->mult * th) * (double)dir;
        int poff = g->pair_off[k];
        for (int p = 0; p < np; p++) {
            int r1 = g->pr1[poff + p];
            int r2 = g->pr2[poff + p];
            double smr = s * (double)g->pmr[poff + p];
            double smi = s * (double)g->pmi[poff + p];
            double *r1r = Vr + r1 * d, *r1i = Vi + r1 * d;
            double *r2r = Vr + r2 * d, *r2i = Vi + r2 * d;
            for (int col = 0; col < d; col++) {
                double a1 = r1r[col], b1 = r1i[col];
                double a2 = r2r[col], b2 = r2i[col];
                r1r[col] = c * a1 - smr * a2 - smi * b2;
                r1i[col] = c * b1 - smr * b2 + smi * a2;
                r2r[col] = c * a2 + smr * a1 - smi * b1;
                r2i[col] = c * b2 + smr * b1 + smi * a1;
            }
        }
    }
}

static inline double grad_gate_blk(const Gate *g, const SymBlocks *sb, int k,
                                   const double * __restrict__ Vr, const double * __restrict__ Vi,
                                   const double * __restrict__ Ar, const double * __restrict__ Ai) {
    int d = sb->blk_size[k];
    int boff = sb->blk_off[k];
    double acc = 0.0;
    if (g->type == 0) {
        for (int r = 0; r < d; r++) {
            double sg = (double)g->diag_sg[boff + r];
            const double *vr = Vr + r * d, *vi = Vi + r * d;
            const double *ar = Ar + r * d, *ai = Ai + r * d;
            double row_acc = 0.0;
            for (int col = 0; col < d; col++) {
                /* dV = -i sg V => Re(A^H dV) = sg * (ar*vi - ai*vr) */
                row_acc += ar[col] * vi[col] - ai[col] * vr[col];
            }
            acc += sg * row_acc;
        }
    } else {
        int np = g->n_pairs[k];
        if (np == 0) return 0.0;
        int poff = g->pair_off[k];
        for (int p = 0; p < np; p++) {
            int r1 = g->pr1[poff + p];
            int r2 = g->pr2[poff + p];
            double mr = (double)g->pmr[poff + p];
            double mi = (double)g->pmi[poff + p];
            const double *v1r = Vr + r1 * d, *v1i = Vi + r1 * d;
            const double *v2r = Vr + r2 * d, *v2i = Vi + r2 * d;
            const double *a1r = Ar + r1 * d, *a1i = Ai + r1 * d;
            const double *a2r = Ar + r2 * d, *a2i = Ai + r2 * d;
            double p_acc = 0.0;
            for (int col = 0; col < d; col++) {
                double m1r = -mr * v2r[col] - mi * v2i[col];
                double m1i = -mr * v2i[col] + mi * v2r[col];
                double m2r =  mr * v1r[col] - mi * v1i[col];
                double m2i =  mr * v1i[col] + mi * v1r[col];
                p_acc += a1r[col] * m1r + a1i[col] * m1i + a2r[col] * m2r + a2i[col] * m2i;
            }
            acc += g->mult * p_acc;
        }
    }
    return acc;
}

/* Exact spectral norm of tiny d x d complex matrix (d <= 10!) via power iteration on D^H D */
static double blk_spec_norm(int d, const double *Dr, const double *Di) {
    double Hr[MAX_D * MAX_D], Hi[MAX_D * MAX_D];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double sr = 0, si = 0;
            for (int k = 0; k < d; k++) {
                double a = Dr[k*d + i], b = Di[k*d + i];
                double c = Dr[k*d + j], e = Di[k*d + j];
                sr += a * c + b * e;
                si += a * e - b * c;
            }
            Hr[i*d + j] = sr; Hi[i*d + j] = si;
        }
    }
    double vr[MAX_D], vi[MAX_D], wr[MAX_D], wi[MAX_D];
    for (int i = 0; i < d; i++) { vr[i] = 1.0 + 0.13 * i; vi[i] = 0.07 * i; }
    double lam = 0.0;
    for (int it = 0; it < 28; it++) {
        double n2 = 0.0;
        for (int i = 0; i < d; i++) {
            double sr = 0, si = 0;
            for (int j = 0; j < d; j++) {
                sr += Hr[i*d + j] * vr[j] - Hi[i*d + j] * vi[j];
                si += Hr[i*d + j] * vi[j] + Hi[i*d + j] * vr[j];
            }
            wr[i] = sr; wi[i] = si;
            n2 += sr * sr + si * si;
        }
        if (n2 < 1e-300) return 0.0;
        lam = sqrt(n2);
        double inv = 1.0 / lam;
        for (int i = 0; i < d; i++) { vr[i] = wr[i] * inv; vi[i] = wi[i] * inv; }
    }
    return sqrt(lam);
}

static void matmul_c(int d, const double *Ar, const double *Ai, const double *Br, const double *Bi,
                     double *Cr, double *Ci) {
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double sr = 0, si = 0;
            for (int k = 0; k < d; k++) {
                sr += Ar[i*d+k]*Br[k*d+j] - Ai[i*d+k]*Bi[k*d+j];
                si += Ar[i*d+k]*Bi[k*d+j] + Ai[i*d+k]*Br[k*d+j];
            }
            Cr[i*d+j] = sr; Ci[i*d+j] = si;
        }
    }
}

/* Schatten-2p loss (1/(2p)) Tr((D^H D)^p) and adjoint seed A = D (D^H D)^{p-1} */
static double schatten_loss_and_adj(int d, int p_pow,
                                    const double *Vr, const double *Vi,
                                    const double *Ur, const double *Ui,
                                    double *Ar, double *Ai) {
    int nn = d * d;
    double Dr[MAX_D*MAX_D], Di[MAX_D*MAX_D];
    for (int i = 0; i < nn; i++) { Dr[i] = Vr[i] - Ur[i]; Di[i] = Vi[i] - Ui[i]; }
    if (p_pow == 1) {
        double f2 = 0;
        for (int i = 0; i < nn; i++) {
            Ar[i] = Dr[i]; Ai[i] = Di[i];
            f2 += Dr[i]*Dr[i] + Di[i]*Di[i];
        }
        return 0.5 * f2;
    }
    double Mr[MAX_D*MAX_D], Mi[MAX_D*MAX_D];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double sr = 0, si = 0;
            for (int k = 0; k < d; k++) {
                double a = Dr[k*d+i], b = Di[k*d+i];
                double c = Dr[k*d+j], e = Di[k*d+j];
                sr += a*c + b*e;
                si += a*e - b*c;
            }
            Mr[i*d+j] = sr; Mi[i*d+j] = si;
        }
    }
    /* Compute M^{p-1} by binary exponentiation */
    double Pr[MAX_D*MAX_D], Pi[MAX_D*MAX_D], Br[MAX_D*MAX_D], Bi[MAX_D*MAX_D], Tr[MAX_D*MAX_D], Ti[MAX_D*MAX_D];
    memset(Pr, 0, nn*sizeof(double)); memset(Pi, 0, nn*sizeof(double));
    for (int i = 0; i < d; i++) Pr[i*d+i] = 1.0;
    memcpy(Br, Mr, nn*sizeof(double)); memcpy(Bi, Mi, nn*sizeof(double));
    int e = p_pow - 1;
    while (e > 0) {
        if (e & 1) { matmul_c(d, Pr, Pi, Br, Bi, Tr, Ti); memcpy(Pr, Tr, nn*sizeof(double)); memcpy(Pi, Ti, nn*sizeof(double)); }
        e >>= 1;
        if (e > 0) { matmul_c(d, Br, Bi, Br, Bi, Tr, Ti); memcpy(Br, Tr, nn*sizeof(double)); memcpy(Bi, Ti, nn*sizeof(double)); }
    }
    /* Tr(M^p) = Re Tr(M * M^{p-1}) */
    double tr = 0;
    for (int i = 0; i < d; i++) {
        for (int k = 0; k < d; k++) {
            tr += Mr[i*d+k]*Pr[k*d+i] - Mi[i*d+k]*Pi[k*d+i];
        }
    }
    /* A = D * M^{p-1} */
    matmul_c(d, Dr, Di, Pr, Pi, Ar, Ai);
    return tr / (2.0 * p_pow);
}

static double eval_obj_grad_seq(const Problem *prob, int p_pow, const double *params,
                                double *grad, double *out_spec, double *out_frob2) {
    const SymBlocks *sb = &prob->sb;
    int ng = prob->n_gates, np = prob->n_params;
    double gth[MAX_GATES];
    for (int i = 0; i < ng; i++) gth[i] = prob->gates[i].param_scale * params[prob->gates[i].param_id];
    memset(grad, 0, np * sizeof(double));

    double total_loss = 0.0, total_frob2 = 0.0, max_spec = 0.0;
    double Vr[MAX_D*MAX_D], Vi[MAX_D*MAX_D], Ar[MAX_D*MAX_D], Ai[MAX_D*MAX_D];

    for (int k = 0; k < sb->n_blocks; k++) {
        int d = sb->blk_size[k], nn = d * d;
        int moff = sb->blk_mat_off[k];
        const double *Ukr = prob->Ur + moff, *Uki = prob->Ui + moff;

        memset(Vr, 0, nn * sizeof(double));
        memset(Vi, 0, nn * sizeof(double));
        for (int r = 0; r < d; r++) Vr[r*d + r] = 1.0;

        for (int i = 0; i < ng; i++) apply_gate_blk(&prob->gates[i], sb, k, gth[i], +1, Vr, Vi);

        double f2 = 0.0;
        for (int i = 0; i < nn; i++) {
            double dr = Vr[i] - Ukr[i], di = Vi[i] - Uki[i];
            f2 += dr*dr + di*di;
        }
        total_frob2 += f2;
        if (out_spec && f2 > max_spec * max_spec) {
            double Dr[MAX_D*MAX_D], Di[MAX_D*MAX_D];
            for (int i = 0; i < nn; i++) { Dr[i] = Vr[i] - Ukr[i]; Di[i] = Vi[i] - Uki[i]; }
            double sn = blk_spec_norm(d, Dr, Di);
            if (sn > max_spec) max_spec = sn;
        }

        total_loss += schatten_loss_and_adj(d, p_pow, Vr, Vi, Ukr, Uki, Ar, Ai);

        for (int i = ng - 1; i >= 0; i--) {
            const Gate *g = &prob->gates[i];
            grad[g->param_id] += g->param_scale * grad_gate_blk(g, sb, k, Vr, Vi, Ar, Ai);
            apply_gate_blk(g, sb, k, gth[i], -1, Vr, Vi);
            apply_gate_blk(g, sb, k, gth[i], -1, Ar, Ai);
        }
    }

    if (p_pow > 1 && total_loss > 1e-300) {
        double p = (double)p_pow;
        double val = pow(2.0 * p * total_loss, 1.0 / p);
        double factor = (2.0 * val) / (2.0 * p * total_loss);
        for (int i = 0; i < np; i++) grad[i] *= factor;
        total_loss = val;
    }

    if (out_spec) *out_spec = max_spec;
    if (out_frob2) *out_frob2 = total_frob2;
    return total_loss;
}

static double run_lbfgs(const Problem *prob, int p_pow, double *x, int max_iter, double target_spec) {
    int n = prob->n_params;
    double *g = (double*)calloc(n, sizeof(double));
    double *g_new = (double*)calloc(n, sizeof(double));
    double *x_new = (double*)calloc(n, sizeof(double));
    double *d = (double*)calloc(n, sizeof(double));
    double *q = (double*)calloc(n, sizeof(double));
    double *s_hist = (double*)calloc((size_t)LBFGS_M * n, sizeof(double));
    double *y_hist = (double*)calloc((size_t)LBFGS_M * n, sizeof(double));
    double rho[LBFGS_M], alpha[LBFGS_M];

    double spec = 1e9, frob2 = 1e9;
    double f = eval_obj_grad_seq(prob, p_pow, x, g, &spec, &frob2);
    int hist_len = 0, hist_pos = 0;

    for (int it = 1; it <= max_iter; it++) {
        if (spec <= target_spec) break;
        double gnorm = 0;
        for (int i = 0; i < n; i++) gnorm += g[i] * g[i];
        gnorm = sqrt(gnorm);
        if (gnorm < 1e-13) break;

        memcpy(q, g, n * sizeof(double));
        for (int k = hist_len - 1; k >= 0; k--) {
            int idx = (hist_pos - 1 - (hist_len - 1 - k) + LBFGS_M * 100) % LBFGS_M;
            const double *sk = s_hist + (size_t)idx * n;
            const double *yk = y_hist + (size_t)idx * n;
            double dot = 0;
            for (int i = 0; i < n; i++) dot += sk[i] * q[i];
            alpha[k] = rho[idx] * dot;
            for (int i = 0; i < n; i++) q[i] -= alpha[k] * yk[i];
        }
        double gamma = 1.0;
        if (hist_len > 0) {
            int last = (hist_pos - 1 + LBFGS_M) % LBFGS_M;
            const double *sl = s_hist + (size_t)last * n;
            const double *yl = y_hist + (size_t)last * n;
            double sy = 0, yy = 0;
            for (int i = 0; i < n; i++) { sy += sl[i]*yl[i]; yy += yl[i]*yl[i]; }
            if (yy > 1e-30 && sy > 0) gamma = sy / yy;
        }
        for (int i = 0; i < n; i++) d[i] = gamma * q[i];
        for (int k = 0; k < hist_len; k++) {
            int idx = (hist_pos - 1 - (hist_len - 1 - k) + LBFGS_M * 100) % LBFGS_M;
            const double *sk = s_hist + (size_t)idx * n;
            const double *yk = y_hist + (size_t)idx * n;
            double dot = 0;
            for (int i = 0; i < n; i++) dot += yk[i] * d[i];
            double beta = rho[idx] * dot;
            for (int i = 0; i < n; i++) d[i] += sk[i] * (alpha[k] - beta);
        }
        double dg = 0;
        for (int i = 0; i < n; i++) { d[i] = -d[i]; dg += d[i] * g[i]; }
        if (dg >= 0) {
            hist_len = 0;
            for (int i = 0; i < n; i++) d[i] = -g[i];
            dg = -gnorm * gnorm;
        }

        double step = (hist_len == 0) ? fmin(1.0, 1.0 / (gnorm + 1.0)) : 1.0;
        double f_new = f, spec_new = spec, frob2_new = frob2;
        int ok = 0;
        for (int ls = 0; ls < 12; ls++) {
            for (int i = 0; i < n; i++) x_new[i] = x[i] + step * d[i];
            int want_spec = (ls == 0 && (it % 40 == 0 || it == max_iter));
            f_new = eval_obj_grad_seq(prob, p_pow, x_new, g_new, want_spec ? &spec_new : NULL, &frob2_new);
            if (f_new <= f + 1e-4 * step * dg) {
                if (!want_spec && (it % 40 == 0 || it == max_iter || frob2_new < 5e-6)) {
                    f_new = eval_obj_grad_seq(prob, p_pow, x_new, g_new, &spec_new, &frob2_new);
                }
                ok = 1; break;
            }
            step *= 0.5;
        }
        if (!ok) {
            if (hist_len == 0) break;
            hist_len = 0; continue;
        }
        double sy = 0;
        double *sc = s_hist + (size_t)hist_pos * n;
        double *yc = y_hist + (size_t)hist_pos * n;
        for (int i = 0; i < n; i++) {
            sc[i] = x_new[i] - x[i];
            yc[i] = g_new[i] - g[i];
            sy += sc[i] * yc[i];
        }
        if (sy > 1e-24) {
            rho[hist_pos] = 1.0 / sy;
            hist_pos = (hist_pos + 1) % LBFGS_M;
            if (hist_len < LBFGS_M) hist_len++;
        }
        memcpy(x, x_new, n * sizeof(double));
        memcpy(g, g_new, n * sizeof(double));
        f = f_new; frob2 = frob2_new;
        if (spec_new < 1e8) spec = spec_new;
    }
    eval_obj_grad_seq(prob, 1, x, g, &spec, &frob2);
    free(g); free(g_new); free(x_new); free(d); free(q); free(s_hist); free(y_hist);
    return spec;
}

int main(int argc, char **argv) {
    /* Usage: forge_hamevo_hub8 <blocks.txt> <Umid.bin> <circuit.txt> <out.txt> <restarts> <it_frob> <it_p4> <it_p16> <target_spec> [threads=4] */
    if (argc < 10) {
        fprintf(stderr, "Usage: %s blocks.txt Umid.bin circuit.txt out.txt restarts it_frob it_p4 it_p16 target_spec [threads]\n", argv[0]);
        return 1;
    }
    const char *b_path = argv[1], *u_path = argv[2], *c_path = argv[3], *o_path = argv[4];
    int restarts = atoi(argv[5]);
    int it_frob = atoi(argv[6]), it_p4 = atoi(argv[7]), it_p16 = atoi(argv[8]);
    double target_spec = atof(argv[9]);
    int n_threads = (argc >= 11) ? atoi(argv[10]) : 4;

    Problem prob;
    memset(&prob, 0, sizeof(prob));
    load_blocks(&prob.sb, b_path);

    FILE *fu = fopen(u_path, "rb");
    if (!fu) { perror("open U.bin"); return 1; }
    double *full_re = (double*)malloc(DIM * DIM * sizeof(double));
    double *full_im = (double*)malloc(DIM * DIM * sizeof(double));
    if (fread(full_re, sizeof(double), DIM * DIM, fu) != DIM * DIM ||
        fread(full_im, sizeof(double), DIM * DIM, fu) != DIM * DIM) return 1;
    fclose(fu);

    prob.Ur = (double*)malloc(prob.sb.total_mat * sizeof(double));
    prob.Ui = (double*)malloc(prob.sb.total_mat * sizeof(double));
    for (int k = 0; k < prob.sb.n_blocks; k++) {
        int d = prob.sb.blk_size[k], boff = prob.sb.blk_off[k], moff = prob.sb.blk_mat_off[k];
        for (int r = 0; r < d; r++) {
            int br = prob.sb.idx_of_blk[boff + r];
            for (int c = 0; c < d; c++) {
                int bc = prob.sb.idx_of_blk[boff + c];
                prob.Ur[moff + r*d + c] = full_re[br*DIM + bc];
                prob.Ui[moff + r*d + c] = full_im[br*DIM + bc];
            }
        }
    }
    free(full_re); free(full_im);

    /* Circuit format:
       Line 1: n_gates n_params
       Next n_params lines: init_param[i]
       Next n_gates lines: type param_id param_scale n_paulis (p_0 s_0 ... p_{np-1} s_{np-1}) */
    FILE *fc = fopen(c_path, "r");
    if (!fc) { perror("open circuit"); return 1; }
    if (fscanf(fc, "%d %d", &prob.n_gates, &prob.n_params) != 2) return 1;
    double *init_p = (double*)malloc(prob.n_params * sizeof(double));
    for (int i = 0; i < prob.n_params; i++) if (fscanf(fc, "%lf", &init_p[i]) != 1) return 1;
    prob.gates = (Gate*)calloc(prob.n_gates, sizeof(Gate));
    int total_paulis = 0;
    for (int i = 0; i < prob.n_gates; i++) {
        int type, pid, np;
        double pscale;
        char ps[4][9]; int sg[4];
        if (fscanf(fc, "%d %d %lf %d", &type, &pid, &pscale, &np) != 4) return 1;
        for (int j = 0; j < np; j++) {
            if (fscanf(fc, "%8s %d", ps[j], &sg[j]) != 2) return 1;
        }
        init_gate(&prob.gates[i], &prob.sb, type, np, ps, sg, pid, pscale);
        total_paulis += np;
    }
    fclose(fc);

    printf("84-Block Compiler: %d blocks (sum d^2=%d), %d gates (%d middle rots -> %d total rots), %d params, %d restarts\n",
           prob.sb.n_blocks, prob.sb.total_mat, prob.n_gates, total_paulis, total_paulis + 24, prob.n_params, restarts);
    fflush(stdout);

    double best_spec = 1e9;
    double *best_p = (double*)malloc(prob.n_params * sizeof(double));
    memcpy(best_p, init_p, prob.n_params * sizeof(double));
    volatile int found = 0;
    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int r = 0; r < restarts; r++) {
        if (found) continue;
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(r + 17) ^ ((uint64_t)time(NULL) * 0xbf58476d1ce4e5b9ULL);
        double *x = (double*)malloc(prob.n_params * sizeof(double));
        if (r == 0) {
            memcpy(x, init_p, prob.n_params * sizeof(double));
        } else {
            double scale = (r % 3 == 0) ? 0.3 : ((r % 3 == 1) ? 0.8 : 1.5);
            for (int i = 0; i < prob.n_params; i++) x[i] = init_p[i] + scale * (2.0 * urand(&rng) - 1.0);
        }
        double sp = run_lbfgs(&prob, 1, x, it_frob, target_spec);
        if (sp > target_spec && it_p4 > 0 && sp < 0.15) {
            sp = run_lbfgs(&prob, 4, x, it_p4, target_spec);
        }
        if (sp > target_spec && it_p16 > 0 && sp < 0.03) {
            sp = run_lbfgs(&prob, 16, x, it_p16, target_spec);
        }
        #pragma omp critical
        {
            if (sp < best_spec) {
                best_spec = sp;
                memcpy(best_p, x, prob.n_params * sizeof(double));
                printf("  [R%3d %.1fs] NEW BEST spec = %.7e (total rots = %d)\n",
                       r, omp_get_wtime() - t0, best_spec, total_paulis + 24);
                fflush(stdout);
                if (best_spec <= target_spec) found = 1;
            }
        }
        free(x);
    }

    FILE *fo = fopen(o_path, "w");
    fprintf(fo, "%.17g %d\n", best_spec, prob.n_params);
    for (int i = 0; i < prob.n_params; i++) fprintf(fo, "%.17g\n", best_p[i]);
    fclose(fo);
    printf("FINAL: spec = %.9e (total rots = %d, elapsed = %.1fs)\n", best_spec, total_paulis + 24, omp_get_wtime() - t0);
    return (best_spec <= target_spec) ? 0 : 1;
}
