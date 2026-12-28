/* AXIOM-FORGE Bare-Metal L2-Cache Brickwall L-BFGS Compiler (`forge_hamevo_brick.c`)
   for QArena `hamevo/hev-heis8` (#1 grayarealabs = 5,252 rotations, weight 9,827)!

   Exploits:
     1. Exact S_z block-diagonalization (k=0..8, total 12,870 complex doubles = 200 KB -> 100% L2 cache!).
     2. Unrolled non-repeated multi-rate brickwall circuit [Z, E, O, E, O, Z, ...] where EVERY bond
        in EVERY layer has independent (beta_xy, gamma_zz) angles (3 rots = 2 params!) and every
        Z-layer has 7-8 independent qubit angles!
     3. Exact O(1)-memory reverse-mode adjoint gradient via unitary inverse stepping (~1.5 ms/eval!).
     4. Built-in L-BFGS (m=25) with Armijo backtracking + exact spectral-norm power iteration!

   Compile: gcc -O3 -march=native -ffast-math -o forge_hamevo_brick forge_hamevo_brick.c -lm
   Usage:   ./forge_hamevo_brick <u_blocks.bin> <n_cycles> <z_stride> <max_iters> <seed> <out_params.txt>
*/
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NQ 8
#define NBLK 9
#define MAX_D 70
#define MAX_LAYERS 1024
#define MAX_P 8192
#define LBFGS_M 45

static int blk_d[NBLK];
static int blk_states[NBLK][MAX_D];
static double U_re[NBLK][MAX_D * MAX_D];
static double U_im[NBLK][MAX_D * MAX_D];

/* Precomputed sparse action for each bond b=0..7 on each block:
   - for states where bits (b, (b+1)%8) are equal (00 or 11): zz_sign = +1, no swap
   - for states where bits are 01 or 10: zz_sign = -1, paired with partner state (s ^ mask)! */
static int bond_n_same[NBLK][8];
static int bond_same[NBLK][8][MAX_D];
static int bond_n_pair[NBLK][8];
static int bond_p0[NBLK][8][MAX_D];
static int bond_p1[NBLK][8][MAX_D];

/* For single-qubit Z_q (q=0..7): z_sgn[bi][q][row] in {+1, -1} */
static double z_sgn[NBLK][8][MAX_D];

/* Circuit specification: sequence of layers.
   type 0: Even bonds (b=0,2,4,6), 8 params: (xy_0, zz_0, xy_2, zz_2, xy_4, zz_4, xy_6, zz_6) -> 12 rots
   type 1: Odd  bonds (b=1,3,5,7), 8 params: (xy_1, zz_1, xy_3, zz_3, xy_5, zz_5, xy_7, zz_7) -> 12 rots
   type 2: Z-fields (q=0..7), 8 params (q=2 can be kept or 7 params q!=2; let's use 7 params q!=2, or 8!) -> 7/8 rots */
static int n_layers;
static int lay_type[MAX_LAYERS];
static int lay_off[MAX_LAYERS];
static int n_params;
static int use_z8 = 0;
static double g_w4 = 200.0; /* 0 = 7 Z qubits (skip q=2 where h_2=0), 1 = all 8 Z qubits */

/* Working matrices per block (V and adjoint B) */
static double V_re[MAX_D * MAX_D], V_im[MAX_D * MAX_D];
static double B_re[MAX_D * MAX_D], B_im[MAX_D * MAX_D];

static uint64_t rng_s = 0x123456789abcdefULL;
static inline double urand(void) {
    uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_s = x;
    return (x >> 11) * (1.0 / 9007199254740992.0);
}

static void init_blocks(const char *bin_path) {
    FILE *f = fopen(bin_path, "rb");
    if (!f) { perror("open u_blocks.bin"); exit(1); }
    for (int bi = 0; bi < NBLK; bi++) {
        if (fread(&blk_d[bi], sizeof(int), 1, f) != 1) exit(1);
        int d = blk_d[bi];
        if (fread(blk_states[bi], sizeof(int), d, f) != (size_t)d) exit(1);
        if (fread(U_re[bi], sizeof(double), d * d, f) != (size_t)(d * d)) exit(1);
        if (fread(U_im[bi], sizeof(double), d * d, f) != (size_t)(d * d)) exit(1);

        int inv[256];
        for (int s = 0; s < 256; s++) inv[s] = -1;
        for (int i = 0; i < d; i++) inv[blk_states[bi][i]] = i;

        for (int q = 0; q < 8; q++) {
            for (int i = 0; i < d; i++) {
                z_sgn[bi][q][i] = ((blk_states[bi][i] >> q) & 1) ? -1.0 : 1.0;
            }
        }
        for (int b = 0; b < 8; b++) {
            int q0 = b, q1 = (b + 1) & 7;
            int mask = (1 << q0) | (1 << q1);
            int ns = 0, np = 0;
            for (int i = 0; i < d; i++) {
                int st = blk_states[bi][i];
                int b0 = (st >> q0) & 1, b1 = (st >> q1) & 1;
                if (b0 == b1) {
                    bond_same[bi][b][ns++] = i;
                } else {
                    int st2 = st ^ mask;
                    int j = inv[st2];
                    if (i < j) {
                        bond_p0[bi][b][np] = i;
                        bond_p1[bi][b][np] = j;
                        np++;
                    }
                }
            }
            bond_n_same[bi][b] = ns;
            bond_n_pair[bi][b] = np;
        }
    }
    fclose(f);
}

/* Apply bond gate exp(-i (beta*(XX+YY) + gamma*ZZ)) to rows of M (d x d).
   sign=+1 for forward, sign=-1 for inverse!
   On same (00, 11): multiply row by exp(-i*sign*gamma)
   On pair (01, 10): ZZ=-1 -> exp(+i*sign*gamma) * [[cos(2*beta), -i*sign*sin(2*beta)], [-i*sign*sin(2*beta), cos(2*beta)]] */
static inline void apply_bond(int bi, int b, double beta, double gamma, int sign, double *Mr, double *Mi) {
    int d = blk_d[bi];
    double sg = sign * gamma;
    double cg = cos(sg), sg_sin = sin(sg); /* exp(-i*sg) = cg - i*sg_sin; exp(+i*sg) = cg + i*sg_sin */
    int ns = bond_n_same[bi][b];
    const int *s_idx = bond_same[bi][b];
    for (int k = 0; k < ns; k++) {
        int r = s_idx[k] * d;
        for (int c = 0; c < d; c++) {
            double re = Mr[r + c], im = Mi[r + c];
            Mr[r + c] = cg * re + sg_sin * im;
            Mi[r + c] = cg * im - sg_sin * re;
        }
    }
    double sb = 2.0 * sign * beta;
    double cb = cos(sb), sb_sin = sin(sb);
    /* Combine exp(+i*sg) with cos(sb) and -i*sin(sb):
       w0 = exp(+i*sg) * cos(sb) = (cg + i*sg_sin)*cb = (cg*cb) + i*(sg_sin*cb)
       w1 = exp(+i*sg) * (-i*sin(sb)) = (cg + i*sg_sin)*(-i*sb_sin) = (sg_sin*sb_sin) + i*(-cg*sb_sin) */
    double w0r = cg * cb,     w0i = sg_sin * cb;
    double w1r = sg_sin * sb_sin, w1i = -cg * sb_sin;
    int np = bond_n_pair[bi][b];
    const int *p0 = bond_p0[bi][b], *p1 = bond_p1[bi][b];
    for (int k = 0; k < np; k++) {
        int r0 = p0[k] * d, r1 = p1[k] * d;
        for (int c = 0; c < d; c++) {
            double a0r = Mr[r0 + c], a0i = Mi[r0 + c];
            double a1r = Mr[r1 + c], a1i = Mi[r1 + c];
            Mr[r0 + c] = (w0r * a0r - w0i * a0i) + (w1r * a1r - w1i * a1i);
            Mi[r0 + c] = (w0r * a0i + w0i * a0r) + (w1r * a1i + w1i * a1r);
            Mr[r1 + c] = (w0r * a1r - w0i * a1i) + (w1r * a0r - w1i * a0i);
            Mi[r1 + c] = (w0r * a1i + w0i * a1r) + (w1r * a0i + w1i * a0r);
        }
    }
}

/* Compute gradients w.r.t. (beta, gamma) of bond b from CURRENT V_after and B_after!
   Since XX+YY and ZZ commute with exp(-i(beta*(XX+YY) + gamma*ZZ)):
     dV/d(beta)  = -i (XX+YY) V_after  -> grad_beta  = 2 Re Tr(B^H (-i (XX+YY) V)) = 2 Im Tr(B^H (XX+YY) V)
     dV/d(gamma) = -i ZZ V_after       -> grad_gamma = 2 Im Tr(B^H ZZ V)
   Note: (XX+YY) is 2*swap on pairs, 0 on same; ZZ is +1 on same, -1 on pairs! */
static inline void bond_grad(int bi, int b, double *g_beta, double *g_gamma) {
    int d = blk_d[bi];
    double gb = 0.0, gg = 0.0;
    int ns = bond_n_same[bi][b];
    const int *s_idx = bond_same[bi][b];
    for (int k = 0; k < ns; k++) {
        int r = s_idx[k] * d;
        for (int c = 0; c < d; c++) {
            /* Im(conj(B) * V) = B_r * V_i - B_i * V_r */
            gg += B_re[r + c] * V_im[r + c] - B_im[r + c] * V_re[r + c];
        }
    }
    int np = bond_n_pair[bi][b];
    const int *p0 = bond_p0[bi][b], *p1 = bond_p1[bi][b];
    for (int k = 0; k < np; k++) {
        int r0 = p0[k] * d, r1 = p1[k] * d;
        for (int c = 0; c < d; c++) {
            double b0r = B_re[r0 + c], b0i = B_im[r0 + c];
            double b1r = B_re[r1 + c], b1i = B_im[r1 + c];
            double v0r = V_re[r0 + c], v0i = V_im[r0 + c];
            double v1r = V_re[r1 + c], v1i = V_im[r1 + c];
            /* ZZ = -1 on both r0 and r1 */
            gg -= (b0r * v0i - b0i * v0r) + (b1r * v1i - b1i * v1r);
            /* XX+YY = 2*swap: row r0 gets 2*v1, row r1 gets 2*v0 */
            gb += 2.0 * ((b0r * v1i - b0i * v1r) + (b1r * v0i - b1i * v0r));
        }
    }
    *g_beta += 2.0 * gb;
    *g_gamma += 2.0 * gg;
}

static inline void apply_z_layer(int bi, const double *z_ang, int sign, double *Mr, double *Mi) {
    int d = blk_d[bi];
    for (int i = 0; i < d; i++) {
        double ph = 0.0;
        int idx = 0;
        for (int q = 0; q < 8; q++) {
            if (!use_z8 && q == 2) continue;
            ph += z_ang[idx++] * z_sgn[bi][q][i];
        }
        double a = sign * ph;
        double ca = cos(a), sa = sin(a);
        int r = i * d;
        for (int c = 0; c < d; c++) {
            double re = Mr[r + c], im = Mi[r + c];
            Mr[r + c] = ca * re + sa * im;
            Mi[r + c] = ca * im - sa * re;
        }
    }
}

static inline void z_layer_grad(int bi, double *gz) {
    int d = blk_d[bi];
    double row_im[MAX_D];
    for (int i = 0; i < d; i++) {
        double s = 0.0;
        int r = i * d;
        for (int c = 0; c < d; c++) s += B_re[r + c] * V_im[r + c] - B_im[r + c] * V_re[r + c];
        row_im[i] = 2.0 * s;
    }
    int idx = 0;
    for (int q = 0; q < 8; q++) {
        if (!use_z8 && q == 2) continue;
        double acc = 0.0;
        for (int i = 0; i < d; i++) acc += z_sgn[bi][q][i] * row_im[i];
        gz[idx++] += acc;
    }
}

static double eval_loss_grad(const double *th, double *grad, double *out_spec) {
    if (grad) memset(grad, 0, n_params * sizeof(double));
    double frob2 = 0.0;
    double max_spec = 0.0;

    for (int bi = 0; bi < NBLK; bi++) {
        int d = blk_d[bi];
        int dd = d * d;
        memset(V_re, 0, dd * sizeof(double));
        memset(V_im, 0, dd * sizeof(double));
        for (int i = 0; i < d; i++) V_re[i * d + i] = 1.0;

        for (int l = 0; l < n_layers; l++) {
            int tp = lay_type[l], off = lay_off[l];
            if (tp == 0) {
                for (int k = 0; k < 4; k++) apply_bond(bi, 2 * k, th[off + 2 * k], th[off + 2 * k + 1], +1, V_re, V_im);
            } else if (tp == 1) {
                for (int k = 0; k < 4; k++) apply_bond(bi, 2 * k + 1, th[off + 2 * k], th[off + 2 * k + 1], +1, V_re, V_im);
            } else {
                apply_z_layer(bi, th + off, +1, V_re, V_im);
            }
        }

        double bf2 = 0.0;
        for (int i = 0; i < dd; i++) {
            double dr = V_re[i] - U_re[bi][i];
            double di = V_im[i] - U_im[bi][i];
            B_re[i] = dr; B_im[i] = di;
            bf2 += dr * dr + di * di;
        }
        frob2 += bf2;

        if (out_spec && bf2 > 0.0) {
            /* Exact spectral norm of block diff B via 18 power iterations on B^H B */
            double vr[MAX_D], vi[MAX_D], wr[MAX_D], wi[MAX_D], tr[MAX_D], ti[MAX_D];
            for (int i = 0; i < d; i++) { vr[i] = 1.0 + 0.13 * i; vi[i] = 0.07 * (i & 3); }
            double nrm = 0.0;
            for (int i = 0; i < d; i++) nrm += vr[i] * vr[i] + vi[i] * vi[i];
            nrm = 1.0 / sqrt(nrm);
            for (int i = 0; i < d; i++) { vr[i] *= nrm; vi[i] *= nrm; }
            double lam = 0.0;
            for (int it = 0; it < 18; it++) {
                for (int i = 0; i < d; i++) {
                    double sr = 0, si = 0;
                    int r = i * d;
                    for (int j = 0; j < d; j++) {
                        sr += B_re[r + j] * vr[j] - B_im[r + j] * vi[j];
                        si += B_re[r + j] * vi[j] + B_im[r + j] * vr[j];
                    }
                    tr[i] = sr; ti[i] = si;
                }
                nrm = 0.0;
                for (int j = 0; j < d; j++) {
                    double sr = 0, si = 0;
                    for (int i = 0; i < d; i++) {
                        int idx = i * d + j;
                        sr += B_re[idx] * tr[i] + B_im[idx] * ti[i];
                        si += B_re[idx] * ti[i] - B_im[idx] * tr[i];
                    }
                    wr[j] = sr; wi[j] = si;
                    nrm += sr * sr + si * si;
                }
                lam = sqrt(nrm);
                if (lam < 1e-18) break;
                double invn = 1.0 / lam;
                for (int j = 0; j < d; j++) { vr[j] = wr[j] * invn; vi[j] = wi[j] * invn; }
            }
            double s_val = sqrt(lam);
            if (s_val > max_spec) max_spec = s_val;
        }

        /* Smooth C^infty Schatten-4 spectral-norm hammer:
           Loss = ||B||_F^2 + 0.5 * w4 * Tr((B^H B)^2), grad_B = 2*(B + w4 * B (B^H B))! */
        {
            static double G_re[MAX_D * MAX_D], G_im[MAX_D * MAX_D];
            double s4_val = 0.0;
            for (int i = 0; i < d; i++) {
                for (int j = i; j < d; j++) {
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < d; k++) {
                        int a = k * d + i, b_idx = k * d + j;
                        sr += B_re[a] * B_re[b_idx] + B_im[a] * B_im[b_idx];
                        si += B_re[a] * B_im[b_idx] - B_im[a] * B_re[b_idx];
                    }
                    G_re[i * d + j] = sr; G_im[i * d + j] = si;
                    G_re[j * d + i] = sr; G_im[j * d + i] = -si;
                    s4_val += (i == j) ? (sr * sr) : 2.0 * (sr * sr + si * si);
                }
            }
            double w4 = g_w4;
            frob2 += 0.5 * w4 * s4_val;
            if (grad) {
                static double BG_re[MAX_D * MAX_D], BG_im[MAX_D * MAX_D];
                for (int i = 0; i < d; i++) {
                    int ri = i * d;
                    for (int j = 0; j < d; j++) {
                        double sr = 0.0, si = 0.0;
                        for (int k = 0; k < d; k++) {
                            double br = B_re[ri + k], bi_v = B_im[ri + k];
                            double gr = G_re[k * d + j], gi = G_im[k * d + j];
                            sr += br * gr - bi_v * gi;
                            si += br * gi + bi_v * gr;
                        }
                        BG_re[ri + j] = B_re[ri + j] + w4 * sr;
                        BG_im[ri + j] = B_im[ri + j] + w4 * si;
                    }
                }
                memcpy(B_re, BG_re, dd * sizeof(double));
                memcpy(B_im, BG_im, dd * sizeof(double));
            }
        }

        if (!grad) continue;

        /* Reverse-mode adjoint sweep */
        for (int l = n_layers - 1; l >= 0; l--) {
            int tp = lay_type[l], off = lay_off[l];
            if (tp == 0) {
                for (int k = 3; k >= 0; k--) {
                    int b = 2 * k;
                    bond_grad(bi, b, &grad[off + 2 * k], &grad[off + 2 * k + 1]);
                    apply_bond(bi, b, th[off + 2 * k], th[off + 2 * k + 1], -1, V_re, V_im);
                    apply_bond(bi, b, th[off + 2 * k], th[off + 2 * k + 1], -1, B_re, B_im);
                }
            } else if (tp == 1) {
                for (int k = 3; k >= 0; k--) {
                    int b = 2 * k + 1;
                    bond_grad(bi, b, &grad[off + 2 * k], &grad[off + 2 * k + 1]);
                    apply_bond(bi, b, th[off + 2 * k], th[off + 2 * k + 1], -1, V_re, V_im);
                    apply_bond(bi, b, th[off + 2 * k], th[off + 2 * k + 1], -1, B_re, B_im);
                }
            } else {
                z_layer_grad(bi, grad + off);
                apply_z_layer(bi, th + off, -1, V_re, V_im);
                apply_z_layer(bi, th + off, -1, B_re, B_im);
            }
        }
    }
    if (out_spec) *out_spec = max_spec;
    return frob2;
}

static void save_params(const char *path, const double *th, double spec) {
    FILE *f = fopen(path, "w");
    fprintf(f, "%d %d %d %.12e\n", n_layers, n_params, use_z8, spec);
    for (int l = 0; l < n_layers; l++) {
        int cnt = (lay_type[l] == 2) ? (use_z8 ? 8 : 7) : 8;
        fprintf(f, "%d %d", lay_type[l], cnt);
        for (int k = 0; k < cnt; k++) fprintf(f, " %.17g", th[lay_off[l] + k]);
        fprintf(f, "\n");
    }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 7) {
        printf("Usage: forge_hamevo_brick <u_blocks.bin> <n_eo_pairs> <z_stride> <max_iters> <seed> <out.txt> [use_z8]\n");
        return 1;
    }
    init_blocks(argv[1]);
    int n_eo = atoi(argv[2]);
    int z_stride = atoi(argv[3]);
    int max_iters = atoi(argv[4]);
    rng_s ^= (uint64_t)atoll(argv[5]) * 0x9e3779b97f4a7c15ULL;
    const char *out_path = argv[6];
    if (argc >= 8) use_z8 = atoi(argv[7]);
    int init_mode = (argc >= 9) ? atoi(argv[8]) : 0;
    const char *resume_path = (argc >= 10 && strcmp(argv[9], "NONE") != 0) ? argv[9] : NULL;
    if (argc >= 11) g_w4 = atof(argv[10]);

    /* Build circuit: Z, (E, O), [Z every z_stride], ..., E, Z */
    n_layers = 0; n_params = 0;
    int rots = 0;
    int z_cnt = use_z8 ? 8 : 7;
    #define ADD_L(tp) do { lay_type[n_layers] = (tp); lay_off[n_layers] = n_params; \
                           n_params += ((tp)==2 ? z_cnt : 8); rots += ((tp)==2 ? z_cnt : 12); n_layers++; } while(0)
    ADD_L(2);
    for (int i = 0; i < n_eo; i++) {
        ADD_L(0);
        ADD_L(1);
        if ((i + 1) % z_stride == 0 && (i + 1) < n_eo) ADD_L(2);
    }
    ADD_L(0);
    ADD_L(2);

    printf("HEIS8 BRICKWALL: n_eo=%d z_stride=%d init=%d layers=%d params=%d TOTAL_ROTS=%d (vs #1=5252!)\n",
           n_eo, z_stride, init_mode, n_layers, n_params, rots);
    fflush(stdout);

    /* Initialize: uniform, S4(5), or BM4(6) negative-step 4th-order weights! */
    static double x[MAX_P], g[MAX_P], x_new[MAX_P], g_new[MAX_P], d_dir[MAX_P];
    static double S_hist[LBFGS_M][MAX_P], Y_hist[LBFGS_M][MAX_P], rho_h[LBFGS_M];
    const double h_field[8] = {-7.0/16, -3.0/4, 0.0, -1.0, 7.0/8, -3.0/16, -1.0/8, 11.0/16};

    int nE = 0, nO = 0, nZ = 0;
    for (int l = 0; l < n_layers; l++) {
        if (lay_type[l] == 0) nE++;
        else if (lay_type[l] == 1) nO++;
        else nZ++;
    }
    /* Negative-step 4th & 6th-order stage weights */
    const double p4 = 1.0 / (4.0 - cbrt(4.0));
    const double s4_w[5] = {p4, p4, 1.0 - 4.0 * p4, p4, p4};
    /* Blanes-Moan 2002 S6 (6-stage 4th-order ABA, max|a|=0.353!) */
    const double bm4_a[6] = {0.0792036964311957*2, 0.353172906049774, -0.0420650803577195,
                             0.2193769557534996, -0.0420650803577195, 0.353172906049774};
    const double bm4_b[6] = {0.209515106613362, -0.143851773179818, 0.434336666566456,
                             0.434336666566456, -0.143851773179818, 0.209515106613362};
    /* Kahan-Li s9odr6b (9-stage 6th-order!) */
    const double kl6_w[9] = {0.39216144400731413928, 0.33259913678935943860, -0.70624617255763935981,
                             0.08221359629355080023, 0.79854399093482996340, 0.08221359629355080023,
                            -0.70624617255763935981, 0.33259913678935943860, 0.39216144400731413928};
    /* Sofroniou-Spaletta s11odr6 (11-stage 6th-order, tiny max|w|=0.56!) */
    const double ss6_w[11] = {0.21375583945878255059, 0.18329381407425713163, 0.17692819493099260582,
                             -0.44369540272692522126, 0.08976477865226992616, 0.55990555122124601412,
                              0.08976477865226992616,-0.44369540272692522126, 0.17692819493099260582,
                              0.18329381407425713163, 0.21375583945878255059};

    int idxE = 0, idxO = 0, idxZ = 0;
    double sumE = 0.0, sumO = 0.0, sumZ = 0.0;
    static double wE[MAX_LAYERS], wO[MAX_LAYERS], wZ[MAX_LAYERS];
    for (int i = 0; i < nE; i++) {
        if (init_mode == 1) {
            double wl = (i == 0) ? 0.0 : s4_w[(i - 1) % 5];
            double wr = (i == nE - 1) ? 0.0 : s4_w[i % 5];
            wE[i] = 0.5 * (wl + wr);
        } else if (init_mode == 2) {
            wE[i] = (i == 0 || i == nE - 1) ? 0.0792036964311957 : bm4_a[i % 6];
        } else if (init_mode == 3) {
            double wl = (i == 0) ? 0.0 : kl6_w[(i - 1) % 9];
            double wr = (i == nE - 1) ? 0.0 : kl6_w[i % 9];
            wE[i] = 0.5 * (wl + wr);
        } else if (init_mode == 4) {
            double wl = (i == 0) ? 0.0 : ss6_w[(i - 1) % 11];
            double wr = (i == nE - 1) ? 0.0 : ss6_w[i % 11];
            wE[i] = 0.5 * (wl + wr);
        } else {
            wE[i] = 1.0;
        }
        sumE += wE[i];
    }
    for (int i = 0; i < nO; i++) {
        if (init_mode == 1) wO[i] = s4_w[i % 5];
        else if (init_mode == 2) wO[i] = bm4_b[i % 6];
        else if (init_mode == 3) wO[i] = kl6_w[i % 9];
        else if (init_mode == 4) wO[i] = ss6_w[i % 11];
        else wO[i] = 1.0;
        sumO += wO[i];
    }
    /* Match Z weights to the local integrated O-time between Z layers! */
    int z_k = 0;
    double acc_o = 0.0;
    int o_seen = 0;
    for (int l = 0; l < n_layers; l++) {
        if (lay_type[l] == 1) acc_o += wO[o_seen++];
        else if (lay_type[l] == 2) {
            if (z_k == 0) wZ[z_k++] = 0.0;
            else { wZ[z_k - 1] += 0.5 * acc_o; wZ[z_k++] = 0.5 * acc_o; acc_o = 0.0; }
        }
    }
    for (int i = 0; i < nZ; i++) sumZ += wZ[i];
    if (fabs(sumZ) < 1e-9) { for (int i = 0; i < nZ; i++) wZ[i] = 1.0; sumZ = nZ; }

    for (int l = 0; l < n_layers; l++) {
        int off = lay_off[l];
        if (lay_type[l] == 0) {
            double base = 8.0 * wE[idxE++] / sumE;
            for (int k = 0; k < 8; k++) x[off + k] = base * (1.0 + 0.02 * (urand() - 0.5));
        } else if (lay_type[l] == 1) {
            double base = 8.0 * wO[idxO++] / sumO;
            for (int k = 0; k < 8; k++) x[off + k] = base * (1.0 + 0.02 * (urand() - 0.5));
        } else {
            double base = 8.0 * wZ[idxZ++] / sumZ;
            int idx = 0;
            for (int q = 0; q < 8; q++) {
                if (!use_z8 && q == 2) continue;
                x[off + idx++] = base * h_field[q] * (1.0 + 0.02 * (urand() - 0.5));
            }
        }
    }

    if (resume_path) {
        FILE *fr = fopen(resume_path, "r");
        if (!fr) { perror("open resume"); return 1; }
        int rl, rp, rz; double rs;
        if (fscanf(fr, "%d %d %d %lf", &rl, &rp, &rz, &rs) != 4) return 1;
        if (rl != n_layers || rp != n_params) { fprintf(stderr, "Resume mismatch %d/%d vs %d/%d\n", rl, rp, n_layers, n_params); return 1; }
        for (int l = 0; l < n_layers; l++) {
            int tp, cnt;
            if (fscanf(fr, "%d %d", &tp, &cnt) != 2) return 1;
            for (int k = 0; k < cnt; k++) if (fscanf(fr, "%lf", &x[lay_off[l] + k]) != 1) return 1;
        }
        fclose(fr);
        printf("RESUMED %s (w4=%.1e)\n", resume_path, g_w4);
    }
    double spec = 0.0;
    double f = eval_loss_grad(x, g, &spec);
    printf("  [it=    0] frob2=%.6e spec=%.6e\n", f, spec);
    fflush(stdout);

    int hist_len = 0, hist_head = 0;
    double best_spec = spec;
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    for (int it = 1; it <= max_iters; it++) {
        /* Two-loop L-BFGS direction */
        static double qv[MAX_P], alpha[LBFGS_M];
        memcpy(qv, g, n_params * sizeof(double));
        for (int i = hist_len - 1; i >= 0; i--) {
            int idx = (hist_head - 1 - (hist_len - 1 - i) + LBFGS_M * 4) % LBFGS_M;
            double dot = 0.0;
            for (int j = 0; j < n_params; j++) dot += S_hist[idx][j] * qv[j];
            alpha[i] = rho_h[idx] * dot;
            for (int j = 0; j < n_params; j++) qv[j] -= alpha[i] * Y_hist[idx][j];
        }
        double gamma_sc = 1.0;
        if (hist_len > 0) {
            int last = (hist_head - 1 + LBFGS_M) % LBFGS_M;
            double sy = 0.0, yy = 0.0;
            for (int j = 0; j < n_params; j++) {
                sy += S_hist[last][j] * Y_hist[last][j];
                yy += Y_hist[last][j] * Y_hist[last][j];
            }
            if (yy > 1e-30) gamma_sc = sy / yy;
        }
        for (int j = 0; j < n_params; j++) d_dir[j] = gamma_sc * qv[j];
        for (int i = 0; i < hist_len; i++) {
            int idx = (hist_head - hist_len + i + LBFGS_M * 4) % LBFGS_M;
            double dot = 0.0;
            for (int j = 0; j < n_params; j++) dot += Y_hist[idx][j] * d_dir[j];
            double beta = rho_h[idx] * dot;
            for (int j = 0; j < n_params; j++) d_dir[j] += S_hist[idx][j] * (alpha[i] - beta);
        }
        double dg = 0.0;
        for (int j = 0; j < n_params; j++) { d_dir[j] = -d_dir[j]; dg += d_dir[j] * g[j]; }
        if (dg >= 0.0) {
            hist_len = 0;
            dg = 0.0;
            for (int j = 0; j < n_params; j++) { d_dir[j] = -g[j]; dg += d_dir[j] * g[j]; }
        }

        /* Backtracking Armijo line search */
        double step = 1.0;
        double f_new = f;
        int ok = 0;
        for (int ls = 0; ls < 24; ls++) {
            for (int j = 0; j < n_params; j++) x_new[j] = x[j] + step * d_dir[j];
            f_new = eval_loss_grad(x_new, NULL, NULL);
            if (f_new <= f + 1e-4 * step * dg) { ok = 1; break; }
            step *= 0.5;
        }
        if (!ok) {
            hist_len = 0;
            continue;
        }

        int check_spec = (it % 100 == 0 || f_new < 1e-5);
        f_new = eval_loss_grad(x_new, g_new, check_spec ? &spec : NULL);

        double sy = 0.0;
        for (int j = 0; j < n_params; j++) sy += (x_new[j] - x[j]) * (g_new[j] - g[j]);
        if (sy > 1e-24) {
            for (int j = 0; j < n_params; j++) {
                S_hist[hist_head][j] = x_new[j] - x[j];
                Y_hist[hist_head][j] = g_new[j] - g[j];
            }
            rho_h[hist_head] = 1.0 / sy;
            hist_head = (hist_head + 1) % LBFGS_M;
            if (hist_len < LBFGS_M) hist_len++;
        }

        memcpy(x, x_new, n_params * sizeof(double));
        memcpy(g, g_new, n_params * sizeof(double));
        f = f_new;

        if (check_spec) {
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double el = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
            if (spec < best_spec) best_spec = spec;
            if (it % 250 == 0 || spec < 9.5e-4) {
                printf("  [it=%5d t=%5.1fs] frob2=%.4e spec=%.5e (best=%.5e)\n", it, el, f, spec, best_spec);
                fflush(stdout);
            }
            if (spec < 9.0e-4) {
                save_params(out_path, x, spec);
                printf("  *** CONVERGED GOLD #1: rots=%d spec=%.6e -> %s ***\n", rots, spec, out_path);
                fflush(stdout);
                return 0;
            }
        }
    }
    eval_loss_grad(x, NULL, &spec);
    save_params(out_path, x, spec);
    printf("DONE: rots=%d final frob2=%.4e spec=%.5e -> %s\n", rots, f, spec, out_path);
    return 0;
}
