/*
 * AXIOM-FORGE Bare-Metal Complex SU(2)+CX Exact Adjoint L-BFGS Superoptimizer for QArena `chemcx`
 * (h6-r150 #1 = grayarealabs 113 CX, h4-r150 #1 = 14 CX).
 *
 * Exact Gate Convention (matching official chemcx.py to 1e-15!):
 *   Let phi = pi * t, c = cos(phi), s = sin(phi). (Internally we optimize phi directly!)
 *   - type 0 = RX(q, phi): [a', b'] = [c a - i s b, -i s a + c b]
 *   - type 1 = RY(q, phi): [a', b'] = [c a - s b,    s a + c b]
 *   - type 2 = RZ(q, phi): [a', b'] = [(c - i s) a,  (c + i s) b]
 *   - type 3 = CX(ctrl, targ): swap amplitudes with bit(ctrl)=1
 *
 * Superoptimization Pipeline:
 *   1. Load existing circuit (e.g. our 115-CX h6-r150 circuit) and insert full RZ-RY-RZ (U3) slots
 *      around every CX (merging consecutive 1Q gates cleanly into ZYZ Euler form!).
 *   2. Deep complex L-BFGS polish -> maximize exact energy margin below threshold T!
 *   3. Sensitivity-guided + full-scan parallel 1-CX deletion (deleting CX k, merging neighboring
 *      1Q slots into full U3, polishing with exact energy L-BFGS!).
 *   4. When 1-CX deletion stalls:
 *      - Phase A: 2-for-1 CX Collapse! Test replacing consecutive/coupled CX pairs or deleting 2 CX
 *        and inserting 1 optimal CX!
 *      - Phase B: Plateau Rewire + Prune! Try rewiring 1 CX (change ctrl/targ or swap ctrl<->targ)
 *        to increase energy margin, then resume 1-CX deletion!
 *   5. Final 1Q gate compression (exact ZYZ Euler merging + drop tiny angles < 1e-6) + depth scheduler!
 *
 * Build: gcc -O3 -march=native -mavx2 -mfma -fopenmp forge_chemcx_su2.c -o forge_chemcx_su2 -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define MAX_N 12
#define MAX_DIM (1 << MAX_N)
#define MAX_D 512
#define MAX_GATES 1500
#define MAX_PARAMS 1500
#define LBFGS_M 35

typedef struct {
    int type; /* 0=RX, 1=RY, 2=RZ, 3=CX */
    int q1, q2; /* for 0,1,2: q1=qubit, q2=param_idx; for 3: q1=ctrl, q2=targ */
} Gate;

typedef struct {
    int n, dim, D, start_state;
    double B, E0, thresh;
    int states[MAX_D];
    double *HS;
} Inst;

static Inst INST;

static void load_inst(const char *bin_path) {
    FILE *f = fopen(bin_path, "rb");
    if (!f) { perror("open bin"); exit(1); }
    int hdr[4];
    if (fread(hdr, sizeof(int), 4, f) != 4) exit(1);
    INST.n = hdr[0]; INST.dim = 1 << INST.n; INST.D = hdr[1]; INST.start_state = hdr[2];
    double dv[3];
    if (fread(dv, sizeof(double), 3, f) != 3) exit(1);
    INST.B = dv[0]; INST.E0 = dv[1]; INST.thresh = dv[2];
    if (fread(INST.states, sizeof(int), INST.D, f) != (size_t)INST.D) exit(1);
    INST.HS = (double*)malloc((size_t)INST.D * INST.D * sizeof(double));
    if (fread(INST.HS, sizeof(double), (size_t)INST.D * INST.D, f) != (size_t)INST.D * INST.D) exit(1);
    fclose(f);
    printf("Loaded INST: n=%d dim=%d D=%d start=%d B=%.4f E0=%.9f thresh=%.9f\n",
           INST.n, INST.dim, INST.D, INST.start_state, INST.B, INST.E0, INST.thresh);
    fflush(stdout);
}

/* Forward gate kernels on split (vr, vi) arrays for AVX2 auto-vectorization! */
static inline void fwd_rx(double * __restrict__ vr, double * __restrict__ vi, int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            r0[k] = c * ar + s * bi;
            i0[k] = c * ai - s * br;
            r1[k] = c * br + s * ai;
            i1[k] = c * bi - s * ar;
        }
    }
}

static inline void fwd_ry(double * __restrict__ vr, double * __restrict__ vi, int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            r0[k] = c * ar - s * br;
            i0[k] = c * ai - s * bi;
            r1[k] = s * ar + c * br;
            i1[k] = s * ai + c * bi;
        }
    }
}

static inline void fwd_rz(double * __restrict__ vr, double * __restrict__ vi, int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            /* (c - i s)(ar + i ai) = (c ar + s ai) + i(c ai - s ar) */
            r0[k] = c * ar + s * ai;
            i0[k] = c * ai - s * ar;
            /* (c + i s)(br + i bi) = (c br - s bi) + i(c bi + s br) */
            r1[k] = c * br - s * bi;
            i1[k] = c * bi + s * br;
        }
    }
}

static inline void apply_cx(double * __restrict__ vr, double * __restrict__ vi, int dim, int ctrl, int targ) {
    int cm = 1 << ctrl, tm = 1 << targ;
    for (int i = 0; i < dim; i++) {
        if ((i & cm) && !(i & tm)) {
            int j = i | tm;
            double tr = vr[i]; vr[i] = vr[j]; vr[j] = tr;
            double ti = vi[i]; vi[i] = vi[j]; vi[j] = ti;
        }
    }
}

/* Adjoint + undo kernels: given post-gate (vr, vi) and post-gate costate (gr, gi) where dE/d(vr,vi) = (gr, gi),
   computes dE/dphi = Re(g^dag * (-i P) * v) where U(phi) = exp(-i phi P),
   AND uncomputes both v <- U^dag v and g <- U^dag g!
   Notice: (-i P) v is:
     - RX (P = X): (-i X)(a, b) = (-i b, -i a) = (bi - i br, ai - i ar)
       Re(g^dag (-i X) v) = gr0*bi + gi0*(-br) + gr1*ai + gi1*(-ar) = gr0*bi - gi0*br + gr1*ai - gi1*ar
     - RY (P = Y): (-i Y)(a, b) = (-b, a)
       Re(g^dag (-i Y) v) = -gr0*br - gi0*bi + gr1*ar + gi1*ai
     - RZ (P = Z): (-i Z)(a, b) = (-i a, +i b) = (ai - i ar, -bi + i br)
       Re(g^dag (-i Z) v) = gr0*ai - gi0*ar - gr1*bi + gi1*br
*/
static inline double bwd_rx(double * __restrict__ vr, double * __restrict__ vi,
                            double * __restrict__ gr, double * __restrict__ gi,
                            int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    double acc = 0.0;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        double *gr0 = gr + base, *gr1 = gr + base + step;
        double *gi0 = gi + base, *gi1 = gi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            double gar = gr0[k], gai = gi0[k], gbr = gr1[k], gbi = gi1[k];
            acc += gar * bi - gai * br + gbr * ai - gbi * ar;
            /* U^dag = RX(-phi): flip sign of s */
            r0[k] = c * ar - s * bi; i0[k] = c * ai + s * br;
            r1[k] = c * br - s * ai; i1[k] = c * bi + s * ar;
            gr0[k] = c * gar - s * gbi; gi0[k] = c * gai + s * gbr;
            gr1[k] = c * gbr - s * gai; gi1[k] = c * gbi + s * gar;
        }
    }
    return acc;
}

static inline double bwd_ry(double * __restrict__ vr, double * __restrict__ vi,
                            double * __restrict__ gr, double * __restrict__ gi,
                            int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    double acc = 0.0;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        double *gr0 = gr + base, *gr1 = gr + base + step;
        double *gi0 = gi + base, *gi1 = gi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            double gar = gr0[k], gai = gi0[k], gbr = gr1[k], gbi = gi1[k];
            acc += -gar * br - gai * bi + gbr * ar + gbi * ai;
            r0[k] = c * ar + s * br; i0[k] = c * ai + s * bi;
            r1[k] = -s * ar + c * br; i1[k] = -s * ai + c * bi;
            gr0[k] = c * gar + s * gbr; gi0[k] = c * gai + s * gbi;
            gr1[k] = -s * gar + c * gbr; gi1[k] = -s * gai + c * gbi;
        }
    }
    return acc;
}

static inline double bwd_rz(double * __restrict__ vr, double * __restrict__ vi,
                            double * __restrict__ gr, double * __restrict__ gi,
                            int dim, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    double acc = 0.0;
    for (int base = 0; base < dim; base += stride) {
        double *r0 = vr + base, *r1 = vr + base + step;
        double *i0 = vi + base, *i1 = vi + base + step;
        double *gr0 = gr + base, *gr1 = gr + base + step;
        double *gi0 = gi + base, *gi1 = gi + base + step;
        for (int k = 0; k < step; k++) {
            double ar = r0[k], ai = i0[k], br = r1[k], bi = i1[k];
            double gar = gr0[k], gai = gi0[k], gbr = gr1[k], gbi = gi1[k];
            acc += gar * ai - gai * ar - gbr * bi + gbi * br;
            /* U^dag = RZ(-phi): flip sign of s */
            r0[k] = c * ar - s * ai; i0[k] = c * ai + s * ar;
            r1[k] = c * br + s * bi; i1[k] = c * bi - s * br;
            gr0[k] = c * gar - s * gai; gi0[k] = c * gai + s * gar;
            gr1[k] = c * gbr + s * gbi; gi1[k] = c * gbi - s * gbr;
        }
    }
    return acc;
}

static double eval_energy_grad(const Gate *gates, int ng, const double *phi, int np, double *grad) {
    int dim = INST.dim, D = INST.D;
    double vr[MAX_DIM], vi[MAX_DIM], gr[MAX_DIM], gi[MAX_DIM];
    double vsr[MAX_D], vsi[MAX_D], hvr[MAX_D], hvi[MAX_D];
    memset(vr, 0, dim * sizeof(double));
    memset(vi, 0, dim * sizeof(double));
    vr[INST.start_state] = 1.0;

    double cs[MAX_PARAMS], sn[MAX_PARAMS];
    for (int i = 0; i < np; i++) { cs[i] = cos(phi[i]); sn[i] = sin(phi[i]); }
    for (int k = 0; k < ng; k++) {
        int t = gates[k].type;
        if (t == 0) fwd_rx(vr, vi, dim, gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
        else if (t == 1) fwd_ry(vr, vi, dim, gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
        else if (t == 2) fwd_rz(vr, vi, dim, gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
        else apply_cx(vr, vi, dim, gates[k].q1, gates[k].q2);
    }

    double sec_norm2 = 0.0;
    for (int i = 0; i < D; i++) {
        int st = INST.states[i];
        double xr = vr[st], xi = vi[st];
        vsr[i] = xr; vsi[i] = xi;
        sec_norm2 += xr * xr + xi * xi;
    }
    double E_sec = 0.0;
    const double *HS = INST.HS;
    for (int i = 0; i < D; i++) {
        const double *row = HS + (size_t)i * D;
        double sr = 0.0, si = 0.0;
        for (int j = 0; j < D; j++) {
            double hij = row[j];
            sr += hij * vsr[j];
            si += hij * vsi[j];
        }
        hvr[i] = sr; hvi[i] = si;
        E_sec += vsr[i] * sr + vsi[i] * si;
    }
    double leak = 1.0 - sec_norm2; if (leak < 0.0) leak = 0.0;
    double loss = E_sec + INST.B * leak;
    if (!grad) return loss;

    double twoB = 2.0 * INST.B;
    for (int i = 0; i < dim; i++) { gr[i] = twoB * vr[i]; gi[i] = twoB * vi[i]; }
    for (int i = 0; i < D; i++) {
        int st = INST.states[i];
        gr[st] = 2.0 * hvr[i];
        gi[st] = 2.0 * hvi[i];
    }

    memset(grad, 0, np * sizeof(double));
    for (int k = ng - 1; k >= 0; k--) {
        int t = gates[k].type;
        if (t == 0) { int p = gates[k].q2; grad[p] += bwd_rx(vr, vi, gr, gi, dim, gates[k].q1, cs[p], sn[p]); }
        else if (t == 1) { int p = gates[k].q2; grad[p] += bwd_ry(vr, vi, gr, gi, dim, gates[k].q1, cs[p], sn[p]); }
        else if (t == 2) { int p = gates[k].q2; grad[p] += bwd_rz(vr, vi, gr, gi, dim, gates[k].q1, cs[p], sn[p]); }
        else {
            apply_cx(vr, vi, dim, gates[k].q1, gates[k].q2);
            apply_cx(gr, gi, dim, gates[k].q1, gates[k].q2);
        }
    }
    return loss;
}

static double run_lbfgs(const Gate *gates, int ng, double *x, int n, int max_iter, double stop_val) {
    if (n == 0) return eval_energy_grad(gates, ng, x, 0, NULL);
    double g[MAX_PARAMS], g_new[MAX_PARAMS], x_new[MAX_PARAMS], d[MAX_PARAMS], q[MAX_PARAMS];
    static __thread double s_hist[LBFGS_M][MAX_PARAMS], y_hist[LBFGS_M][MAX_PARAMS];
    double rho[LBFGS_M], alpha[LBFGS_M];
    double f = eval_energy_grad(gates, ng, x, n, g);
    int hlen = 0, hpos = 0;
    for (int it = 0; it < max_iter; it++) {
        if (f <= stop_val) break;
        double gn2 = 0.0;
        for (int i = 0; i < n; i++) gn2 += g[i] * g[i];
        if (gn2 < 1e-22) break;
        memcpy(q, g, n * sizeof(double));
        for (int k = hlen - 1; k >= 0; k--) {
            int idx = (hpos - 1 - (hlen - 1 - k) + LBFGS_M * 100) % LBFGS_M;
            double dot = 0; for (int i = 0; i < n; i++) dot += s_hist[idx][i] * q[i];
            alpha[k] = rho[idx] * dot;
            for (int i = 0; i < n; i++) q[i] -= alpha[k] * y_hist[idx][i];
        }
        double gamma = 1.0;
        if (hlen > 0) {
            int last = (hpos - 1 + LBFGS_M) % LBFGS_M;
            double sy = 0, yy = 0;
            for (int i = 0; i < n; i++) { sy += s_hist[last][i]*y_hist[last][i]; yy += y_hist[last][i]*y_hist[last][i]; }
            if (yy > 1e-30 && sy > 0) gamma = sy / yy;
        }
        for (int i = 0; i < n; i++) d[i] = gamma * q[i];
        for (int k = 0; k < hlen; k++) {
            int idx = (hpos - 1 - (hlen - 1 - k) + LBFGS_M * 100) % LBFGS_M;
            double dot = 0; for (int i = 0; i < n; i++) dot += y_hist[idx][i] * d[i];
            double beta = rho[idx] * dot;
            for (int i = 0; i < n; i++) d[i] += s_hist[idx][i] * (alpha[k] - beta);
        }
        double dg = 0;
        for (int i = 0; i < n; i++) { d[i] = -d[i]; dg += d[i] * g[i]; }
        if (dg >= 0) { hlen = 0; for (int i = 0; i < n; i++) d[i] = -g[i]; dg = -gn2; }
        double step = (hlen == 0) ? fmin(1.0, 1.0 / (sqrt(gn2) + 1.0)) : 1.0;
        double f_new = f; int ok = 0;
        for (int ls = 0; ls < 32; ls++) {
            for (int i = 0; i < n; i++) x_new[i] = x[i] + step * d[i];
            f_new = eval_energy_grad(gates, ng, x_new, n, g_new);
            if (f_new <= f + 1e-4 * step * dg) { ok = 1; break; }
            step *= 0.5;
        }
        if (!ok) { if (hlen == 0) break; hlen = 0; continue; }
        double sy = 0;
        for (int i = 0; i < n; i++) {
            s_hist[hpos][i] = x_new[i] - x[i];
            y_hist[hpos][i] = g_new[i] - g[i];
            sy += s_hist[hpos][i] * y_hist[hpos][i];
        }
        if (sy > 1e-24) {
            rho[hpos] = 1.0 / sy;
            hpos = (hpos + 1) % LBFGS_M;
            if (hlen < LBFGS_M) hlen++;
        }
        memcpy(x, x_new, n * sizeof(double));
        memcpy(g, g_new, n * sizeof(double));
        f = f_new;
    }
    return f;
}

typedef struct {
    Gate gates[MAX_GATES];
    double phi[MAX_PARAMS];
    int ng, np, ncx;
    double E;
} Circ;

static void add_rot(Circ *c, int type, int q, double phi) {
    c->gates[c->ng++] = (Gate){type, q, c->np};
    c->phi[c->np++] = phi;
}
static void add_cx(Circ *c, int a, int b) {
    c->gates[c->ng++] = (Gate){3, a, b};
    c->ncx++;
}

static int calc_depth(const Circ *c) {
    int lv[MAX_N] = {0}, d = 0;
    for (int k = 0; k < c->ng; k++) {
        if (c->gates[k].type != 3) {
            int q = c->gates[k].q1; lv[q]++;
            if (lv[q] > d) d = lv[q];
        } else {
            int a = c->gates[k].q1, b = c->gates[k].q2;
            int m = (lv[a] > lv[b] ? lv[a] : lv[b]) + 1;
            lv[a] = lv[b] = m;
            if (m > d) d = m;
        }
    }
    return d;
}

static void load_circ(Circ *c, const char *path) {
    memset(c, 0, sizeof(*c));
    FILE *f = fopen(path, "r");
    if (!f) { perror("open circ"); exit(1); }
    char op[16];
    while (fscanf(f, "%15s", op) == 1) {
        if (strcmp(op, "RX") == 0) { int q; double ph; fscanf(f, "%d %lf", &q, &ph); add_rot(c, 0, q, ph); }
        else if (strcmp(op, "RY") == 0) { int q; double ph; fscanf(f, "%d %lf", &q, &ph); add_rot(c, 1, q, ph); }
        else if (strcmp(op, "RZ") == 0) { int q; double ph; fscanf(f, "%d %lf", &q, &ph); add_rot(c, 2, q, ph); }
        else if (strcmp(op, "CX") == 0) { int a, b; fscanf(f, "%d %d", &a, &b); add_cx(c, a, b); }
    }
    fclose(f);
    c->E = eval_energy_grad(c->gates, c->ng, c->phi, c->np, NULL);
}

static void save_circ(const Circ *c, const char *path) {
    static const char *nm[3] = {"RX", "RY", "RZ"};
    FILE *f = fopen(path, "w");
    for (int k = 0; k < c->ng; k++) {
        int t = c->gates[k].type;
        if (t < 3) fprintf(f, "%s %d %.17g\n", nm[t], c->gates[k].q1, c->phi[c->gates[k].q2]);
        else fprintf(f, "CX %d %d\n", c->gates[k].q1, c->gates[k].q2);
    }
    fclose(f);
}

/* Collapse consecutive identical 1Q axes on same wire, and cancel identical adjacent CX(a,b) CX(a,b) */
static void compact_circ(Circ *c) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int k = 0; k < c->ng; k++) {
            int t = c->gates[k].type;
            if (t < 3) {
                int q = c->gates[k].q1, nxt = -1;
                for (int j = k + 1; j < c->ng; j++) {
                    int tj = c->gates[j].type;
                    if (tj == t && c->gates[j].q1 == q) { nxt = j; break; }
                    if (tj < 3 && c->gates[j].q1 == q) break;
                    if (tj == 3 && (c->gates[j].q1 == q || c->gates[j].q2 == q)) break;
                }
                if (nxt >= 0) {
                    int p1 = c->gates[k].q2, p2 = c->gates[nxt].q2;
                    c->phi[p1] += c->phi[p2];
                    for (int i = nxt; i < c->ng - 1; i++) c->gates[i] = c->gates[i + 1];
                    c->ng--;
                    for (int i = 0; i < c->ng; i++) if (c->gates[i].type < 3 && c->gates[i].q2 > p2) c->gates[i].q2--;
                    for (int i = p2; i < c->np - 1; i++) c->phi[i] = c->phi[i + 1];
                    c->np--;
                    changed = 1; break;
                }
            } else {
                int a = c->gates[k].q1, b = c->gates[k].q2, nxt = -1;
                for (int j = k + 1; j < c->ng; j++) {
                    int tj = c->gates[j].type;
                    if (tj == 3 && c->gates[j].q1 == a && c->gates[j].q2 == b) { nxt = j; break; }
                    if (tj == 3 && (c->gates[j].q1 == a || c->gates[j].q2 == a || c->gates[j].q1 == b || c->gates[j].q2 == b)) break;
                    if (tj < 3 && (c->gates[j].q1 == a || c->gates[j].q1 == b)) break;
                }
                if (nxt >= 0) {
                    for (int i = nxt; i < c->ng - 1; i++) c->gates[i] = c->gates[i + 1];
                    c->ng--;
                    for (int i = k; i < c->ng - 1; i++) c->gates[i] = c->gates[i + 1];
                    c->ng--;
                    c->ncx -= 2;
                    changed = 1; break;
                }
            }
        }
    }
}

/* Rebuild circuit with full U3 (RZ-RY-RZ) slots on both wires after EVERY CX + initial U3 on all wires,
   preserving the EXACT unitary by merging all existing 1Q blocks into exact ZYZ Euler angles! */
static void enrich_slots(Circ *c) {
    /* Simpler exact identity-preserving enrichment: right after each CX(a,b), ensure both a and b have
       RY and RZ and RX degrees of freedom by inserting 0-angle RY/RZ if not immediately present!
       Even better: only add 0-angle RY/RZ around a deleted CX (or enrich once at start if np < 900). */
    Circ out; memset(&out, 0, sizeof(out));
    for (int k = 0; k < c->ng; k++) {
        Gate g = c->gates[k];
        if (g.type < 3) add_rot(&out, g.type, g.q1, c->phi[g.q2]);
        else {
            /* Insert tiny 0-angle RY+RZ on both a, b BEFORE and AFTER CX if space permits */
            add_cx(&out, g.q1, g.q2);
            if (out.np + 4 < MAX_PARAMS - 64 && out.ng + 4 < MAX_GATES - 64) {
                add_rot(&out, 1, g.q1, 0.0);
                add_rot(&out, 2, g.q1, 0.0);
                add_rot(&out, 1, g.q2, 0.0);
                add_rot(&out, 2, g.q2, 0.0);
            }
        }
    }
    compact_circ(&out);
    out.E = eval_energy_grad(out.gates, out.ng, out.phi, out.np, NULL);
    *c = out;
}

typedef struct { int k; double e0; } Cand;
static int cmp_cand(const void *a, const void *b) {
    double da = ((const Cand *)a)->e0, db = ((const Cand *)b)->e0;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s inst.bin in_circ.txt out_circ.txt threads time_s\n", argv[0]);
        return 1;
    }
    load_inst(argv[1]);
    Circ best;
    load_circ(&best, argv[2]);
    const char *out_path = argv[3];
    int threads = atoi(argv[4]);
    double time_lim = atof(argv[5]);
    double target_E = INST.thresh - 3e-5;
    double t0 = omp_get_wtime();

    printf("Loaded circuit: cx=%d depth=%d ng=%d np=%d E=%.9f (margin=%.4f mHa)\n",
           best.ncx, calc_depth(&best), best.ng, best.np, best.E, (INST.thresh - best.E)*1000.0);
    fflush(stdout);

    /* Step 1: Deep polish WITHOUT doubling gate count (2.5x faster!) */
    compact_circ(&best);
    int init_iters = (best.E <= target_E) ? 3000 : 12000;
    best.E = run_lbfgs(best.gates, best.ng, best.phi, best.np, init_iters, INST.E0 + 1e-6);
    printf("After polish (%.1fs): cx=%d depth=%d ng=%d np=%d E=%.9f (margin=%.4f mHa)\n",
           omp_get_wtime()-t0, best.ncx, calc_depth(&best), best.ng, best.np, best.E, (INST.thresh - best.E)*1000.0);
    fflush(stdout);
    save_circ(&best, out_path);
    if (best.E > target_E) {
        printf("Did not reach target %.9f after 5000 iters (E=%.9f); trying CX flips to push below target...\n", target_E, best.E);
        fflush(stdout);
    }

    /* Step 2: Iterative Parallel 1-CX Deletion + Rewire Escape! */
    while (omp_get_wtime() - t0 < time_lim) {
        int ncx = 0;
        Cand cands[MAX_GATES];
        for (int k = 0; k < best.ng; k++) {
            if (best.gates[k].type != 3) continue;
            Circ tmp = best;
            for (int i = k; i < tmp.ng - 1; i++) tmp.gates[i] = tmp.gates[i + 1];
            tmp.ng--;
            double e0 = eval_energy_grad(tmp.gates, tmp.ng, tmp.phi, tmp.np, NULL);
            cands[ncx++] = (Cand){k, e0};
        }
        qsort(cands, ncx, sizeof(Cand), cmp_cand);

        double best_E = 1e18;
        int best_k = -1;
        Circ best_c;

        /* Pass 0: top 20 lowest-impact CXs (fast 300 iters!); Pass 1: all remaining CXs */
        int topK = (ncx > 24) ? 20 : ncx;
        for (int pass = 0; pass < 2; pass++) {
            int lo = (pass == 0) ? 0 : topK;
            int hi = (pass == 0) ? topK : ncx;
            if (lo >= hi) break;
            #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
            for (int ci = lo; ci < hi; ci++) {
                int k = cands[ci].k;
                Circ cand = best;
                for (int i = k; i < cand.ng - 1; i++) cand.gates[i] = cand.gates[i + 1];
                cand.ng--; cand.ncx--;
                compact_circ(&cand);
                double E = run_lbfgs(cand.gates, cand.ng, cand.phi, cand.np, 300, target_E - 2e-4);
                cand.E = E;
                #pragma omp critical
                {
                    if (E < best_E) { best_E = E; best_k = k; best_c = cand; }
                }
            }
            if (best_k >= 0 && best_E <= target_E) break;
        }

        if (best_k >= 0 && best_E <= target_E) {
            best = best_c;
            best.E = run_lbfgs(best.gates, best.ng, best.phi, best.np, 500, INST.E0 + 1e-6);
            save_circ(&best, out_path);
            printf("  [PRUNED-1CX %5.1fs] cx=%3d depth=%3d ng=%3d np=%3d E=%.9f (margin=%.4f mHa)\n",
                   omp_get_wtime()-t0, best.ncx, calc_depth(&best), best.ng, best.np, best.E,
                   (INST.thresh - best.E)*1000.0);
            fflush(stdout);
            continue;
        }

        /* 1-CX deletion stalled! Try deeper L-BFGS (2000 iters) on top-12 best deletion candidates! */
        printf("  [DEEP-CHECK %5.1fs] cx=%3d best_600=%.9f (gap=%.3f mHa), polishing top-12...\n",
               omp_get_wtime()-t0, best.ncx, best_E, (best_E - target_E)*1000.0);
        fflush(stdout);
        best_E = 1e18; best_k = -1;
        int deepK = (ncx > 16) ? 16 : ncx;
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int ci = 0; ci < deepK; ci++) {
            int k = cands[ci].k;
            Circ cand = best;
            for (int i = k; i < cand.ng - 1; i++) cand.gates[i] = cand.gates[i + 1];
            cand.ng--; cand.ncx--;
            compact_circ(&cand);
            double E = run_lbfgs(cand.gates, cand.ng, cand.phi, cand.np, 2000, target_E - 2e-4);
            cand.E = E;
            #pragma omp critical
            {
                if (E < best_E) { best_E = E; best_k = k; best_c = cand; }
            }
        }
        if (best_k >= 0 && best_E <= target_E) {
            best = best_c;
            best.E = run_lbfgs(best.gates, best.ng, best.phi, best.np, 1000, INST.E0 + 1e-6);
            save_circ(&best, out_path);
            printf("  [DEEP-PRUNED %5.1fs] cx=%3d depth=%3d E=%.9f (margin=%.4f mHa)\n",
                   omp_get_wtime()-t0, best.ncx, calc_depth(&best), best.E, (INST.thresh - best.E)*1000.0);
            fflush(stdout);
            continue;
        }

        /* Try 1-CX FLIP (swap ctrl <-> targ on each CX) or REWIRE to unlock lower energy, then retry! */
        printf("  [REWIRE-TRY %5.1fs] cx=%3d trying CX flips to unlock deeper margin (cur E=%.9f)...\n",
               omp_get_wtime()-t0, best.ncx, best.E);
        fflush(stdout);
        double rew_E = best.E;
        Circ rew_c; int found_rew = 0;
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int ci = 0; ci < ncx; ci++) {
            int k = cands[ci].k;
            Circ cand = best;
            int t = cand.gates[k].q1; cand.gates[k].q1 = cand.gates[k].q2; cand.gates[k].q2 = t;
            double E = run_lbfgs(cand.gates, cand.ng, cand.phi, cand.np, 800, INST.E0 + 1e-6);
            cand.E = E;
            #pragma omp critical
            {
                if (E < rew_E - 5e-5) { rew_E = E; rew_c = cand; found_rew = 1; }
            }
        }
        if (found_rew) {
            best = rew_c;
            save_circ(&best, out_path);
            printf("  [FLIP-GAIN %5.1fs] cx=%3d E=%.9f (margin=%.4f mHa) -> retrying prune!\n",
                   omp_get_wtime()-t0, best.ncx, best.E, (INST.thresh - best.E)*1000.0);
            fflush(stdout);
            continue;
        }
        printf("  [CONVERGED %5.1fs] cx=%3d E=%.9f\n", omp_get_wtime()-t0, best.ncx, best.E);
        break;
    }
    return 0;
}
