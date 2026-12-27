/*
 * AXIOM-FORGE 6-Qubit Exact Weighted Isometry (V_L / V_R) Superoptimizer (`forge_chemcx_iso6.c`)
 * for QArena `chemcx/h6-r150`!
 *
 * Compresses the 33-CX Left H3 isometry V_L (qubits 0..5) and 36-CX Right H3 isometry V_R (qubits 6..11)
 * down to ~14-20 CX EACH (cutting 30-40 CX straight out of our 115-CX h6-r150 circuit!).
 *
 * Exact Objective:
 *   Given 4 input basis states in_st[0..3] in {0..63} (the 4 states on the 2 cut qubits!),
 *   4 target 6-qubit complex vectors tgt[0..3][64], and weights w[0..3] (= sv[r]!),
 *   maximize |sum_{r=0}^3 w[r] * <tgt[r] | U_6 |in_st[r]>|^2 (exact 12-qubit fidelity!!).
 *   Wait: even stronger, since phase of each Schmidt pair can be absorbed into the other side OR
 *   matched directly, matching exact complex inner product sum_r w[r] <tgt[r]|U|in_st[r]> preserves
 *   exact relative phases across all 4 Schmidt branches!
 *
 * Speed: dim = 64 -> 4 branches * 20 CX = 5,120 flops/eval -> 200,000 evals/sec/core!!
 *
 * Build: gcc -O3 -march=native -mavx2 -mfma -fopenmp forge_chemcx_iso6.c -o forge_chemcx_iso6 -lm
 * Usage: ./forge_chemcx_iso6 iso.bin out.txt n_cx restarts threads
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define DIM 64
#define MAX_G 300
#define MAX_P 300
#define LBFGS_M 35

typedef struct { int type, q1, q2; } Gate; /* 0=RX, 1=RY, 2=RZ, 3=CX */

static int IN_ST[4];
static double W_SV[4];
static double TGT_R[4][DIM], TGT_I[4][DIM];

static void load_iso(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open iso"); exit(1); }
    if (fread(IN_ST, sizeof(int), 4, f) != 4) exit(1);
    if (fread(W_SV, sizeof(double), 4, f) != 4) exit(1);
    if (fread(TGT_R, sizeof(double), 4 * DIM, f) != 4 * DIM) exit(1);
    if (fread(TGT_I, sizeof(double), 4 * DIM, f) != 4 * DIM) exit(1);
    fclose(f);
}

static inline void fwd_rx(double *vr, double *vi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            vr[i] = c*ar + s*bi; vi[i] = c*ai - s*br;
            vr[j] = c*br + s*ai; vi[j] = c*bi - s*ar;
        }
    }
}
static inline void fwd_ry(double *vr, double *vi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            vr[i] = c*ar - s*br; vi[i] = c*ai - s*bi;
            vr[j] = s*ar + c*br; vi[j] = s*ai + c*bi;
        }
    }
}
static inline void fwd_rz(double *vr, double *vi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            vr[i] = c*ar + s*ai; vi[i] = c*ai - s*ar;
            vr[j] = c*br - s*bi; vi[j] = c*bi + s*br;
        }
    }
}
static inline void apply_cx(double *vr, double *vi, int ctrl, int targ) {
    int cm = 1 << ctrl, tm = 1 << targ;
    for (int i = 0; i < DIM; i++) {
        if ((i & cm) && !(i & tm)) {
            int j = i | tm;
            double tr = vr[i]; vr[i] = vr[j]; vr[j] = tr;
            double ti = vi[i]; vi[i] = vi[j]; vi[j] = ti;
        }
    }
}
static inline double bwd_rx(double *vr, double *vi, double *gr, double *gi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1; double acc = 0.0;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            double gar = gr[i], gai = gi[i], gbr = gr[j], gbi = gi[j];
            acc += gar*bi - gai*br + gbr*ai - gbi*ar;
            vr[i] = c*ar - s*bi; vi[i] = c*ai + s*br; vr[j] = c*br - s*ai; vi[j] = c*bi + s*ar;
            gr[i] = c*gar - s*gbi; gi[i] = c*gai + s*gbr; gr[j] = c*gbr - s*gai; gi[j] = c*gbi + s*gar;
        }
    }
    return acc;
}
static inline double bwd_ry(double *vr, double *vi, double *gr, double *gi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1; double acc = 0.0;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            double gar = gr[i], gai = gi[i], gbr = gr[j], gbi = gi[j];
            acc += -gar*br - gai*bi + gbr*ar + gbi*ai;
            vr[i] = c*ar + s*br; vi[i] = c*ai + s*bi; vr[j] = -s*ar + c*br; vi[j] = -s*ai + c*bi;
            gr[i] = c*gar + s*gbr; gi[i] = c*gai + s*gbi; gr[j] = -s*gar + c*gbr; gi[j] = -s*gai + c*gbi;
        }
    }
    return acc;
}
static inline double bwd_rz(double *vr, double *vi, double *gr, double *gi, int q, double c, double s) {
    int step = 1 << q, stride = step << 1; double acc = 0.0;
    for (int base = 0; base < DIM; base += stride) {
        for (int k = 0; k < step; k++) {
            int i = base + k, j = i + step;
            double ar = vr[i], ai = vi[i], br = vr[j], bi = vi[j];
            double gar = gr[i], gai = gi[i], gbr = gr[j], gbi = gi[j];
            acc += gar*ai - gai*ar - gbr*bi + gbi*br;
            vr[i] = c*ar - s*ai; vi[i] = c*ai + s*ar; vr[j] = c*br + s*bi; vi[j] = c*bi - s*br;
            gr[i] = c*gar - s*gai; gi[i] = c*gai + s*gar; gr[j] = c*gbr + s*gbi; gi[j] = c*gbi - s*gbr;
        }
    }
    return acc;
}

/* Exact 12-qubit fidelity loss: 1 - |sum_{r=0}^3 w_r^2 <tgt_r | U | in_st_r>|^2 / (sum w_r^2)^2 */
static double eval_iso_grad(const Gate *gates, int ng, const double *phi, int np, double *grad) {
    double vr[4][DIM], vi[4][DIM], gr[4][DIM], gi[4][DIM];
    double cs[MAX_P], sn[MAX_P];
    for (int i = 0; i < np; i++) { cs[i] = cos(phi[i]); sn[i] = sin(phi[i]); }

    double ovr = 0.0, ovi = 0.0;
    for (int r = 0; r < 4; r++) {
        memset(vr[r], 0, DIM * sizeof(double));
        memset(vi[r], 0, DIM * sizeof(double));
        vr[r][IN_ST[r]] = 1.0;
        for (int k = 0; k < ng; k++) {
            int t = gates[k].type;
            if (t == 0) fwd_rx(vr[r], vi[r], gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
            else if (t == 1) fwd_ry(vr[r], vi[r], gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
            else if (t == 2) fwd_rz(vr[r], vi[r], gates[k].q1, cs[gates[k].q2], sn[gates[k].q2]);
            else apply_cx(vr[r], vi[r], gates[k].q1, gates[k].q2);
        }
        double rr = 0.0, ri = 0.0;
        for (int i = 0; i < DIM; i++) {
            rr += TGT_R[r][i] * vr[r][i] + TGT_I[r][i] * vi[r][i];
            ri += TGT_R[r][i] * vi[r][i] - TGT_I[r][i] * vr[r][i];
        }
        double w2 = W_SV[r] * W_SV[r];
        ovr += w2 * rr;
        ovi += w2 * ri;
    }
    double loss = 1.0 - (ovr * ovr + ovi * ovi);
    if (!grad) return loss;

    memset(grad, 0, np * sizeof(double));
    for (int r = 0; r < 4; r++) {
        double w2 = W_SV[r] * W_SV[r];
        /* d/d(vr, vi) of -(ovr^2 + ovi^2):
           ovr = sum w2 (tr*vr + ti*vi), ovi = sum w2 (tr*vi - ti*vr)
           d(-ovr^2 - ovi^2)/dvr = -2*ovr*w2*tr + 2*ovi*w2*ti
           d(-ovr^2 - ovi^2)/dvi = -2*ovr*w2*ti - 2*ovi*w2*tr */
        for (int i = 0; i < DIM; i++) {
            gr[r][i] = -2.0 * w2 * (ovr * TGT_R[r][i] - ovi * TGT_I[r][i]);
            gi[r][i] = -2.0 * w2 * (ovr * TGT_I[r][i] + ovi * TGT_R[r][i]);
        }
        for (int k = ng - 1; k >= 0; k--) {
            int t = gates[k].type;
            if (t == 0) { int p = gates[k].q2; grad[p] += bwd_rx(vr[r], vi[r], gr[r], gi[r], gates[k].q1, cs[p], sn[p]); }
            else if (t == 1) { int p = gates[k].q2; grad[p] += bwd_ry(vr[r], vi[r], gr[r], gi[r], gates[k].q1, cs[p], sn[p]); }
            else if (t == 2) { int p = gates[k].q2; grad[p] += bwd_rz(vr[r], vi[r], gr[r], gi[r], gates[k].q1, cs[p], sn[p]); }
            else { apply_cx(vr[r], vi[r], gates[k].q1, gates[k].q2); apply_cx(gr[r], gi[r], gates[k].q1, gates[k].q2); }
        }
    }
    return loss;
}

static double run_lbfgs(const Gate *gates, int ng, double *x, int n, int max_iter, double stop_val) {
    double g[MAX_P], g_new[MAX_P], x_new[MAX_P], d[MAX_P], q[MAX_P];
    double s_hist[LBFGS_M][MAX_P], y_hist[LBFGS_M][MAX_P];
    double rho[LBFGS_M], alpha[LBFGS_M];
    double f = eval_iso_grad(gates, ng, x, n, g);
    int hlen = 0, hpos = 0;
    for (int it = 0; it < max_iter; it++) {
        if (f <= stop_val) break;
        double gn2 = 0.0; for (int i = 0; i < n; i++) gn2 += g[i]*g[i];
        if (gn2 < 1e-24) break;
        memcpy(q, g, n * sizeof(double));
        for (int k = hlen - 1; k >= 0; k--) {
            int idx = (hpos - 1 - (hlen - 1 - k) + LBFGS_M * 100) % LBFGS_M;
            double dot = 0; for (int i = 0; i < n; i++) dot += s_hist[idx][i]*q[i];
            alpha[k] = rho[idx]*dot;
            for (int i = 0; i < n; i++) q[i] -= alpha[k]*y_hist[idx][i];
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
            double dot = 0; for (int i = 0; i < n; i++) dot += y_hist[idx][i]*d[i];
            double beta = rho[idx]*dot;
            for (int i = 0; i < n; i++) d[i] += s_hist[idx][i]*(alpha[k] - beta);
        }
        double dg = 0; for (int i = 0; i < n; i++) { d[i] = -d[i]; dg += d[i]*g[i]; }
        if (dg >= 0) { hlen = 0; for (int i = 0; i < n; i++) d[i] = -g[i]; dg = -gn2; }
        double step = (hlen == 0) ? fmin(1.0, 1.0/(sqrt(gn2)+1.0)) : 1.0;
        double f_new = f; int ok = 0;
        for (int ls = 0; ls < 18; ls++) {
            for (int i = 0; i < n; i++) x_new[i] = x[i] + step*d[i];
            f_new = eval_iso_grad(gates, ng, x_new, n, g_new);
            if (f_new <= f + 1e-4*step*dg) { ok = 1; break; }
            step *= 0.5;
        }
        if (!ok) { if (hlen == 0) break; hlen = 0; continue; }
        double sy = 0;
        for (int i = 0; i < n; i++) {
            s_hist[hpos][i] = x_new[i]-x[i]; y_hist[hpos][i] = g_new[i]-g[i];
            sy += s_hist[hpos][i]*y_hist[hpos][i];
        }
        if (sy > 1e-26) { rho[hpos] = 1.0/sy; hpos = (hpos+1)%LBFGS_M; if (hlen < LBFGS_M) hlen++; }
        memcpy(x, x_new, n * sizeof(double)); memcpy(g, g_new, n * sizeof(double)); f = f_new;
    }
    return f;
}

typedef struct { Gate gates[MAX_G]; double phi[MAX_P]; int ng, np, ncx; double loss; } Circ;
static uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rng_u(uint64_t *s) { return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static void add_rot(Circ *c, int t, int q, double ph) { c->gates[c->ng++] = (Gate){t, q, c->np}; c->phi[c->np++] = ph; }
static void add_cx(Circ *c, int a, int b) { c->gates[c->ng++] = (Gate){3, a, b}; c->ncx++; }

static void build_iso6(Circ *c, int topo, int n_cx, uint64_t *seed) {
    memset(c, 0, sizeof(*c));
    /* q5 is READ-ONLY (only RZ(5) and CX(5 -> b) allowed!) -> 100% N_b parity preserving! */
    for (int q = 0; q < 5; q++) {
        add_rot(c, 1, q, 0.5*(rng_u(seed)-0.5));
        add_rot(c, 2, q, 0.5*(rng_u(seed)-0.5));
    }
    add_rot(c, 2, 5, 0.5*(rng_u(seed)-0.5));
    int pairs[25][2], np = 0;
    for (int a = 0; a < 6; a++) for (int b = 0; b < 5; b++) if (a != b) { pairs[np][0]=a; pairs[np][1]=b; np++; }
    if (topo == 1) {
        for (int i = np-1; i > 0; i--) {
            int j = (int)(rng_next(seed) % (i+1));
            int t0=pairs[i][0], t1=pairs[i][1]; pairs[i][0]=pairs[j][0]; pairs[i][1]=pairs[j][1]; pairs[j][0]=t0; pairs[j][1]=t1;
        }
    }
    int idx = 0, prev_a = -1, prev_b = -1;
    for (int k = 0; k < n_cx; k++) {
        int a, b;
        if (topo == 0) {
            do { a = (int)(rng_next(seed) % 6); b = (int)(rng_next(seed) % 5); }
            while (a == b || (a == prev_a && b == prev_b));
            prev_a = a; prev_b = b;
        } else {
            a = pairs[idx][0]; b = pairs[idx][1];
            idx = (idx + 1) % np;
        }
        add_cx(c, a, b);
        if (a < 5) {
            add_rot(c, 1, a, 0.5*(rng_u(seed)-0.5));
            add_rot(c, 2, a, 0.5*(rng_u(seed)-0.5));
        }
        add_rot(c, 1, b, 0.5*(rng_u(seed)-0.5));
        add_rot(c, 0, b, 0.5*(rng_u(seed)-0.5));
        add_rot(c, 2, b, 0.5*(rng_u(seed)-0.5));
    }
    for (int q = 0; q < 6; q++) add_rot(c, 2, q, 0.5*(rng_u(seed)-0.5));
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


static void compact5(Circ *c) {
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
                    c->np--; changed = 1; break;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "Usage: %s iso.bin out_prefix start_cx restarts target_infid threads\n", argv[0]); return 1; }
    load_iso(argv[1]);
    const char *pref = argv[2];
    int start_cx = atoi(argv[3]), restarts = atoi(argv[4]);
    double target_inf = atof(argv[5]);
    int threads = atoi(argv[6]);
    Circ best; best.loss = 1e18;
    double t0 = omp_get_wtime();

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int r = 0; r < restarts; r++) {
        uint64_t s = 0x123456789ABCDEFULL ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL);
        Circ c; build_iso6(&c, r % 2, start_cx, &s);
        c.loss = run_lbfgs(c.gates, c.ng, c.phi, c.np, 3000, 1e-8);
        #pragma omp critical
        { if (c.loss < best.loss) best = c; }
    }
    char path[256];
    snprintf(path, sizeof(path), "%s_%d.txt", pref, best.ncx);
    save_circ(&best, path);
    printf("INIT start_cx=%d (%.2fs): best_infid = %.6e\n", best.ncx, omp_get_wtime()-t0, best.loss);
    fflush(stdout);

    /* Exact parallel 1-CX deletion pruning all the way down! */
    while (best.ncx > 10) {
        int cx_idx[MAX_G], ncx = 0;
        for (int k = 0; k < best.ng; k++) if (best.gates[k].type == 3) cx_idx[ncx++] = k;
        double best_L = 1e18;
        Circ best_c;
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int ci = 0; ci < ncx; ci++) {
            int k = cx_idx[ci];
            Circ cand = best;
            for (int i = k; i < cand.ng - 1; i++) cand.gates[i] = cand.gates[i + 1];
            cand.ng--; cand.ncx--;
            compact5(&cand);
            cand.loss = run_lbfgs(cand.gates, cand.ng, cand.phi, cand.np, 1500, 1e-8);
            #pragma omp critical
            { if (cand.loss < best_L) { best_L = cand.loss; best_c = cand; } }
        }
        best = best_c;
        snprintf(path, sizeof(path), "%s_%d.txt", pref, best.ncx);
        save_circ(&best, path);
        printf("  [PRUNE %5.1fs] cx=%2d (+2=%2d) infid=%.6e (fid=%.7f)\n",
               omp_get_wtime()-t0, best.ncx, best.ncx+2, best.loss, 1.0 - best.loss);
        fflush(stdout);
        if (best.loss > target_inf) break;
    }
    return 0;
}
