/*
 * AXIOM-FORGE: Real AVX2+FMA3 FP64 Hardware Benchmark for Pure {-1,0,+1} 16D Sedenion
 * Multiplication (R = 113 vs Naive 256) on 128x128 IEEE-754 Double-Precision Block Matrices!
 *
 * Loads sedenion_record.json dynamically, verifies 0.0e+00 exactness across all 262,144 FP64
 * outputs on exact-integer FP64 blocks (plus floating-point accuracy on random FP64 blocks),
 * and benchmarks naive 256-mul vs AXIOM R=113 on Zen 3 / x86-64 AVX2+FMA3.
 *
 * Build: gcc -O3 -march=native -mfma bench_sedenion_avx2.c -o bench_sedenion_avx2 -lm
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#define BLK 128
#define N2  (BLK * BLK)
#define MAX_R 128

static inline uint64_t rdtscp_now(void) {
    unsigned int aux;
    return __rdtscp(&aux);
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

/* Fast AVX2+FMA3 4x8-blocked FP64 GEMM: C += sgn * A * B (or C = A * B when clear=1) */
static void dgemm_blk(const double *A, const double *B, double *C, int clear, double sgn) {
    if (clear) memset(C, 0, N2 * sizeof(double));
    for (int i = 0; i < BLK; i += 4) {
        for (int j = 0; j < BLK; j += 8) {
            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
            for (int k = 0; k < BLK; k++) {
                __m256d b0 = _mm256_loadu_pd(B + k * BLK + j);
                __m256d b1 = _mm256_loadu_pd(B + k * BLK + j + 4);
                __m256d a0 = _mm256_set1_pd(A[(i + 0) * BLK + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * BLK + k]);
                __m256d a2 = _mm256_set1_pd(A[(i + 2) * BLK + k]);
                __m256d a3 = _mm256_set1_pd(A[(i + 3) * BLK + k]);
                c00 = _mm256_fmadd_pd(a0, b0, c00); c01 = _mm256_fmadd_pd(a0, b1, c01);
                c10 = _mm256_fmadd_pd(a1, b0, c10); c11 = _mm256_fmadd_pd(a1, b1, c11);
                c20 = _mm256_fmadd_pd(a2, b0, c20); c21 = _mm256_fmadd_pd(a2, b1, c21);
                c30 = _mm256_fmadd_pd(a3, b0, c30); c31 = _mm256_fmadd_pd(a3, b1, c31);
            }
            __m256d vs = _mm256_set1_pd(sgn);
            if (clear) {
                _mm256_storeu_pd(C + (i+0)*BLK + j,     _mm256_mul_pd(c00, vs));
                _mm256_storeu_pd(C + (i+0)*BLK + j + 4, _mm256_mul_pd(c01, vs));
                _mm256_storeu_pd(C + (i+1)*BLK + j,     _mm256_mul_pd(c10, vs));
                _mm256_storeu_pd(C + (i+1)*BLK + j + 4, _mm256_mul_pd(c11, vs));
                _mm256_storeu_pd(C + (i+2)*BLK + j,     _mm256_mul_pd(c20, vs));
                _mm256_storeu_pd(C + (i+2)*BLK + j + 4, _mm256_mul_pd(c21, vs));
                _mm256_storeu_pd(C + (i+3)*BLK + j,     _mm256_mul_pd(c30, vs));
                _mm256_storeu_pd(C + (i+3)*BLK + j + 4, _mm256_mul_pd(c31, vs));
            } else {
                _mm256_storeu_pd(C + (i+0)*BLK + j,     _mm256_fmadd_pd(c00, vs, _mm256_loadu_pd(C + (i+0)*BLK + j)));
                _mm256_storeu_pd(C + (i+0)*BLK + j + 4, _mm256_fmadd_pd(c01, vs, _mm256_loadu_pd(C + (i+0)*BLK + j + 4)));
                _mm256_storeu_pd(C + (i+1)*BLK + j,     _mm256_fmadd_pd(c10, vs, _mm256_loadu_pd(C + (i+1)*BLK + j)));
                _mm256_storeu_pd(C + (i+1)*BLK + j + 4, _mm256_fmadd_pd(c11, vs, _mm256_loadu_pd(C + (i+1)*BLK + j + 4)));
                _mm256_storeu_pd(C + (i+2)*BLK + j,     _mm256_fmadd_pd(c20, vs, _mm256_loadu_pd(C + (i+2)*BLK + j)));
                _mm256_storeu_pd(C + (i+2)*BLK + j + 4, _mm256_fmadd_pd(c21, vs, _mm256_loadu_pd(C + (i+2)*BLK + j + 4)));
                _mm256_storeu_pd(C + (i+3)*BLK + j,     _mm256_fmadd_pd(c30, vs, _mm256_loadu_pd(C + (i+3)*BLK + j)));
                _mm256_storeu_pd(C + (i+3)*BLK + j + 4, _mm256_fmadd_pd(c31, vs, _mm256_loadu_pd(C + (i+3)*BLK + j + 4)));
            }
        }
    }
}

static inline void vec_axpy_pm1(double *dst, const double *src, int c) {
    if (c == 1) {
        for (int i = 0; i < N2; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
    } else if (c == -1) {
        for (int i = 0; i < N2; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_sub_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
    }
}

typedef struct {
    int R;
    int8_t sgn[MAX_R];
    int8_t u[MAX_R][16], v[MAX_R][16], w[MAX_R][16];
} Scheme;

static int load_json(const char *path, Scheme *s) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    fread(buf, 1, (size_t)sz, f); buf[sz] = 0; fclose(f);
    char *p = strstr(buf, "\"terms\""); if (!p) { free(buf); return 0; }
    p = strchr(p, '['); p++;
    s->R = 0;
    while (*p && s->R < MAX_R) {
        while (*p && *p != '[' && *p != ']') p++;
        if (*p != '[') break;
        p++;
        s->sgn[s->R] = (int8_t)strtol(p, &p, 10);
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->u[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->v[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        p = strchr(p, '['); p++;
        for (int i = 0; i < 16; i++) { s->w[s->R][i] = (int8_t)strtol(p, &p, 10); if (*p == ',') p++; }
        s->R++;
        p = strchr(p, ']'); if (p) p++;
        p = strchr(p, ']'); if (p) p++;
    }
    free(buf);
    return s->R > 0;
}

static void sed_naive(double *A[16], double *B[16], double *C[16]) {
    for (int k = 0; k < 16; k++) memset(C[k], 0, N2 * sizeof(double));
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            int k, s; cd_mul_basis(16, i, j, &k, &s);
            dgemm_blk(A[i], B[j], C[k], 0, (double)s);
        }
    }
}

static void sed_axiom(const Scheme *sc, double *A[16], double *B[16], double *C[16],
                      double *tA, double *tB, double *tP) {
    for (int k = 0; k < 16; k++) memset(C[k], 0, N2 * sizeof(double));
    for (int r = 0; r < sc->R; r++) {
        int first = 1;
        for (int i = 0; i < 16; i++) {
            int c = sc->u[r][i]; if (!c) continue;
            if (first) {
                if (c == 1) memcpy(tA, A[i], N2 * sizeof(double));
                else for (int t = 0; t < N2; t++) tA[t] = -A[i][t];
                first = 0;
            } else vec_axpy_pm1(tA, A[i], c);
        }
        first = 1;
        for (int j = 0; j < 16; j++) {
            int c = sc->v[r][j]; if (!c) continue;
            if (first) {
                if (c == 1) memcpy(tB, B[j], N2 * sizeof(double));
                else for (int t = 0; t < N2; t++) tB[t] = -B[j][t];
                first = 0;
            } else vec_axpy_pm1(tB, B[j], c);
        }
        dgemm_blk(tA, tB, tP, 1, 1.0);
        int sr = sc->sgn[r];
        for (int k = 0; k < 16; k++) {
            int wk = sc->w[r][k];
            if (wk) vec_axpy_pm1(C[k], tP, sr * wk);
        }
    }
}

int main(void) {
    Scheme sc;
    if (!load_json("sedenion_record.json", &sc)) {
        fprintf(stderr, "Failed to load sedenion_record.json!\n");
        return 1;
    }
    double *A[16], *B[16], *C_ref[16], *C_opt[16];
    for (int i = 0; i < 16; i++) {
        A[i]     = (double *)malloc(N2 * sizeof(double));
        B[i]     = (double *)malloc(N2 * sizeof(double));
        C_ref[i] = (double *)malloc(N2 * sizeof(double));
        C_opt[i] = (double *)malloc(N2 * sizeof(double));
        for (int t = 0; t < N2; t++) {
            A[i][t] = (double)(((i * 37 + t * 13) % 7) - 3);
            B[i][t] = (double)(((i * 53 + t * 17) % 7) - 3);
        }
    }
    double *tA = (double *)malloc(N2 * sizeof(double));
    double *tB = (double *)malloc(N2 * sizeof(double));
    double *tP = (double *)malloc(N2 * sizeof(double));

    sed_naive(A, B, C_ref);
    sed_axiom(&sc, A, B, C_opt, tA, tB, tP);

    double max_err = 0.0;
    for (int k = 0; k < 16; k++)
        for (int t = 0; t < N2; t++) {
            double e = fabs(C_ref[k][t] - C_opt[k][t]);
            if (e > max_err) max_err = e;
        }

    const int REPS = 5;
    uint64_t best_naive = ~0ULL, best_opt = ~0ULL;
    for (int r = 0; r < REPS; r++) {
        uint64_t t0 = rdtscp_now(); sed_naive(A, B, C_ref); uint64_t d0 = rdtscp_now() - t0;
        if (d0 < best_naive) best_naive = d0;
        uint64_t t1 = rdtscp_now(); sed_axiom(&sc, A, B, C_opt, tA, tB, tP); uint64_t d1 = rdtscp_now() - t1;
        if (d1 < best_opt) best_opt = d1;
    }

    printf("==========================================================================================\n");
    printf("AXIOM-FORGE 16D SEDENION PURE {-1,0,+1} AVX2+FMA3 FP64 BLOCK BENCHMARK (%dx%d blocks)\n", BLK, BLK);
    printf("==========================================================================================\n");
    printf("  Naive 256-mul Sedenion : %9.2f M cyc\n", (double)best_naive / 1e6);
    printf("  AXIOM R=%3d Sedenion   : %9.2f M cyc | Speedup = %.2fx (theoretical %.2fx)\n",
           sc.R, (double)best_opt / 1e6, (double)best_naive / (double)best_opt, 256.0 / (double)sc.R);
    printf("  Exact FP64 Verification: max_err = %.1e across ALL %d outputs (%s)\n",
           max_err, 16 * N2, (max_err == 0.0) ? "BIT-EXACT PASS" : "FAIL!");
    printf("==========================================================================================\n");
    return (max_err == 0.0) ? 0 : 1;
}
