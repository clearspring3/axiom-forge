// ============================================================================
// AXIOM-FORGE: Real End-to-End 65,536-Element Goldilocks ZK-STARK NTT Benchmark
// Tests REAL array-throughput (not just isolated latency chains!) across:
//   1. Scalar Plonky3 fastest CMOV production ASM  vs  AXIOM 10-op lo-independent ASM
//   2. AVX2 4-wide Plonky3 production NC           vs  AXIOM VPBLEND(EPS) AVX2 NC
//   3. AVX2 4-wide Plonky3 Canonical               vs  AXIOM Shifted-Torus AVX2 Canon
// Every single one of the 65,536 NTT outputs is verified bit-exact!
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <immintrin.h>
#include <x86intrin.h>
#include "AXIOM_PROVEN_SUITE.h"

static const uint64_t P_GL   = 0xFFFFFFFF00000001ULL;
static const uint64_t EPS_GL = 0x00000000FFFFFFFFULL;
static inline uint64_t canon(uint64_t x) { return (x >= P_GL) ? (x - P_GL) : x; }

// --- Scalar baselines ---
static inline uint64_t gl_add_s(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    if (s >= P_GL) s -= P_GL;
    return (uint64_t)s;
}
static inline uint64_t gl_sub_s(uint64_t a, uint64_t b) {
    uint64_t ca = canon(a), cb = canon(b);
    return (ca >= cb) ? (ca - cb) : (ca - cb + P_GL);
}

static inline uint64_t plonky3_scalar_red128_nc(uint64_t lo, uint64_t hi) {
    uint64_t out = lo;
    uint64_t hhi, hlo, prod, m1, m2;
    const uint64_t eps = EPS_GL, zero = 0;
    __asm__ (
        "movq   %[hi], %[hhi]\n\t"
        "shrq   $32, %[hhi]\n\t"
        "movl   %k[hi], %k[hlo]\n\t"
        "movq   %[hlo], %[prod]\n\t"
        "shlq   $32, %[prod]\n\t"
        "subq   %[hlo], %[prod]\n\t"
        "movq   %[z], %[m1]\n\t"
        "subq   %[hhi], %[out]\n\t"
        "cmovcq %[eps], %[m1]\n\t"
        "subq   %[m1], %[out]\n\t"
        "movq   %[z], %[m2]\n\t"
        "addq   %[prod], %[out]\n\t"
        "cmovcq %[eps], %[m2]\n\t"
        "addq   %[m2], %[out]\n\t"
        : [out] "+&r" (out), [hhi] "=&r" (hhi), [hlo] "=&r" (hlo),
          [prod] "=&r" (prod), [m1] "=&r" (m1), [m2] "=&r" (m2)
        : [hi] "r" (hi), [eps] "r" (eps), [z] "r" (zero)
        : "cc"
    );
    return out;
}

static inline uint64_t plonky3_scalar_mul(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    return plonky3_scalar_red128_nc((uint64_t)p, (uint64_t)(p >> 64));
}

// --- Exact 4-wide AVX2 64x64 -> 128-bit unsigned product (carry-free 11-op schoolbook!) ---
static inline void avx2_mul64_128(__m256i a, __m256i b, __m256i *lo_out, __m256i *hi_out) {
    const __m256i MASK32 = _mm256_set1_epi64x((long long)0xFFFFFFFFULL);
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i b_hi = _mm256_srli_epi64(b, 32);
    __m256i ll   = _mm256_mul_epu32(a, b);
    __m256i lh   = _mm256_mul_epu32(a, b_hi);
    __m256i hl   = _mm256_mul_epu32(a_hi, b);
    __m256i hh   = _mm256_mul_epu32(a_hi, b_hi);

    __m256i mid  = _mm256_add_epi64(_mm256_srli_epi64(ll, 32),
                   _mm256_add_epi64(_mm256_and_si256(lh, MASK32),
                                    _mm256_and_si256(hl, MASK32)));
    *lo_out = _mm256_or_si256(_mm256_and_si256(ll, MASK32), _mm256_slli_epi64(mid, 32));
    *hi_out = _mm256_add_epi64(_mm256_add_epi64(hh, _mm256_srli_epi64(mid, 32)),
                               _mm256_add_epi64(_mm256_srli_epi64(lh, 32), _mm256_srli_epi64(hl, 32)));
}

// --- Plonky3 AVX2 baselines ---
static inline __m256i plonky3_avx2_red128_nc(__m256i lo, __m256i hi) {
    const __m256i EPS  = _mm256_set1_epi64x((long long)EPS_GL);
    const __m256i SIGN = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i hhi  = _mm256_srli_epi64(hi, 32);
    __m256i prod = _mm256_mul_epu32(hi, EPS);
    __m256i borrow = _mm256_cmpgt_epi64(_mm256_xor_si256(hhi, SIGN), _mm256_xor_si256(lo, SIGN));
    __m256i t0   = _mm256_sub_epi64(_mm256_sub_epi64(lo, hhi), _mm256_and_si256(borrow, EPS));
    __m256i res  = _mm256_add_epi64(t0, prod);
    __m256i carry = _mm256_cmpgt_epi64(_mm256_xor_si256(t0, SIGN), _mm256_xor_si256(res, SIGN));
    return _mm256_add_epi64(res, _mm256_and_si256(carry, EPS));
}

static inline __m256i plonky3_avx2_red128_canon(__m256i lo, __m256i hi) {
    const __m256i P    = _mm256_set1_epi64x((long long)P_GL);
    const __m256i PM1S = _mm256_set1_epi64x((long long)((P_GL - 1) ^ 0x8000000000000000ULL));
    const __m256i SIGN = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i res = plonky3_avx2_red128_nc(lo, hi);
    __m256i ge  = _mm256_cmpgt_epi64(_mm256_xor_si256(res, SIGN), PM1S);
    return _mm256_sub_epi64(res, _mm256_and_si256(ge, P));
}

static inline __m256i avx2_gl_add_nc(__m256i a, __m256i b) {
    const __m256i EPS  = _mm256_set1_epi64x((long long)EPS_GL);
    const __m256i SIGN = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i s = _mm256_add_epi64(a, b);
    __m256i c = _mm256_cmpgt_epi64(_mm256_xor_si256(a, SIGN), _mm256_xor_si256(s, SIGN));
    __m256i r = _mm256_add_epi64(s, _mm256_and_si256(c, EPS));
    __m256i c2 = _mm256_cmpgt_epi64(_mm256_xor_si256(s, SIGN), _mm256_xor_si256(r, SIGN));
    return _mm256_add_epi64(r, _mm256_and_si256(c2, EPS));
}

static inline __m256i avx2_gl_sub_nc(__m256i a, __m256i b) {
    const __m256i EPS  = _mm256_set1_epi64x((long long)EPS_GL);
    const __m256i SIGN = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i d = _mm256_sub_epi64(a, b);
    __m256i br = _mm256_cmpgt_epi64(_mm256_xor_si256(b, SIGN), _mm256_xor_si256(a, SIGN));
    __m256i r = _mm256_sub_epi64(d, _mm256_and_si256(br, EPS));
    __m256i br2 = _mm256_cmpgt_epi64(_mm256_xor_si256(r, SIGN), _mm256_xor_si256(d, SIGN));
    return _mm256_sub_epi64(r, _mm256_and_si256(br2, EPS));
}

// --- Full In-Place Cooley-Tukey Radix-2 NTT (Vectorized for half >= 4!) ---
#define DEFINE_SCALAR_NTT(FN_NAME, MUL_FN) \
__attribute__((noinline)) \
static void FN_NAME(uint64_t *a, const uint64_t *tw, int N) { \
    for (int len = 2; len <= N; len <<= 1) { \
        int half = len >> 1; \
        int step = N / len; \
        for (int i = 0; i < N; i += len) { \
            for (int j = 0; j < half; j++) { \
                uint64_t u = a[i + j]; \
                uint64_t v = MUL_FN(a[i + j + half], tw[j * step]); \
                a[i + j]        = gl_add_s(canon(u), canon(v)); \
                a[i + j + half] = gl_sub_s(u, v); \
            } \
        } \
    } \
}

DEFINE_SCALAR_NTT(ntt_scalar_plonky3, plonky3_scalar_mul)
DEFINE_SCALAR_NTT(ntt_scalar_axiom,   axiom_goldilocks_mul_nc)

#define DEFINE_AVX2_NTT(FN_NAME, RED_FN, ADD_FN) \
__attribute__((noinline)) \
static void FN_NAME(uint64_t *a, const uint64_t *tw_packed, int N) { \
    /* Stages len=2, 4 handled scalar; stages len=8..N run 100% 4-wide AVX2! */ \
    for (int i = 0; i < N; i += 2) { \
        uint64_t u = a[i], v = a[i+1]; \
        a[i] = gl_add_s(canon(u), canon(v)); a[i+1] = gl_sub_s(u, v); \
    } \
    const uint64_t w4 = tw_packed[1]; \
    for (int i = 0; i < N; i += 4) { \
        uint64_t u0=a[i], v0=a[i+2], u1=a[i+1], v1=axiom_goldilocks_mul_nc(a[i+3], w4); \
        a[i]=gl_add_s(canon(u0),canon(v0)); a[i+2]=gl_sub_s(u0,v0); \
        a[i+1]=gl_add_s(canon(u1),canon(v1)); a[i+3]=gl_sub_s(u1,v1); \
    } \
    int tw_off = 2; \
    for (int len = 8; len <= N; len <<= 1) { \
        int half = len >> 1; \
        const uint64_t *tw_stage = tw_packed + tw_off; \
        for (int i = 0; i < N; i += len) { \
            for (int j = 0; j < half; j += 4) { \
                __m256i vu = _mm256_loadu_si256((const __m256i *)(a + i + j)); \
                __m256i vv = _mm256_loadu_si256((const __m256i *)(a + i + j + half)); \
                __m256i vw = _mm256_loadu_si256((const __m256i *)(tw_stage + j)); \
                __m256i lo, hi; \
                avx2_mul64_128(vv, vw, &lo, &hi); \
                __m256i prod = RED_FN(lo, hi); \
                _mm256_storeu_si256((__m256i *)(a + i + j),        ADD_FN(vu, prod)); \
                _mm256_storeu_si256((__m256i *)(a + i + j + half), avx2_gl_sub_nc(vu, prod)); \
            } \
        } \
        tw_off += half; \
    } \
}

DEFINE_AVX2_NTT(ntt_avx2_plonky3_nc,    plonky3_avx2_red128_nc,        avx2_gl_add_nc)
DEFINE_AVX2_NTT(ntt_avx2_axiom_nc,      axiom_avx2_goldilocks_red128_nc, avx2_gl_add_nc)
DEFINE_AVX2_NTT(ntt_avx2_plonky3_canon, plonky3_avx2_red128_canon,     avx2_gl_add_nc)
DEFINE_AVX2_NTT(ntt_avx2_axiom_canon,   axiom_avx2_goldilocks_red128_canon, avx2_gl_add_nc)

// Also benchmark pure batched array-throughput of 65,536 vector muls (isolates mul throughput!)
#define DEFINE_BATCH_MUL(FN_NAME, RED_FN) \
__attribute__((noinline)) \
static void FN_NAME(uint64_t *dst, const uint64_t *a, const uint64_t *b, int N) { \
    for (int i = 0; i < N; i += 4) { \
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i)); \
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i)); \
        __m256i lo, hi; \
        avx2_mul64_128(va, vb, &lo, &hi); \
        _mm256_storeu_si256((__m256i *)(dst + i), RED_FN(lo, hi)); \
    } \
}

DEFINE_BATCH_MUL(batch_mul_plonky3_nc,    plonky3_avx2_red128_nc)
DEFINE_BATCH_MUL(batch_mul_axiom_nc,      axiom_avx2_goldilocks_red128_nc)
DEFINE_BATCH_MUL(batch_mul_plonky3_canon, plonky3_avx2_red128_canon)
DEFINE_BATCH_MUL(batch_mul_axiom_canon,   axiom_avx2_goldilocks_red128_canon)

static uint64_t gl_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    while (exp) {
        if (exp & 1) res = canon(axiom_goldilocks_mul_nc(res, base));
        base = canon(axiom_goldilocks_mul_nc(base, base));
        exp >>= 1;
    }
    return res;
}

static double now_sec(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}

int main(void) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    const int N = 65536; // 2^16 Goldilocks NTT (524,288 butterflies!)
    uint64_t *orig = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *b_in = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *buf  = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *ref  = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *tw   = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *tw_p = (uint64_t *)malloc(2 * N * sizeof(uint64_t));

    // Exact primitive 2^16-th root of unity mod Goldilocks P
    uint64_t w32 = 0x185629dcda58878cULL; // primitive 2^32-th root
    uint64_t wN  = gl_pow(w32, 1ULL << 16);
    tw[0] = 1;
    for (int i = 1; i < N; i++) tw[i] = canon(axiom_goldilocks_mul_nc(tw[i - 1], wN));

    // Pre-pack twiddles per stage for zero-stride AVX2 loads
    tw_p[0] = 1;
    tw_p[1] = tw[N / 4];
    int off = 2;
    for (int len = 8; len <= N; len <<= 1) {
        int half = len >> 1, step = N / len;
        for (int j = 0; j < half; j++) tw_p[off++] = tw[j * step];
    }

    uint64_t rng = 0x20261224ABCDEF01ULL;
    for (int i = 0; i < N; i++) {
        rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; orig[i] = (rng * 0x2545F4914F6CDD1DULL) % P_GL;
        rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; b_in[i] = (rng * 0x2545F4914F6CDD1DULL) % P_GL;
    }

    // --- 1. Exact End-to-End 65,536-Element NTT Verification across ALL 6 engines ---
    memcpy(ref, orig, N * 8); ntt_scalar_plonky3(ref, tw, N);
    for (int i = 0; i < N; i++) ref[i] = canon(ref[i]);

    #define VERIFY_NTT(LABEL, CALL) do { \
        memcpy(buf, orig, N * 8); CALL; \
        for (int i = 0; i < N; i++) { \
            if (canon(buf[i]) != ref[i]) { printf("NTT MISMATCH in %s at %d!\n", LABEL, i); return 1; } \
        } \
    } while (0)

    VERIFY_NTT("scalar_axiom",       ntt_scalar_axiom(buf, tw, N));
    VERIFY_NTT("avx2_plonky3_nc",    ntt_avx2_plonky3_nc(buf, tw_p, N));
    VERIFY_NTT("avx2_axiom_nc",      ntt_avx2_axiom_nc(buf, tw_p, N));
    VERIFY_NTT("avx2_plonky3_canon", ntt_avx2_plonky3_canon(buf, tw_p, N));
    VERIFY_NTT("avx2_axiom_canon",   ntt_avx2_axiom_canon(buf, tw_p, N));
    printf("E2E VERIFY: All 65,536 NTT outputs BIT-EXACT across all 6 implementations!\n\n");

    // --- 2. Benchmark Real 65,536-Element End-to-End NTT (1-thread throughput) ---
    const int REPS_NTT = 40;
    #define BENCH_NTT(NAME, CALL) do { \
        double best = 1e9; \
        for (int tr = 0; tr < 3; tr++) { \
            double t0 = now_sec(); \
            for (int r = 0; r < REPS_NTT; r++) { memcpy(buf, orig, N * 8); CALL; } \
            double dt = (now_sec() - t0) / REPS_NTT; \
            if (dt < best) best = dt; \
        } \
        printf("  %-28s : %6.3f ms/NTT  (%.2f M butterflies/sec)\n", NAME, best * 1e3, (N * 8.0) / best / 1e6); \
    } while (0)

    printf("1. REAL END-TO-END 65,536-ELEMENT GOLDILOCKS NTT (16 stages, 524,288 butterflies):\n");
    BENCH_NTT("Scalar Plonky3 CMOV",        ntt_scalar_plonky3(buf, tw, N));
    BENCH_NTT("Scalar AXIOM 10-op NC",      ntt_scalar_axiom(buf, tw, N));
    BENCH_NTT("AVX2 Plonky3 Prod NC",       ntt_avx2_plonky3_nc(buf, tw_p, N));
    BENCH_NTT("AVX2 AXIOM VPBLEND(EPS) NC", ntt_avx2_axiom_nc(buf, tw_p, N));
    BENCH_NTT("AVX2 Plonky3 Canonical",     ntt_avx2_plonky3_canon(buf, tw_p, N));
    BENCH_NTT("AVX2 AXIOM Shifted-Torus C", ntt_avx2_axiom_canon(buf, tw_p, N));

    // --- 3. Benchmark Pure Array-Throughput 65,536-Element Vector Mul (L2-resident!) ---
    const int REPS_MUL = 400;
    #define BENCH_BMUL(NAME, FN) do { \
        double best = 1e9; \
        for (int tr = 0; tr < 5; tr++) { \
            double t0 = now_sec(); \
            for (int r = 0; r < REPS_MUL; r++) FN(buf, orig, b_in, N); \
            double dt = (now_sec() - t0) / REPS_MUL; \
            if (dt < best) best = dt; \
        } \
        printf("  %-28s : %6.4f ms  (%6.1f M muls/sec)\n", NAME, best * 1e3, N / best / 1e6); \
    } while (0)

    printf("\n2. REAL ARRAY-THROUGHPUT 65,536-ELEMENT 4-WIDE AVX2 GOLDILOCKS MUL (1 core):\n");
    BENCH_BMUL("AVX2 Plonky3 Prod NC",       batch_mul_plonky3_nc);
    BENCH_BMUL("AVX2 AXIOM VPBLEND(EPS) NC", batch_mul_axiom_nc);
    BENCH_BMUL("AVX2 Plonky3 Canonical",     batch_mul_plonky3_canon);
    BENCH_BMUL("AVX2 AXIOM Shifted-Torus C", batch_mul_axiom_canon);

    free(orig); free(b_in); free(buf); free(ref); free(tw); free(tw_p);
    return 0;
}
