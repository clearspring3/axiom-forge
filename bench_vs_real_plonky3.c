// ============================================================================
// Brutally Honest Head-to-Head Benchmark Against ACTUAL 2026 Plonky3/Plonky3!
// Exact line-for-line translation of:
//   - Plonky3/goldilocks/src/goldilocks.rs (`reduce128` with branch + sbb r32,r32)
//   - Plonky3/goldilocks/src/x86_64_avx2/packing.rs (`reduce128` with vpcmpgtd + vpsrlq)
// vs. AXIOM-FORGE's Z3-Proven Theorems (including our upgraded zero-MUL, zero-MOVI,
//     zero-branch `sbb r32, r32` lo-independent scalar theorem!).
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

// --- 1. ACTUAL 2026 Plonky3 scalar reduce128 (goldilocks.rs lines 872-914) ---
static inline uint64_t real_plonky3_scalar_red128(uint64_t x_lo, uint64_t x_hi) {
    uint64_t x_hi_hi = x_hi >> 32;
    uint64_t x_hi_lo = x_hi & EPS_GL;
    uint64_t t0 = x_lo - x_hi_hi;
    if (__builtin_expect(x_lo < x_hi_hi, 0)) {
        t0 -= EPS_GL;
    }
    uint64_t t1 = x_hi_lo * EPS_GL;
    uint64_t res = t0, adj = t1;
    __asm__ (
        "addq %1, %0\n\t"
        "sbbl %k1, %k1\n\t"   // Plonky3's exact `sbb {1:e}, {1:e}` 32-bit zero-ext trick!
        : "+&r" (res), "+&r" (adj)
        :
        : "cc"
    );
    return res + adj;
}

// --- 2. AXIOM-FORGE Upgraded Scalar: Gen-2 lo-independent + sbb32 (0 branches, 0 MUL, 0 MOVI, 0 CMOV!) ---
static inline uint64_t axiom_scalar_sbb32_red128(uint64_t lo, uint64_t hi) {
    uint64_t out = lo;
    uint64_t hhi, sh, hlo, tmp;
    __asm__ (
        "movq   %[hi], %[hhi]\n\t"
        "shrq   $32, %[hhi]\n\t"          // hi_hi
        "movq   %[hi], %[sh]\n\t"
        "shlq   $32, %[sh]\n\t"           // hi_lo << 32
        "movl   %k[hi], %k[hlo]\n\t"      // hi_lo (zero-ext)
        "subq   %[hhi], %[sh]\n\t"        // (hi_lo<<32) - hi_hi (CF1 = hi_lo==0 && hi_hi>0)
        "sbbl   %k[tmp], %k[tmp]\n\t"     // tmp = CF1 ? 0xFFFFFFFF : 0  (NO MOVI, NO CMOV!)
        "orq    %[tmp], %[hlo]\n\t"       // hlo = CF1 ? eps : hi_lo
        "addq   %[sh], %[out]\n\t"        // out = lo + sh (CF2 = carry!)  <-- FIRST touch of lo!
        "sbbl   %k[tmp], %k[tmp]\n\t"     // tmp = CF2 ? 0xFFFFFFFF : 0  (NO MOVI, NO CMOV!)
        "subq   %[hlo], %[out]\n\t"       // out -= hlo
        "addq   %[tmp], %[out]\n\t"       // out += (CF2 ? eps : 0)
        : [out] "+&r" (out), [hhi] "=&r" (hhi), [sh] "=&r" (sh),
          [hlo] "=&r" (hlo), [tmp] "=&r" (tmp)
        : [hi] "r" (hi)
        : "cc"
    );
    return out;
}

// --- 3. ACTUAL 2026 Plonky3 AVX2 reduce128 (x86_64_avx2/packing.rs lines 740-770) ---
static inline __m256i real_plonky3_avx2_red128(__m256i lo0, __m256i hi0) {
    const __m256i SIGN = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i EPS  = _mm256_set1_epi64x((long long)EPS_GL);
    __m256i lo0_s  = _mm256_xor_si256(lo0, SIGN);
    __m256i hi_hi0 = _mm256_srli_epi64(hi0, 32);
    // sub_small_64s_64_s
    __m256i r1_s   = _mm256_sub_epi64(lo0_s, hi_hi0);
    __m256i m1     = _mm256_cmpgt_epi32(r1_s, lo0_s);
    __m256i lo1_s  = _mm256_sub_epi64(r1_s, _mm256_srli_epi64(m1, 32));
    // mul + add_small_64s_64_s
    __m256i t1     = _mm256_mul_epu32(hi0, EPS);
    __m256i r2_s   = _mm256_add_epi64(lo1_s, t1);
    __m256i m2     = _mm256_cmpgt_epi32(lo1_s, r2_s);
    __m256i lo2_s  = _mm256_add_epi64(r2_s, _mm256_srli_epi64(m2, 32));
    return _mm256_xor_si256(lo2_s, SIGN);
}

// --- 4. AXIOM AVX2 Upgraded: Combine our VPBLEND(EPS) + Plonky3's 32-bit vpcmpgtd + vpsrlq?! ---
// Wait: can we test our existing axiom_avx2_goldilocks_red128_nc AND axiom_avx2_goldilocks_red128_canon
// directly against real_plonky3_avx2_red128!

// Exact Plonky3 mul64_64 (from packing.rs lines 464-500!)
static inline void p3_mul64_64(__m256i x, __m256i y, __m256i *lo_out, __m256i *hi_out) {
    const __m256i EPS = _mm256_set1_epi64x((long long)EPS_GL);
    __m256i x_hi   = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)));
    __m256i y_hi   = _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(y)));
    __m256i mul_ll = _mm256_mul_epu32(x, y);
    __m256i mul_lh = _mm256_mul_epu32(x, y_hi);
    __m256i mul_hl = _mm256_mul_epu32(x_hi, y);
    __m256i mul_hh = _mm256_mul_epu32(x_hi, y_hi);
    __m256i t0     = _mm256_add_epi64(mul_hl, _mm256_srli_epi64(mul_ll, 32));
    __m256i t1     = _mm256_add_epi64(mul_lh, _mm256_and_si256(t0, EPS));
    __m256i t2     = _mm256_add_epi64(mul_hh, _mm256_srli_epi64(t0, 32));
    *hi_out        = _mm256_add_epi64(t2, _mm256_srli_epi64(t1, 32));
    __m256i t1_lo  = _mm256_castps_si256(_mm256_moveldup_ps(_mm256_castsi256_ps(t1)));
    *lo_out        = _mm256_blend_epi32(mul_ll, t1_lo, 0xaa);
}

static inline __m256i p3_avx2_mul(__m256i a, __m256i b) {
    __m256i lo, hi; p3_mul64_64(a, b, &lo, &hi);
    return real_plonky3_avx2_red128(lo, hi);
}
static inline __m256i axiom_avx2_mul(__m256i a, __m256i b) {
    __m256i lo, hi; p3_mul64_64(a, b, &lo, &hi);
    return axiom_avx2_goldilocks_red128_nc(lo, hi);
}
static inline __m256i p3_avx2_sbox7(__m256i x) {
    __m256i x2 = p3_avx2_mul(x, x);
    __m256i x3 = p3_avx2_mul(x2, x);
    __m256i x4 = p3_avx2_mul(x2, x2);
    return p3_avx2_mul(x3, x4);
}
static inline __m256i axiom_avx2_sbox7(__m256i x) {
    __m256i x2 = axiom_avx2_mul(x, x);
    __m256i x3 = axiom_avx2_mul(x2, x);
    __m256i x4 = axiom_avx2_mul(x2, x2);
    return axiom_avx2_mul(x3, x4);
}

__attribute__((noinline))
static void batch_p3_mul(uint64_t *dst, const uint64_t *a, const uint64_t *b, int n) {
    for (int i = 0; i < n; i += 4)
        _mm256_storeu_si256((__m256i *)(dst + i),
            p3_avx2_mul(_mm256_loadu_si256((const __m256i *)(a + i)),
                        _mm256_loadu_si256((const __m256i *)(b + i))));
}
__attribute__((noinline))
static void batch_ax_mul(uint64_t *dst, const uint64_t *a, const uint64_t *b, int n) {
    for (int i = 0; i < n; i += 4)
        _mm256_storeu_si256((__m256i *)(dst + i),
            axiom_avx2_mul(_mm256_loadu_si256((const __m256i *)(a + i)),
                           _mm256_loadu_si256((const __m256i *)(b + i))));
}

static double now_s(void) {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}

static inline uint64_t mul_real_p3_s(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    return real_plonky3_scalar_red128((uint64_t)p, (uint64_t)(p >> 64));
}
static inline uint64_t mul_axiom_sbb32_s(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    return axiom_scalar_sbb32_red128((uint64_t)p, (uint64_t)(p >> 64));
}

int main(void) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    // Cross-verify 2,000,000 random 128-bit pairs
    uint64_t rng = 0x20261224FACEB00CULL;
    for (int i = 0; i < 500000; i++) {
        uint64_t lo[4], hi[4];
        for (int k = 0; k < 4; k++) {
            rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; lo[k] = rng * 0x2545F4914F6CDD1DULL;
            rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; hi[k] = rng * 0x2545F4914F6CDD1DULL;
            if (canon(real_plonky3_scalar_red128(lo[k], hi[k])) != canon(axiom_scalar_sbb32_red128(lo[k], hi[k]))) {
                printf("FAIL scalar!\n"); return 1;
            }
        }
        __m256i vlo = _mm256_loadu_si256((const __m256i *)lo);
        __m256i vhi = _mm256_loadu_si256((const __m256i *)hi);
        uint64_t r1[4], r2[4];
        _mm256_storeu_si256((__m256i *)r1, real_plonky3_avx2_red128(vlo, vhi));
        _mm256_storeu_si256((__m256i *)r2, axiom_avx2_goldilocks_red128_nc(vlo, vhi));
        for (int k = 0; k < 4; k++) {
            if (canon(r1[k]) != canon(r2[k])) { printf("FAIL avx2!\n"); return 1; }
        }
    }
    printf("VERIFIED: 2,000,000 random 128-bit pairs exact match vs ACTUAL 2026 Plonky3!\n\n");

    const int N = 25000000;
    unsigned int aux;

    // 1. Scalar latency race: REAL Plonky3 vs AXIOM sbb32
    double bp_r = 1e9, ba_r = 1e9, bp_m = 1e9, ba_m = 1e9;
    uint64_t s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    for (int tr = 0; tr < 5; tr++) {
        uint64_t a = 0x123456789ABCDEF1ULL, b = 0x9E3779B97F4A7C15ULL;
        uint64_t t0 = __rdtscp(&aux);
        for (int i = 0; i < N; i++) a = real_plonky3_scalar_red128(a, a ^ b);
        uint64_t t1 = __rdtscp(&aux); s1 ^= canon(a);
        double c = (double)(t1 - t0) / N; if (c < bp_r) bp_r = c;

        a = 0x123456789ABCDEF1ULL;
        t0 = __rdtscp(&aux);
        for (int i = 0; i < N; i++) a = axiom_scalar_sbb32_red128(a, a ^ b);
        t1 = __rdtscp(&aux); s2 ^= canon(a);
        c = (double)(t1 - t0) / N; if (c < ba_r) ba_r = c;

        a = 0x123456789ABCDEF1ULL;
        t0 = __rdtscp(&aux);
        for (int i = 0; i < N; i++) a = mul_real_p3_s(a, b);
        t1 = __rdtscp(&aux); s3 ^= canon(a);
        c = (double)(t1 - t0) / N; if (c < bp_m) bp_m = c;

        a = 0x123456789ABCDEF1ULL;
        t0 = __rdtscp(&aux);
        for (int i = 0; i < N; i++) a = mul_axiom_sbb32_s(a, b);
        t1 = __rdtscp(&aux); s4 ^= canon(a);
        c = (double)(t1 - t0) / N; if (c < ba_m) ba_m = c;
    }
    printf("1. SCALAR vs ACTUAL 2026 PLONKY3 (goldilocks.rs, dependent latency):\n");
    printf("   reduce128: Real Plonky3 = %5.2f cyc | AXIOM sbb32 = %5.2f cyc | Speedup = %5.2fx | exact=%s\n",
           bp_r, ba_r, bp_r / ba_r, (s1 == s2 ? "YES" : "NO"));
    printf("   full mul : Real Plonky3 = %5.2f cyc | AXIOM sbb32 = %5.2f cyc | Speedup = %5.2fx | exact=%s\n\n",
           bp_m, ba_m, bp_m / ba_m, (s3 == s4 ? "YES" : "NO"));

    // 2. AVX2 latency race: REAL Plonky3 (`vpcmpgtd` + `vpsrlq`) vs AXIOM `VPBLEND(EPS)`
    double vp = 1e9, va = 1e9, vc = 1e9;
    __m256i vhi = _mm256_set_epi64x(0xFEDCBA9876543210ULL, 0x0123456789ABCDEFULL,
                                    0xCAFEBABEDEADBEEFULL, 0xFFFFFFFF00000000ULL);
    uint64_t o1[4], o2[4], o3[4];
    const int NV = 15000000;
    for (int tr = 0; tr < 5; tr++) {
        __m256i x = _mm256_set_epi64x(1, 2, 3, 4);
        uint64_t t0 = __rdtscp(&aux);
        for (int i = 0; i < NV; i++) x = real_plonky3_avx2_red128(x, _mm256_xor_si256(x, vhi));
        uint64_t t1 = __rdtscp(&aux); _mm256_storeu_si256((__m256i *)o1, x);
        double c = (double)(t1 - t0) / NV; if (c < vp) vp = c;

        x = _mm256_set_epi64x(1, 2, 3, 4);
        t0 = __rdtscp(&aux);
        for (int i = 0; i < NV; i++) x = axiom_avx2_goldilocks_red128_nc(x, _mm256_xor_si256(x, vhi));
        t1 = __rdtscp(&aux); _mm256_storeu_si256((__m256i *)o2, x);
        c = (double)(t1 - t0) / NV; if (c < va) va = c;

        x = _mm256_set_epi64x(1, 2, 3, 4);
        t0 = __rdtscp(&aux);
        for (int i = 0; i < NV; i++) x = axiom_avx2_goldilocks_red128_canon(x, _mm256_xor_si256(x, vhi));
        t1 = __rdtscp(&aux); _mm256_storeu_si256((__m256i *)o3, x);
        c = (double)(t1 - t0) / NV; if (c < vc) vc = c;
    }
    int ok = 1; for (int k = 0; k < 4; k++) if (canon(o1[k]) != canon(o2[k]) || canon(o1[k]) != o3[k]) ok = 0;
    printf("2. AVX2 4-WIDE vs ACTUAL 2026 PLONKY3 (x86_64_avx2/packing.rs, dependent latency):\n");
    printf("   Real Plonky3 AVX2 NC   : %5.2f cyc (%.2f/el)\n", vp, vp/4.0);
    printf("   AXIOM VPBLEND(EPS) NC  : %5.2f cyc (%.2f/el) | Speedup = %5.2fx | exact=%s\n", va, va/4.0, vp/va, ok?"YES":"NO");
    printf("   AXIOM Shifted-Torus C  : %5.2f cyc (%.2f/el) | vs Real P3 NC = %5.2fx\n\n", vc, vc/4.0, vp/vc);

    // 3. Poseidon2 S-box (x^7) 4-wide AVX2 race (the #1 latency kernel in STARK proving!)
    const int NS = 5000000;
    double sp3 = 1e9, sax = 1e9;
    for (int tr = 0; tr < 5; tr++) {
        __m256i x = _mm256_set_epi64x(7, 11, 13, 17);
        uint64_t t0 = __rdtscp(&aux);
        for (int i = 0; i < NS; i++) x = p3_avx2_sbox7(x);
        uint64_t t1 = __rdtscp(&aux); _mm256_storeu_si256((__m256i *)o1, x);
        double c = (double)(t1 - t0) / NS; if (c < sp3) sp3 = c;

        x = _mm256_set_epi64x(7, 11, 13, 17);
        t0 = __rdtscp(&aux);
        for (int i = 0; i < NS; i++) x = axiom_avx2_sbox7(x);
        t1 = __rdtscp(&aux); _mm256_storeu_si256((__m256i *)o2, x);
        c = (double)(t1 - t0) / NS; if (c < sax) sax = c;
    }
    int ok_s = 1; for (int k = 0; k < 4; k++) if (canon(o1[k]) != canon(o2[k])) ok_s = 0;
    printf("3. POSEIDON2 S-BOX (x^7) 4-WIDE AVX2 vs ACTUAL 2026 PLONKY3:\n");
    printf("   Real Plonky3 AVX2 x^7  : %5.2f cyc | AXIOM AVX2 x^7 : %5.2f cyc | Speedup = %5.2fx | exact=%s\n\n",
           sp3, sax, sp3 / sax, ok_s ? "YES" : "NO");

    // 4. Batched 65,536-elem 4-wide AVX2 mul throughput vs ACTUAL 2026 Plonky3!
    const int NB = 65536, RM = 400;
    uint64_t *aa = (uint64_t *)malloc(NB * 8), *bb = (uint64_t *)malloc(NB * 8), *cc = (uint64_t *)malloc(NB * 8);
    for (int i = 0; i < NB; i++) { aa[i] = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 1; bb[i] = (uint64_t)i * 0xBF58476D1CE4E5B9ULL + 3; }
    double bp3_t = 1e9, bax_t = 1e9;
    for (int tr = 0; tr < 5; tr++) {
        double t0 = now_s(); for (int r = 0; r < RM; r++) batch_p3_mul(cc, aa, bb, NB); double d1 = (now_s() - t0) / RM;
        if (d1 < bp3_t) bp3_t = d1;
        t0 = now_s(); for (int r = 0; r < RM; r++) batch_ax_mul(cc, aa, bb, NB); double d2 = (now_s() - t0) / RM;
        if (d2 < bax_t) bax_t = d2;
    }
    printf("4. BATCHED 65K 4-WIDE AVX2 MUL THROUGHPUT vs ACTUAL 2026 PLONKY3:\n");
    printf("   Real Plonky3 AVX2 mul  : %6.4f ms (%.1f M/s) | AXIOM AVX2 mul : %6.4f ms (%.1f M/s) | Speedup = %.2fx\n",
           bp3_t*1e3, NB/bp3_t/1e6, bax_t*1e3, NB/bax_t/1e6, bp3_t/bax_t);
    free(aa); free(bb); free(cc);
    return 0;
}
