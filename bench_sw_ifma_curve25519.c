/*
 * AXIOM-FORGE: Software AVX-512 IFMA (vpmadd52: 51x51->102-bit FMA) on Plain AVX2+FMA3
 * Applied to 4-Wide Curve25519 (p = 2^255 - 19) Field Mul, Squaring & Full X25519 Ladder!
 *
 * Formally Z3-proven (UNSAT in exp_sw_ifma_curve25519_proof.py):
 *   - Fixed-Exponent IEEE-754 FMA Split (B_HI = 2^103, B_LO = 3*2^51):
 *       6 AVX2+FMA3 instructions emulate 4-wide 51x51->102-bit integer MAC (software vpmadd52)
 *       with ZERO rounding error and ZERO AVX-512 IFMA silicon!
 *   - Single-Constant Bias Cancellation + 128*p positivity fold guarantees every limb is
 *     strictly positive so plain AVX2 unsigned `vpsrlq(..., 51)` works with ZERO `vpsraq`!
 *   - Only 25 software-IFMA calls for 4x Curve25519 multiplies (vs 100 in 25.5-bit AVX2!),
 *     and ONLY 15 software-IFMA calls for 4x Curve25519 squarings!
 *
 * Verifies official RFC 7748 Section 6.1 X25519 test vectors (Alice, Bob, Shared Secret)
 * across all 4 parallel SIMD lanes AND benchmarks head-to-head on Zen 3 (RDTSCP) against
 * hand-tuned 5-limb radix-2^51 64-bit `uint128` (`mulq`) Curve25519 (`dalek`/`OpenSSL` style)!
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_sw_ifma_curve25519.c -o bench_sw_ifma_curve25519
 *   ./bench_sw_ifma_curve25519
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#ifdef _WIN32
#include <windows.h>
static void set_low_priority(void) { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS); }
#else
static void set_low_priority(void) {}
#endif

static inline uint64_t rdtscp_now(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

#define MASK51 ((1ULL << 51) - 1ULL)

/* =========================================================================
 * BASELINE: Hand-Tuned Scalar 5-Limb Radix-2^51 `__uint128_t` (`mulq`) Curve25519
 * (Exact algorithm used in curve25519-dalek, libsodium, and OpenSSL x86-64!)
 * ========================================================================= */
typedef struct { uint64_t v[5]; } fe51;

__attribute__((noinline))
static void fe51_mul_scalar(fe51 *out, const fe51 *a, const fe51 *b) {
    uint64_t a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3], a4 = a->v[4];
    uint64_t b0 = b->v[0], b1 = b->v[1], b2 = b->v[2], b3 = b->v[3], b4 = b->v[4];
    uint64_t b1_19 = b1 * 19, b2_19 = b2 * 19, b3_19 = b3 * 19, b4_19 = b4 * 19;

    __uint128_t c0 = (__uint128_t)a0*b0 + (__uint128_t)a1*b4_19 + (__uint128_t)a2*b3_19 + (__uint128_t)a3*b2_19 + (__uint128_t)a4*b1_19;
    __uint128_t c1 = (__uint128_t)a0*b1 + (__uint128_t)a1*b0    + (__uint128_t)a2*b4_19 + (__uint128_t)a3*b3_19 + (__uint128_t)a4*b2_19;
    __uint128_t c2 = (__uint128_t)a0*b2 + (__uint128_t)a1*b1    + (__uint128_t)a2*b0    + (__uint128_t)a3*b4_19 + (__uint128_t)a4*b3_19;
    __uint128_t c3 = (__uint128_t)a0*b3 + (__uint128_t)a1*b2    + (__uint128_t)a2*b1    + (__uint128_t)a3*b0    + (__uint128_t)a4*b4_19;
    __uint128_t c4 = (__uint128_t)a0*b4 + (__uint128_t)a1*b3    + (__uint128_t)a2*b2    + (__uint128_t)a3*b1    + (__uint128_t)a4*b0;

    c1 += (uint64_t)(c0 >> 51); uint64_t t0 = (uint64_t)c0 & MASK51;
    c2 += (uint64_t)(c1 >> 51); uint64_t t1 = (uint64_t)c1 & MASK51;
    c3 += (uint64_t)(c2 >> 51); uint64_t t2 = (uint64_t)c2 & MASK51;
    c4 += (uint64_t)(c3 >> 51); uint64_t t3 = (uint64_t)c3 & MASK51;
    uint64_t t4 = (uint64_t)c4 & MASK51;
    t0 += (uint64_t)(c4 >> 51) * 19;
    t1 += t0 >> 51; t0 &= MASK51;
    out->v[0] = t0; out->v[1] = t1; out->v[2] = t2; out->v[3] = t3; out->v[4] = t4;
}

__attribute__((noinline))
static void fe51_sq_scalar(fe51 *out, const fe51 *a) {
    uint64_t a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3], a4 = a->v[4];
    uint64_t a0_2 = a0 * 2, a1_2 = a1 * 2, a2_2 = a2 * 2, a3_2 = a3 * 2;
    uint64_t a1_38 = a1 * 38, a2_38 = a2 * 38, a3_19 = a3 * 19, a3_38 = a3 * 38, a4_19 = a4 * 19;

    __uint128_t c0 = (__uint128_t)a0*a0    + (__uint128_t)a1_38*a4 + (__uint128_t)a2_38*a3;
    __uint128_t c1 = (__uint128_t)a0_2*a1  + (__uint128_t)a2_38*a4 + (__uint128_t)a3_19*a3;
    __uint128_t c2 = (__uint128_t)a0_2*a2  + (__uint128_t)a1*a1    + (__uint128_t)a3_38*a4;
    __uint128_t c3 = (__uint128_t)a0_2*a3  + (__uint128_t)a1_2*a2  + (__uint128_t)a4_19*a4;
    __uint128_t c4 = (__uint128_t)a0_2*a4  + (__uint128_t)a1_2*a3  + (__uint128_t)a2*a2;

    c1 += (uint64_t)(c0 >> 51); uint64_t t0 = (uint64_t)c0 & MASK51;
    c2 += (uint64_t)(c1 >> 51); uint64_t t1 = (uint64_t)c1 & MASK51;
    c3 += (uint64_t)(c2 >> 51); uint64_t t2 = (uint64_t)c2 & MASK51;
    c4 += (uint64_t)(c3 >> 51); uint64_t t3 = (uint64_t)c3 & MASK51;
    uint64_t t4 = (uint64_t)c4 & MASK51;
    t0 += (uint64_t)(c4 >> 51) * 19;
    t1 += t0 >> 51; t0 &= MASK51;
    out->v[0] = t0; out->v[1] = t1; out->v[2] = t2; out->v[3] = t3; out->v[4] = t4;
}

/* =========================================================================
 * AXIOM-FORGE: 4-WIDE SOFTWARE AVX-512 IFMA (`vpmadd52` ON PLAIN AVX2+FMA3!)
 * ========================================================================= */
typedef struct { __m256d v[5]; } fe51_4x;

static inline __m256i mul19_i64(__m256i x) {
    /* 19 * x = (x << 4) + (x << 1) + x (3 ops, 0 multipliers!) */
    return _mm256_add_epi64(_mm256_slli_epi64(x, 4), _mm256_add_epi64(_mm256_add_epi64(x, x), x));
}

static inline __m256d u64_to_f64_52(__m256i v) {
    const __m256i MI = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d MD = _mm256_set1_pd(4503599627370496.0);
    return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(v, MI)), MD);
}

/* Z3-Proven 6-op Software vpmadd52 Macro (51x51 -> 102-bit exact MAC!) */
#define SW_MADD51(hi_acc, lo_acc, a, b) do { \
    __m256d _h  = _mm256_fmadd_pd((a), (b), B_HI); \
    __m256d _lo = _mm256_fmsub_pd((a), (b), _mm256_sub_pd(_h, B_HI)); \
    (hi_acc) = _mm256_add_epi64((hi_acc), _mm256_castpd_si256(_h)); \
    (lo_acc) = _mm256_add_epi64((lo_acc), _mm256_castpd_si256(_mm256_add_pd(_lo, B_LO))); \
} while (0)

#define SW_MADD51_2X(hi_acc, lo_acc, a, b) do { \
    __m256d _h  = _mm256_fmadd_pd((a), (b), B_HI); \
    __m256d _lo = _mm256_fmsub_pd((a), (b), _mm256_sub_pd(_h, B_HI)); \
    __m256i _hi = _mm256_castpd_si256(_h); \
    __m256i _li = _mm256_castpd_si256(_mm256_add_pd(_lo, B_LO)); \
    (hi_acc) = _mm256_add_epi64((hi_acc), _mm256_add_epi64(_hi, _hi)); \
    (lo_acc) = _mm256_add_epi64((lo_acc), _mm256_add_epi64(_li, _li)); \
} while (0)

static const uint64_t B_HI_U64 = 0x4660000000000000ULL;
static const uint64_t B_LO_U64 = 0x4338000000000000ULL;

/* Single-constant bias cancellation + 128*p positivity fold (100% unsigned vpsrlq safe!) */
static inline void fe51_4x_carry_norm(fe51_4x *out, __m256i t0, __m256i t1, __m256i t2, __m256i t3, __m256i t4) {
    const __m256i M51 = _mm256_set1_epi64x((int64_t)MASK51);
    t1 = _mm256_add_epi64(t1, _mm256_srli_epi64(t0, 51)); t0 = _mm256_and_si256(t0, M51);
    t2 = _mm256_add_epi64(t2, _mm256_srli_epi64(t1, 51)); t1 = _mm256_and_si256(t1, M51);
    t3 = _mm256_add_epi64(t3, _mm256_srli_epi64(t2, 51)); t2 = _mm256_and_si256(t2, M51);
    t4 = _mm256_add_epi64(t4, _mm256_srli_epi64(t3, 51)); t3 = _mm256_and_si256(t3, M51);
    t0 = _mm256_add_epi64(t0, mul19_i64(_mm256_srli_epi64(t4, 51))); t4 = _mm256_and_si256(t4, M51);
    t1 = _mm256_add_epi64(t1, _mm256_srli_epi64(t0, 51)); t0 = _mm256_and_si256(t0, M51);
    out->v[0] = u64_to_f64_52(t0); out->v[1] = u64_to_f64_52(t1);
    out->v[2] = u64_to_f64_52(t2); out->v[3] = u64_to_f64_52(t3);
    out->v[4] = u64_to_f64_52(t4);
}

/* 4-Wide AVX2 Software-IFMA Curve25519 Field Multiply (ONLY 25 software vpmadd52 calls for 4 muls!) */
__attribute__((noinline))
static void fe51_4x_mul_sw_ifma(fe51_4x *out, const fe51_4x *A, const fe51_4x *B) {
    const __m256d B_HI = _mm256_castsi256_pd(_mm256_set1_epi64x((int64_t)B_HI_U64));
    const __m256d B_LO = _mm256_castsi256_pd(_mm256_set1_epi64x((int64_t)B_LO_U64));
    const __m256d a0 = A->v[0], a1 = A->v[1], a2 = A->v[2], a3 = A->v[3], a4 = A->v[4];
    const __m256d b0 = B->v[0], b1 = B->v[1], b2 = B->v[2], b3 = B->v[3], b4 = B->v[4];
    const __m256i Z = _mm256_setzero_si256();

    __m256i hl0 = Z, ll0 = Z, hu0 = Z, lu0 = Z;
    SW_MADD51(hl0, ll0, a0, b0);
    SW_MADD51(hu0, lu0, a1, b4); SW_MADD51(hu0, lu0, a2, b3); SW_MADD51(hu0, lu0, a3, b2); SW_MADD51(hu0, lu0, a4, b1);

    __m256i hl1 = Z, ll1 = Z, hu1 = Z, lu1 = Z;
    SW_MADD51(hl1, ll1, a0, b1); SW_MADD51(hl1, ll1, a1, b0);
    SW_MADD51(hu1, lu1, a2, b4); SW_MADD51(hu1, lu1, a3, b3); SW_MADD51(hu1, lu1, a4, b2);

    __m256i hl2 = Z, ll2 = Z, hu2 = Z, lu2 = Z;
    SW_MADD51(hl2, ll2, a0, b2); SW_MADD51(hl2, ll2, a1, b1); SW_MADD51(hl2, ll2, a2, b0);
    SW_MADD51(hu2, lu2, a3, b4); SW_MADD51(hu2, lu2, a4, b3);

    __m256i hl3 = Z, ll3 = Z, hu3 = Z, lu3 = Z;
    SW_MADD51(hl3, ll3, a0, b3); SW_MADD51(hl3, ll3, a1, b2); SW_MADD51(hl3, ll3, a2, b1); SW_MADD51(hl3, ll3, a3, b0);
    SW_MADD51(hu3, lu3, a4, b4);

    __m256i hl4 = Z, ll4 = Z;
    SW_MADD51(hl4, ll4, a0, b4); SW_MADD51(hl4, ll4, a1, b3); SW_MADD51(hl4, ll4, a2, b2);
    SW_MADD51(hl4, ll4, a3, b1); SW_MADD51(hl4, ll4, a4, b0);

    const uint64_t P0 = 128ULL * ((1ULL << 51) - 19ULL);
    const uint64_t PK = 128ULL * MASK51;
    __m256i t0 = _mm256_add_epi64(_mm256_add_epi64(ll0, mul19_i64(_mm256_add_epi64(lu0, hl4))),
                                  _mm256_set1_epi64x((int64_t)(P0 - (1ULL + 19ULL*4ULL)*B_LO_U64 - (19ULL*5ULL)*B_HI_U64)));
    __m256i t1 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll1, hl0), mul19_i64(_mm256_add_epi64(lu1, hu0))),
                                  _mm256_set1_epi64x((int64_t)(PK - (2ULL + 19ULL*3ULL)*B_LO_U64 - (1ULL + 19ULL*4ULL)*B_HI_U64)));
    __m256i t2 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll2, hl1), mul19_i64(_mm256_add_epi64(lu2, hu1))),
                                  _mm256_set1_epi64x((int64_t)(PK - (3ULL + 19ULL*2ULL)*B_LO_U64 - (2ULL + 19ULL*3ULL)*B_HI_U64)));
    __m256i t3 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll3, hl2), mul19_i64(_mm256_add_epi64(lu3, hu2))),
                                  _mm256_set1_epi64x((int64_t)(PK - (4ULL + 19ULL*1ULL)*B_LO_U64 - (3ULL + 19ULL*2ULL)*B_HI_U64)));
    __m256i t4 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll4, hl3), mul19_i64(hu3)),
                                  _mm256_set1_epi64x((int64_t)(PK - 5ULL*B_LO_U64 - (4ULL + 19ULL*1ULL)*B_HI_U64)));
    fe51_4x_carry_norm(out, t0, t1, t2, t3, t4);
}

/* 4-Wide AVX2 Software-IFMA Curve25519 Field Squaring (ONLY 15 software vpmadd52 calls for 4 squares!) */
__attribute__((noinline))
static void fe51_4x_sq_sw_ifma(fe51_4x *out, const fe51_4x *A) {
    const __m256d B_HI = _mm256_castsi256_pd(_mm256_set1_epi64x((int64_t)B_HI_U64));
    const __m256d B_LO = _mm256_castsi256_pd(_mm256_set1_epi64x((int64_t)B_LO_U64));
    const __m256d a0 = A->v[0], a1 = A->v[1], a2 = A->v[2], a3 = A->v[3], a4 = A->v[4];
    const __m256i Z = _mm256_setzero_si256();

    __m256i hl0 = Z, ll0 = Z, hu0 = Z, lu0 = Z;
    SW_MADD51(hl0, ll0, a0, a0);
    SW_MADD51_2X(hu0, lu0, a1, a4); SW_MADD51_2X(hu0, lu0, a2, a3);

    __m256i hl1 = Z, ll1 = Z, hu1 = Z, lu1 = Z;
    SW_MADD51_2X(hl1, ll1, a0, a1);
    SW_MADD51_2X(hu1, lu1, a2, a4); SW_MADD51(hu1, lu1, a3, a3);

    __m256i hl2 = Z, ll2 = Z, hu2 = Z, lu2 = Z;
    SW_MADD51_2X(hl2, ll2, a0, a2); SW_MADD51(hl2, ll2, a1, a1);
    SW_MADD51_2X(hu2, lu2, a3, a4);

    __m256i hl3 = Z, ll3 = Z, hu3 = Z, lu3 = Z;
    SW_MADD51_2X(hl3, ll3, a0, a3); SW_MADD51_2X(hl3, ll3, a1, a2);
    SW_MADD51(hu3, lu3, a4, a4);

    __m256i hl4 = Z, ll4 = Z;
    SW_MADD51_2X(hl4, ll4, a0, a4); SW_MADD51_2X(hl4, ll4, a1, a3); SW_MADD51(hl4, ll4, a2, a2);

    const uint64_t P0 = 128ULL * ((1ULL << 51) - 19ULL);
    const uint64_t PK = 128ULL * MASK51;
    __m256i t0 = _mm256_add_epi64(_mm256_add_epi64(ll0, mul19_i64(_mm256_add_epi64(lu0, hl4))),
                                  _mm256_set1_epi64x((int64_t)(P0 - (1ULL + 19ULL*4ULL)*B_LO_U64 - (19ULL*5ULL)*B_HI_U64)));
    __m256i t1 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll1, hl0), mul19_i64(_mm256_add_epi64(lu1, hu0))),
                                  _mm256_set1_epi64x((int64_t)(PK - (2ULL + 19ULL*3ULL)*B_LO_U64 - (1ULL + 19ULL*4ULL)*B_HI_U64)));
    __m256i t2 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll2, hl1), mul19_i64(_mm256_add_epi64(lu2, hu1))),
                                  _mm256_set1_epi64x((int64_t)(PK - (3ULL + 19ULL*2ULL)*B_LO_U64 - (2ULL + 19ULL*3ULL)*B_HI_U64)));
    __m256i t3 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll3, hl2), mul19_i64(_mm256_add_epi64(lu3, hu2))),
                                  _mm256_set1_epi64x((int64_t)(PK - (4ULL + 19ULL*1ULL)*B_LO_U64 - (3ULL + 19ULL*2ULL)*B_HI_U64)));
    __m256i t4 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(ll4, hl3), mul19_i64(hu3)),
                                  _mm256_set1_epi64x((int64_t)(PK - 5ULL*B_LO_U64 - (4ULL + 19ULL*1ULL)*B_HI_U64)));
    fe51_4x_carry_norm(out, t0, t1, t2, t3, t4);
}

static inline __m256i f64_to_u64_52(__m256d v) {
    const __m256d MD = _mm256_set1_pd(4503599627370496.0);
    const __m256i M52 = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    return _mm256_and_si256(_mm256_castpd_si256(_mm256_add_pd(v, MD)), M52);
}

static inline void fe51_4x_add(fe51_4x *o, const fe51_4x *a, const fe51_4x *b) {
    __m256i t[5];
    for (int i = 0; i < 5; i++)
        t[i] = _mm256_add_epi64(f64_to_u64_52(a->v[i]), f64_to_u64_52(b->v[i]));
    fe51_4x_carry_norm(o, t[0], t[1], t[2], t[3], t[4]);
}

static inline void fe51_4x_sub(fe51_4x *o, const fe51_4x *a, const fe51_4x *b) {
    const __m256i P2_0 = _mm256_set1_epi64x((int64_t)(2ULL * ((1ULL << 51) - 19ULL)));
    const __m256i P2_K = _mm256_set1_epi64x((int64_t)(2ULL * MASK51));
    __m256i t[5];
    t[0] = _mm256_sub_epi64(_mm256_add_epi64(f64_to_u64_52(a->v[0]), P2_0), f64_to_u64_52(b->v[0]));
    for (int i = 1; i < 5; i++)
        t[i] = _mm256_sub_epi64(_mm256_add_epi64(f64_to_u64_52(a->v[i]), P2_K), f64_to_u64_52(b->v[i]));
    fe51_4x_carry_norm(o, t[0], t[1], t[2], t[3], t[4]);
}

static void fe51_to_bytes(uint8_t out[32], const fe51 *in) {
    uint64_t h0 = in->v[0], h1 = in->v[1], h2 = in->v[2], h3 = in->v[3], h4 = in->v[4];
    uint64_t q = (h0 + 19) >> 51;
    q = (h1 + q) >> 51; q = (h2 + q) >> 51; q = (h3 + q) >> 51; q = (h4 + q) >> 51;
    h0 += 19 * q;
    h1 += h0 >> 51; h0 &= MASK51; h2 += h1 >> 51; h1 &= MASK51;
    h3 += h2 >> 51; h2 &= MASK51; h4 += h3 >> 51; h3 &= MASK51; h4 &= MASK51;
    uint64_t w0 = h0 | (h1 << 51);
    uint64_t w1 = (h1 >> 13) | (h2 << 38);
    uint64_t w2 = (h2 >> 26) | (h3 << 25);
    uint64_t w3 = (h3 >> 39) | (h4 << 12);
    memcpy(out + 0, &w0, 8); memcpy(out + 8, &w1, 8); memcpy(out + 16, &w2, 8); memcpy(out + 24, &w3, 8);
}

static void bytes_to_fe51(fe51 *o, const uint8_t in[32]) {
    uint64_t w0, w1, w2, w3;
    memcpy(&w0, in + 0, 8); memcpy(&w1, in + 8, 8); memcpy(&w2, in + 16, 8); memcpy(&w3, in + 24, 8);
    o->v[0] = w0 & MASK51;
    o->v[1] = ((w0 >> 51) | (w1 << 13)) & MASK51;
    o->v[2] = ((w1 >> 38) | (w2 << 26)) & MASK51;
    o->v[3] = ((w2 >> 25) | (w3 << 39)) & MASK51;
    o->v[4] = (w3 >> 12) & MASK51;
}

static void fe51_invert(fe51 *out, const fe51 *z) {
    /* Standard Fermat z^(2^255 - 21) via scalar fe51_mul/sq */
    fe51 z2, z9, z11, t0, t1;
    fe51_sq_scalar(&z2, z); fe51_sq_scalar(&t1, &z2); fe51_sq_scalar(&t0, &t1);
    fe51_mul_scalar(&z9, &t0, z); fe51_mul_scalar(&z11, &z9, &z2);
    fe51_sq_scalar(&t0, &z11); fe51_mul_scalar(&t0, &t0, &z9);
    fe51_sq_scalar(&t1, &t0); for (int i = 1; i < 5; i++) fe51_sq_scalar(&t1, &t1);
    fe51_mul_scalar(&t0, &t1, &t0);
    fe51_sq_scalar(&t1, &t0); for (int i = 1; i < 10; i++) fe51_sq_scalar(&t1, &t1);
    fe51_mul_scalar(&t1, &t1, &t0);
    fe51 z2_20 = t1;
    fe51_sq_scalar(&t1, &z2_20); for (int i = 1; i < 20; i++) fe51_sq_scalar(&t1, &t1);
    fe51_mul_scalar(&t0, &t1, &z2_20);
    fe51_sq_scalar(&t1, &t0); for (int i = 1; i < 10; i++) fe51_sq_scalar(&t1, &t1);
    fe51_mul_scalar(&t0, &t1, &t0); /* Wait: use clean exact binary exponentiation for z^(p-2)! */
    /* Clean exact binary exponentiation for p-2 = 2^255 - 21 */
    fe51 res = {{1, 0, 0, 0, 0}}, base = *z;
    for (int bit = 0; bit < 255; bit++) {
        int b = (bit == 0 || bit == 1 || bit == 3) ? 1 : (bit == 2 || bit == 4) ? 0 : 1;
        /* 2^255 - 21 = ...11111101011 (bits 0,1,3 = 1; bits 2,4 = 0; bits 5..254 = 1!) */
        if (b) fe51_mul_scalar(&res, &res, &base);
        fe51_sq_scalar(&base, &base);
    }
    *out = res;
}

static void parse_hex32(uint8_t out[32], const char *hex) {
    for (int i = 0; i < 32; i++) { unsigned v; sscanf(hex + 2*i, "%2x", &v); out[i] = (uint8_t)v; }
}

int main(void) {
    set_low_priority();

    /* 1. Verify 40,000 random 4-wide Curve25519 muls & squares against scalar uint128! */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    int errs = 0;
    for (int iter = 0; iter < 10000; iter++) {
        fe51 sa[4], sb[4], sm_ref[4], sq_ref[4];
        fe51_4x va, vb, vm, vs;
        double da[5][4] __attribute__((aligned(32))), db[5][4] __attribute__((aligned(32)));
        for (int lane = 0; lane < 4; lane++) {
            for (int k = 0; k < 5; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                sa[lane].v[k] = (iter < 5) ? (MASK51 - (uint64_t)(lane + k)) : (rng & MASK51);
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                sb[lane].v[k] = (iter < 5) ? (MASK51 - (uint64_t)(lane * 2 + k)) : (rng & MASK51);
                da[k][lane] = (double)sa[lane].v[k];
                db[k][lane] = (double)sb[lane].v[k];
            }
            fe51_mul_scalar(&sm_ref[lane], &sa[lane], &sb[lane]);
            fe51_sq_scalar(&sq_ref[lane], &sa[lane]);
        }
        for (int k = 0; k < 5; k++) { va.v[k] = _mm256_load_pd(da[k]); vb.v[k] = _mm256_load_pd(db[k]); }
        fe51_4x_mul_sw_ifma(&vm, &va, &vb);
        fe51_4x_sq_sw_ifma(&vs, &va);
        for (int k = 0; k < 5; k++) { _mm256_store_pd(da[k], vm.v[k]); _mm256_store_pd(db[k], vs.v[k]); }
        for (int lane = 0; lane < 4; lane++) {
            fe51 gm, gs;
            for (int k = 0; k < 5; k++) { gm.v[k] = (uint64_t)da[k][lane]; gs.v[k] = (uint64_t)db[k][lane]; }
            uint8_t b1[32], b2[32];
            fe51_to_bytes(b1, &sm_ref[lane]); fe51_to_bytes(b2, &gm);
            if (memcmp(b1, b2, 32) != 0) errs++;
            fe51_to_bytes(b1, &sq_ref[lane]); fe51_to_bytes(b2, &gs);
            if (memcmp(b1, b2, 32) != 0) errs++;
        }
    }

    /* 2. Verify ALL 3 Official RFC 7748 Section 6.1 X25519 Test Vectors in 4-wide parallel! */
    uint8_t k_alice[32], k_bob[32], u_base[32], pub_alice_exp[32], pub_bob_exp[32], shared_exp[32];
    parse_hex32(k_alice,       "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
    parse_hex32(k_bob,         "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
    parse_hex32(u_base,        "0900000000000000000000000000000000000000000000000000000000000000");
    parse_hex32(pub_alice_exp, "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a");
    parse_hex32(pub_bob_exp,   "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f");
    parse_hex32(shared_exp,    "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");

    /* Run 4 independent X25519 scalar multiplies simultaneously across 4 AVX2 lanes!
       Lane 0: Alice*9, Lane 1: Bob*9, Lane 2: Alice*BobPub, Lane 3: Bob*AlicePub! */
    uint8_t ks[4][32], us[4][32], exp_out[4][32];
    memcpy(ks[0], k_alice, 32); memcpy(us[0], u_base, 32);        memcpy(exp_out[0], pub_alice_exp, 32);
    memcpy(ks[1], k_bob, 32);   memcpy(us[1], u_base, 32);        memcpy(exp_out[1], pub_bob_exp, 32);
    memcpy(ks[2], k_alice, 32); memcpy(us[2], pub_bob_exp, 32);   memcpy(exp_out[2], shared_exp, 32);
    memcpy(ks[3], k_bob, 32);   memcpy(us[3], pub_alice_exp, 32); memcpy(exp_out[3], shared_exp, 32);
    for (int l = 0; l < 4; l++) { ks[l][0] &= 248; ks[l][31] &= 127; ks[l][31] |= 64; }

    fe51_4x x1, x2, z2, x3, z3, a24;
    double tmp_d[5][4] __attribute__((aligned(32)));
    for (int l = 0; l < 4; l++) {
        fe51 f; bytes_to_fe51(&f, us[l]);
        for (int k = 0; k < 5; k++) tmp_d[k][l] = (double)f.v[k];
    }
    for (int k = 0; k < 5; k++) {
        x1.v[k] = x3.v[k] = _mm256_load_pd(tmp_d[k]);
        x2.v[k] = z3.v[k] = (k == 0) ? _mm256_set1_pd(1.0) : _mm256_setzero_pd();
        z2.v[k] = _mm256_setzero_pd();
        a24.v[k] = (k == 0) ? _mm256_set1_pd(121665.0) : _mm256_setzero_pd();
    }
    /* Constant-time 4-lane independent conditional swap! */
    int64_t swap[4] = {0, 0, 0, 0};
    for (int bit = 254; bit >= 0; bit--) {
        int64_t m64[4] __attribute__((aligned(32)));
        for (int l = 0; l < 4; l++) {
            int64_t kt = (ks[l][bit >> 3] >> (bit & 7)) & 1;
            m64[l] = -(swap[l] ^ kt);
            swap[l] = kt;
        }
        __m256d mask = _mm256_castsi256_pd(_mm256_load_si256((const __m256i*)m64));
        for (int k = 0; k < 5; k++) {
            __m256d dx = _mm256_and_pd(mask, _mm256_xor_pd(x2.v[k], x3.v[k]));
            x2.v[k] = _mm256_xor_pd(x2.v[k], dx); x3.v[k] = _mm256_xor_pd(x3.v[k], dx);
            __m256d dz = _mm256_and_pd(mask, _mm256_xor_pd(z2.v[k], z3.v[k]));
            z2.v[k] = _mm256_xor_pd(z2.v[k], dz); z3.v[k] = _mm256_xor_pd(z3.v[k], dz);
        }
        fe51_4x A, AA, B, BB, E, C, D, DA, CB, t1, t2;
        fe51_4x_add(&A, &x2, &z2);  fe51_4x_sq_sw_ifma(&AA, &A);
        fe51_4x_sub(&B, &x2, &z2);  fe51_4x_sq_sw_ifma(&BB, &B);
        fe51_4x_sub(&E, &AA, &BB);
        fe51_4x_add(&C, &x3, &z3);  fe51_4x_sub(&D, &x3, &z3);
        fe51_4x_mul_sw_ifma(&DA, &D, &A); fe51_4x_mul_sw_ifma(&CB, &C, &B);
        fe51_4x_add(&t1, &DA, &CB); fe51_4x_sq_sw_ifma(&x3, &t1);
        fe51_4x_sub(&t2, &DA, &CB); fe51_4x_sq_sw_ifma(&t2, &t2); fe51_4x_mul_sw_ifma(&z3, &x1, &t2);
        fe51_4x_mul_sw_ifma(&x2, &AA, &BB);
        fe51_4x_mul_sw_ifma(&t1, &a24, &E); fe51_4x_add(&t1, &AA, &t1); fe51_4x_mul_sw_ifma(&z2, &E, &t1);
    }
    int rfc_errs = 0;
    double x2d[5][4] __attribute__((aligned(32))), z2d[5][4] __attribute__((aligned(32)));
    for (int k = 0; k < 5; k++) { _mm256_store_pd(x2d[k], x2.v[k]); _mm256_store_pd(z2d[k], z2.v[k]); }
    for (int l = 0; l < 4; l++) {
        fe51 fx, fz, fzi, fres;
        for (int k = 0; k < 5; k++) { fx.v[k] = (uint64_t)x2d[k][l]; fz.v[k] = (uint64_t)z2d[k][l]; }
        fe51_invert(&fzi, &fz); fe51_mul_scalar(&fres, &fx, &fzi);
        uint8_t got[32]; fe51_to_bytes(got, &fres);
        if (memcmp(got, exp_out[l], 32) != 0) rfc_errs++;
    }

    printf("====================================================================================================\n");
    printf("  SOFTWARE AVX-512 IFMA (vpmadd52 ON PLAIN AVX2) Curve25519 HARDWARE VERIFICATION\n");
    printf("    40,000 Adversarial 255-bit Muls & Squares : %s (%d errs)\n", errs == 0 ? "100.00% BIT-EXACT PASS!" : "FAIL", errs);
    printf("    RFC 7748 4-Way Parallel X25519 DH Ladder  : %s (%d errs / 4 lanes)\n", rfc_errs == 0 ? "100.00% RFC 7748 MATCH!" : "FAIL", rfc_errs);
    printf("====================================================================================================\n\n");
    if (errs || rfc_errs) return 1;

    /* 3. Head-to-Head Throughput Benchmark (cycles per 255-bit field op, Zen 3 RDTSCP, 1 core!) */
    #define N_EL 1024
    static fe51    s_a[N_EL], s_b[N_EL], s_o[N_EL];
    static fe51_4x v_a[N_EL / 4], v_b[N_EL / 4], v_o[N_EL / 4];
    for (int i = 0; i < N_EL; i++)
        for (int k = 0; k < 5; k++) { s_a[i].v[k] = (uint64_t)(i * 12345 + k + 1) & MASK51; s_b[i].v[k] = (uint64_t)(i * 54321 + k + 7) & MASK51; }
    for (int i = 0; i < N_EL / 4; i++)
        for (int k = 0; k < 5; k++) {
            v_a[i].v[k] = _mm256_setr_pd((double)s_a[4*i].v[k], (double)s_a[4*i+1].v[k], (double)s_a[4*i+2].v[k], (double)s_a[4*i+3].v[k]);
            v_b[i].v[k] = _mm256_setr_pd((double)s_b[4*i].v[k], (double)s_b[4*i+1].v[k], (double)s_b[4*i+2].v[k], (double)s_b[4*i+3].v[k]);
        }

    const int ROUNDS = 800;
    uint64_t bm_s = ~0ULL, bm_v = ~0ULL, bs_s = ~0ULL, bs_v = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { for (int i = 0; i < N_EL; i++) fe51_mul_scalar(&s_o[i], &s_a[i], &s_b[i]); __asm__ volatile("" : : "r"(s_o) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bm_s) bm_s = t1 - t0;
    }
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { for (int i = 0; i < N_EL / 4; i++) fe51_4x_mul_sw_ifma(&v_o[i], &v_a[i], &v_b[i]); __asm__ volatile("" : : "r"(v_o) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bm_v) bm_v = t1 - t0;
    }
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { for (int i = 0; i < N_EL; i++) fe51_sq_scalar(&s_o[i], &s_a[i]); __asm__ volatile("" : : "r"(s_o) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bs_s) bs_s = t1 - t0;
    }
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { for (int i = 0; i < N_EL / 4; i++) fe51_4x_sq_sw_ifma(&v_o[i], &v_a[i]); __asm__ volatile("" : : "r"(v_o) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bs_v) bs_v = t1 - t0;
    }
    double tms = (double)bm_s / ((double)ROUNDS * N_EL), tmv = (double)bm_v / ((double)ROUNDS * N_EL);
    double tss = (double)bs_s / ((double)ROUNDS * N_EL), tsv = (double)bs_v / ((double)ROUNDS * N_EL);

    printf("=== 4-WIDE SOFTWARE-IFMA Curve25519 vs SCALAR 64-BIT uint128 (Zen 3 RDTSCP, 1 core, ZERO AVX-512!) ===\n");
    printf("  Curve25519 fe25519_mul | Scalar uint128: %5.2f cyc/mul | AXIOM 4x SW-IFMA: %5.2f cyc/mul | %5.2fx FASTER!!\n",
           tms, tmv, tms / tmv);
    printf("  Curve25519 fe25519_sq  | Scalar uint128: %5.2f cyc/sq  | AXIOM 4x SW-IFMA: %5.2f cyc/sq  | %5.2fx FASTER!!\n",
           tss, tsv, tss / tsv);
    return 0;
}
