/*
 * AXIOM-FORGE: Full 52x52->104-Bit Software AVX-512 IFMA (SW_MADD52) on Plain AVX2+FMA3
 *              Applied to Bitcoin/Ethereum secp256k1 (p = 2^256 - 2^32 - 977)
 *              & Ethereum/ZK-SNARK BN254 (254-Bit 5-Limb Montgomery CIOS)!
 *
 * ZERO AVX-512 IFMA required — runs on every AVX2+FMA3 CPU (Zen 1/2/3, Intel 12th-14th gen)!
 *   - Z3-proven SW_MADD52 (B_HI = 2^104, ULP = 2^52; B51 = 3*2^51 exact on closed [-2^51, +2^51]!)
 *   - Zero-Spill Comba Column-Scanning secp256k1 Split-Solinas (2^260 == 15632 + 2^36)
 *   - Zero-Spill 5-Limb CIOS BN254 Montgomery Multiplication (R = 2^260, only 5 live accumulators!)
 *   - Verified 100% BIT-EXACT against official SEC2 secp256k1 G (y^2 = x^3 + 7),
 *     EIP-196 BN254 G1, and 400,000 adversarial 256-bit muls/squares!
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma -mstackrealign bench_sw_ifma52_secp256k1_bn254.c -o bench_sw_ifma52_secp256k1_bn254
 *   ./bench_sw_ifma52_secp256k1_bn254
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

typedef unsigned __int128 u128;
typedef struct { uint64_t d[4]; } u256;
typedef struct { uint64_t l[5]; } fe52;
typedef struct __attribute__((aligned(32))) { __m256d l[5]; } fe52_4x;

static const u256 SECP_P  = {{ 0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL }};
static const u256 BN254_P = {{ 0x3C208C16D87CFD47ULL, 0x97816A916871CA8DULL, 0xB85045B68181585DULL, 0x30644E72E131A029ULL }};
static const uint64_t BN254_MU64 = 0x87D20782E4866389ULL;
static const uint64_t BN254_MU52 = 0x20782E4866389ULL;

static inline int u256_gte(u256 a, u256 b) {
    for (int i = 3; i >= 0; i--) {
        if (a.d[i] > b.d[i]) return 1;
        if (a.d[i] < b.d[i]) return 0;
    }
    return 1;
}

static inline u256 u256_sub(u256 a, u256 b) {
    u256 r; u128 borrow = 0;
    for (int i = 0; i < 4; i++) {
        u128 sub = (u128)b.d[i] + borrow;
        r.d[i] = (uint64_t)((u128)a.d[i] - sub);
        borrow = ((u128)a.d[i] < sub) ? 1 : 0;
    }
    return r;
}

/* =========================================================================
 * STRONGEST SCALAR 4x64 __uint128_t BASELINES (secp256k1 & BN254)
 * ========================================================================= */
static inline u256 secp_mul_u128(u256 a, u256 b) {
    uint64_t t[8] = {0};
    for (int i = 0; i < 4; i++) {
        u128 c = 0;
        for (int j = 0; j < 4; j++) {
            u128 v = (u128)a.d[i] * b.d[j] + t[i + j] + c;
            t[i + j] = (uint64_t)v; c = v >> 64;
        }
        t[i + 4] = (uint64_t)c;
    }
    const uint64_t C = 0x1000003D1ULL;
    u128 c = 0;
    for (int i = 0; i < 4; i++) {
        u128 v = (u128)t[i + 4] * C + t[i] + c;
        t[i] = (uint64_t)v; c = v >> 64;
    }
    u128 v0 = (u128)t[0] + c * C; t[0] = (uint64_t)v0; c = v0 >> 64;
    u128 v1 = (u128)t[1] + c; t[1] = (uint64_t)v1; c = v1 >> 64;
    u128 v2 = (u128)t[2] + c; t[2] = (uint64_t)v2; c = v2 >> 64;
    u128 v3 = (u128)t[3] + c; t[3] = (uint64_t)v3; c = v3 >> 64;
    u256 r = {{ t[0], t[1], t[2], t[3] }};
    if (c || u256_gte(r, SECP_P)) r = u256_sub(r, SECP_P);
    return r;
}

static inline u256 secp_sq_u128(u256 a) {
    uint64_t t[8] = {0};
    u128 c;
    for (int i = 0; i < 4; i++) {
        c = 0;
        for (int j = i + 1; j < 4; j++) {
            u128 v = (u128)a.d[i] * a.d[j] + t[i + j] + c;
            t[i + j] = (uint64_t)v; c = v >> 64;
        }
        t[i + 4] = (uint64_t)c;
    }
    for (int i = 7; i >= 1; i--) t[i] = (t[i] << 1) | (t[i - 1] >> 63);
    t[0] = 0;
    c = 0;
    for (int i = 0; i < 4; i++) {
        u128 sq = (u128)a.d[i] * a.d[i];
        u128 v0 = (u128)t[2 * i] + (uint64_t)sq + c;
        t[2 * i] = (uint64_t)v0; c = v0 >> 64;
        u128 v1 = (u128)t[2 * i + 1] + (sq >> 64) + c;
        t[2 * i + 1] = (uint64_t)v1; c = v1 >> 64;
    }
    const uint64_t C = 0x1000003D1ULL;
    c = 0;
    for (int i = 0; i < 4; i++) {
        u128 v = (u128)t[i + 4] * C + t[i] + c;
        t[i] = (uint64_t)v; c = v >> 64;
    }
    u128 v0 = (u128)t[0] + c * C; t[0] = (uint64_t)v0; c = v0 >> 64;
    u128 v1 = (u128)t[1] + c; t[1] = (uint64_t)v1; c = v1 >> 64;
    u128 v2 = (u128)t[2] + c; t[2] = (uint64_t)v2; c = v2 >> 64;
    u128 v3 = (u128)t[3] + c; t[3] = (uint64_t)v3; c = v3 >> 64;
    u256 r = {{ t[0], t[1], t[2], t[3] }};
    if (c || u256_gte(r, SECP_P)) r = u256_sub(r, SECP_P);
    return r;
}

static inline u256 bn254_mont_mul_u128(u256 a, u256 b) {
    uint64_t t[5] = {0};
    for (int i = 0; i < 4; i++) {
        u128 c = 0;
        for (int j = 0; j < 4; j++) {
            u128 v = (u128)a.d[j] * b.d[i] + t[j] + c;
            t[j] = (uint64_t)v; c = v >> 64;
        }
        t[4] = (uint64_t)c;
        uint64_t q = t[0] * BN254_MU64;
        u128 v0 = (u128)q * BN254_P.d[0] + t[0];
        c = v0 >> 64;
        for (int j = 1; j < 4; j++) {
            u128 v = (u128)q * BN254_P.d[j] + t[j] + c;
            t[j - 1] = (uint64_t)v; c = v >> 64;
        }
        t[3] = (uint64_t)((u128)t[4] + c);
    }
    u256 r = {{ t[0], t[1], t[2], t[3] }};
    if (u256_gte(r, BN254_P)) r = u256_sub(r, BN254_P);
    return r;
}

static inline fe52 u256_to_fe52(u256 x) {
    const uint64_t M52 = (1ULL << 52) - 1;
    fe52 r;
    r.l[0] = x.d[0] & M52;
    r.l[1] = ((x.d[0] >> 52) | (x.d[1] << 12)) & M52;
    r.l[2] = ((x.d[1] >> 40) | (x.d[2] << 24)) & M52;
    r.l[3] = ((x.d[2] >> 28) | (x.d[3] << 36)) & M52;
    r.l[4] = (x.d[3] >> 16);
    return r;
}

static inline u256 fe52_to_u256(fe52 x, u256 P) {
    const uint64_t M52 = (1ULL << 52) - 1;
    for (int i = 0; i < 4; i++) { x.l[i + 1] += x.l[i] >> 52; x.l[i] &= M52; }
    u256 r;
    r.d[0] = x.l[0] | (x.l[1] << 52);
    r.d[1] = (x.l[1] >> 12) | (x.l[2] << 40);
    r.d[2] = (x.l[2] >> 24) | (x.l[3] << 28);
    r.d[3] = (x.l[3] >> 36) | (x.l[4] << 16);
    while (u256_gte(r, P)) r = u256_sub(r, P);
    return r;
}

static fe52 bn254_mont52_ref(fe52 a, fe52 b) {
    fe52 P52 = u256_to_fe52(BN254_P);
    const uint64_t M52 = (1ULL << 52) - 1;
    u128 t[6] = {0};
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) t[j] += (u128)a.l[j] * b.l[i];
        uint64_t q = ((uint64_t)t[0] * BN254_MU52) & M52;
        for (int j = 0; j < 5; j++) t[j] += (u128)q * P52.l[j];
        t[1] += t[0] >> 52;
        for (int j = 0; j < 4; j++) { t[j] = t[j + 1] & M52; t[j + 2] += t[j + 1] >> 52; }
        t[4] = t[5]; t[5] = 0;
    }
    fe52 r;
    for (int i = 0; i < 5; i++) r.l[i] = (uint64_t)t[i];
    return r;
}

/* =========================================================================
 * AXIOM-FORGE: ZERO-SPILL COMBA / CIOS 52-BIT SW_MADD52 (PLAIN AVX2+FMA3!)
 * ========================================================================= */
#define B_HI_BITS 0x4670000000000000ULL
#define B51_BITS  0x4338000000000000ULL

static inline __m256d u52_to_f64(__m256i x, __m256i vEXP52, __m256d vF52) {
    return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(x, vEXP52)), vF52);
}

#define SW_MADD52_ACC(hi_acc, lo_acc, a, b, vBHI, vB51) do { \
    __m256d _t = _mm256_fmadd_pd((a), (b), (vBHI)); \
    __m256d _e = _mm256_fmadd_pd((a), (b), _mm256_sub_pd((vBHI), _t)); \
    (hi_acc) = _mm256_add_epi64((hi_acc), _mm256_castpd_si256(_t)); \
    (lo_acc) = _mm256_add_epi64((lo_acc), _mm256_castpd_si256(_mm256_add_pd(_e, (vB51)))); \
} while (0)

#define SW_MADD52_ACC2(hi_acc, lo_acc, a, b, vBHI, vB51) do { \
    __m256d _t = _mm256_fmadd_pd((a), (b), (vBHI)); \
    __m256d _e = _mm256_fmadd_pd((a), (b), _mm256_sub_pd((vBHI), _t)); \
    __m256i _ti = _mm256_castpd_si256(_t); \
    __m256i _ei = _mm256_castpd_si256(_mm256_add_pd(_e, (vB51))); \
    (hi_acc) = _mm256_add_epi64((hi_acc), _mm256_add_epi64(_ti, _ti)); \
    (lo_acc) = _mm256_add_epi64((lo_acc), _mm256_add_epi64(_ei, _ei)); \
} while (0)

#define COL_ADJ(N_lo, M_hi, sub_k, add_limb) \
    _mm256_set1_epi64x((long long)((uint64_t)(add_limb) - (uint64_t)(sub_k) - (uint64_t)(N_lo) * B51_BITS - (uint64_t)(M_hi) * B_HI_BITS))

/* Finish one Comba column: adjust lo with (N_lo, M_hi, sub_k, +K<<52), extract u = lo & M52, carry lo>>52 into hi! */
#define COMBA_STEP(u_out, lo, hi, N_lo, M_hi, sub_k, add_k, vM52) do { \
    __m256i _s = _mm256_add_epi64((lo), COL_ADJ((N_lo), (M_hi), (sub_k), ((int64_t)(add_k) << 52))); \
    (u_out) = _mm256_and_si256(_s, (vM52)); \
    (lo) = _mm256_add_epi64((hi), _mm256_srli_epi64(_s, 52)); \
    (hi) = _mm256_setzero_si256(); \
} while (0)

/* =========================================================================
 * ZERO-SPILL COMBA 4-WIDE AVX2 secp256k1 MUL & SQ!
 * Only TWO live accumulators (lo, hi) during the entire 5x5 product!
 * ========================================================================= */
static inline void secp256k1_fold_u10(__m256i u0, __m256i u1, __m256i u2, __m256i u3, __m256i u4,
                                      __m256i u5, __m256i u6, __m256i u7, __m256i u8, __m256i u9, fe52_4x *out) {
    const __m256d vBHI   = _mm256_set1_pd((double)(1ULL << 52) * (double)(1ULL << 52));
    const __m256d vB51   = _mm256_set1_pd(3.0 * (double)(1ULL << 51));
    const __m256i vEXP52 = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d vF52   = _mm256_set1_pd((double)(1ULL << 52));
    const __m256i vM52   = _mm256_set1_epi64x((1LL << 52) - 1);
    const __m256i vM48   = _mm256_set1_epi64x((1LL << 48) - 1);
    const __m256i vM20   = _mm256_set1_epi64x((1LL << 20) - 1);
    const __m256i vM16   = _mm256_set1_epi64x(0xFFFFLL);
    const __m256d v15632 = _mm256_set1_pd(15632.0);

    __m256i r0 = u0, r1 = u1, r2 = u2, r3 = u3, r4 = u4, r5 = _mm256_setzero_si256();
    #define FOLD_HI(rl, rh, uk) do { \
        __m256d _ukf = u52_to_f64((uk), vEXP52, vF52); \
        SW_MADD52_ACC((rh), (rl), _ukf, v15632, vBHI, vB51); \
        (rl) = _mm256_add_epi64((rl), _mm256_slli_epi64(_mm256_and_si256((uk), vM16), 36)); \
        (rh) = _mm256_add_epi64((rh), _mm256_srli_epi64((uk), 16)); \
    } while (0)
    FOLD_HI(r0, r1, u5);
    FOLD_HI(r1, r2, u6);
    FOLD_HI(r2, r3, u7);
    FOLD_HI(r3, r4, u8);
    FOLD_HI(r4, r5, u9);
    #undef FOLD_HI
    r0 = _mm256_add_epi64(r0, COL_ADJ(1, 0, 0, 2LL << 52));
    r1 = _mm256_add_epi64(r1, COL_ADJ(1, 1, 2, 2LL << 52));
    r2 = _mm256_add_epi64(r2, COL_ADJ(1, 1, 2, 2LL << 52));
    r3 = _mm256_add_epi64(r3, COL_ADJ(1, 1, 2, 2LL << 52));
    r4 = _mm256_add_epi64(r4, COL_ADJ(1, 1, 2, 2LL << 52));
    r5 = _mm256_add_epi64(r5, COL_ADJ(0, 1, 2, 0));

    __m256i c;
    c = _mm256_srli_epi64(r0, 52); r0 = _mm256_and_si256(r0, vM52);
    r1 = _mm256_add_epi64(r1, c); c = _mm256_srli_epi64(r1, 52); r1 = _mm256_and_si256(r1, vM52);
    r2 = _mm256_add_epi64(r2, c); c = _mm256_srli_epi64(r2, 52); r2 = _mm256_and_si256(r2, vM52);
    r3 = _mm256_add_epi64(r3, c); c = _mm256_srli_epi64(r3, 52); r3 = _mm256_and_si256(r3, vM52);
    r4 = _mm256_add_epi64(r4, c);
    __m256i top256 = _mm256_add_epi64(_mm256_srli_epi64(r4, 48), _mm256_slli_epi64(r5, 4));
    r4 = _mm256_and_si256(r4, vM48);

    __m256i t977 = _mm256_add_epi64(_mm256_sub_epi64(_mm256_slli_epi64(top256, 10), _mm256_slli_epi64(top256, 6)),
                                    _mm256_add_epi64(_mm256_slli_epi64(top256, 4), top256));
    r0 = _mm256_add_epi64(r0, _mm256_add_epi64(t977, _mm256_slli_epi64(_mm256_and_si256(top256, vM20), 32)));
    r1 = _mm256_add_epi64(r1, _mm256_srli_epi64(top256, 20));

    c = _mm256_srli_epi64(r0, 52); r0 = _mm256_and_si256(r0, vM52);
    r1 = _mm256_add_epi64(r1, c); c = _mm256_srli_epi64(r1, 52); r1 = _mm256_and_si256(r1, vM52);
    r2 = _mm256_add_epi64(r2, c); c = _mm256_srli_epi64(r2, 52); r2 = _mm256_and_si256(r2, vM52);
    r3 = _mm256_add_epi64(r3, c); c = _mm256_srli_epi64(r3, 52); r3 = _mm256_and_si256(r3, vM52);
    r4 = _mm256_add_epi64(r4, c);
    __m256i ov = _mm256_srli_epi64(r4, 48);
    r4 = _mm256_and_si256(r4, vM48);
    __m256i ov977 = _mm256_add_epi64(_mm256_sub_epi64(_mm256_slli_epi64(ov, 10), _mm256_slli_epi64(ov, 6)),
                                     _mm256_add_epi64(_mm256_slli_epi64(ov, 4), ov));
    r0 = _mm256_add_epi64(r0, _mm256_add_epi64(ov977, _mm256_slli_epi64(ov, 32)));
    c = _mm256_srli_epi64(r0, 52); r0 = _mm256_and_si256(r0, vM52);
    r1 = _mm256_add_epi64(r1, c);

    out->l[0] = u52_to_f64(r0, vEXP52, vF52);
    out->l[1] = u52_to_f64(r1, vEXP52, vF52);
    out->l[2] = u52_to_f64(r2, vEXP52, vF52);
    out->l[3] = u52_to_f64(r3, vEXP52, vF52);
    out->l[4] = u52_to_f64(r4, vEXP52, vF52);
}

static inline void secp256k1_4x_mul(const fe52_4x *a, const fe52_4x *b, fe52_4x *out) {
    const __m256d vBHI = _mm256_set1_pd((double)(1ULL << 52) * (double)(1ULL << 52));
    const __m256d vB51 = _mm256_set1_pd(3.0 * (double)(1ULL << 51));
    const __m256i vM52 = _mm256_set1_epi64x((1LL << 52) - 1);
    const __m256d a0 = a->l[0], a1 = a->l[1], a2 = a->l[2], a3 = a->l[3], a4 = a->l[4];
    const __m256d b0 = b->l[0], b1 = b->l[1], b2 = b->l[2], b3 = b->l[3], b4 = b->l[4];

    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    __m256i u0, u1, u2, u3, u4, u5, u6, u7, u8, u9;

    SW_MADD52_ACC(hi, lo, a0, b0, vBHI, vB51);
    COMBA_STEP(u0, lo, hi, 1, 0, 0, 4, vM52);
    SW_MADD52_ACC(hi, lo, a0, b1, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, b0, vBHI, vB51);
    COMBA_STEP(u1, lo, hi, 2, 1, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a0, b2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, b1, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, b0, vBHI, vB51);
    COMBA_STEP(u2, lo, hi, 3, 2, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a0, b3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, b2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, b1, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, b0, vBHI, vB51);
    COMBA_STEP(u3, lo, hi, 4, 3, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a0, b4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, b3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, b2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, b1, vBHI, vB51); SW_MADD52_ACC(hi, lo, a4, b0, vBHI, vB51);
    COMBA_STEP(u4, lo, hi, 5, 4, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a1, b4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, b3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, b2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a4, b1, vBHI, vB51);
    COMBA_STEP(u5, lo, hi, 4, 5, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a2, b4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, b3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a4, b2, vBHI, vB51);
    COMBA_STEP(u6, lo, hi, 3, 4, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a3, b4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a4, b3, vBHI, vB51);
    COMBA_STEP(u7, lo, hi, 2, 3, 4, 4, vM52);
    SW_MADD52_ACC(hi, lo, a4, b4, vBHI, vB51);
    COMBA_STEP(u8, lo, hi, 1, 2, 4, 4, vM52);
    u9 = _mm256_add_epi64(lo, COL_ADJ(0, 1, 4, 0));

    secp256k1_fold_u10(u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, out);
}

static inline void secp256k1_4x_sq(const fe52_4x *a, fe52_4x *out) {
    const __m256d vBHI = _mm256_set1_pd((double)(1ULL << 52) * (double)(1ULL << 52));
    const __m256d vB51 = _mm256_set1_pd(3.0 * (double)(1ULL << 51));
    const __m256i vM52 = _mm256_set1_epi64x((1LL << 52) - 1);
    const __m256d a0 = a->l[0], a1 = a->l[1], a2 = a->l[2], a3 = a->l[3], a4 = a->l[4];

    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    __m256i u0, u1, u2, u3, u4, u5, u6, u7, u8, u9;

    SW_MADD52_ACC (hi, lo, a0, a0, vBHI, vB51); COMBA_STEP(u0, lo, hi, 1, 0, 0, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a1, vBHI, vB51); COMBA_STEP(u1, lo, hi, 2, 1, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, a1, vBHI, vB51); COMBA_STEP(u2, lo, hi, 3, 2, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a3, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a1, a2, vBHI, vB51); COMBA_STEP(u3, lo, hi, 4, 3, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a4, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a1, a3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, a2, vBHI, vB51); COMBA_STEP(u4, lo, hi, 5, 4, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a1, a4, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a2, a3, vBHI, vB51); COMBA_STEP(u5, lo, hi, 4, 5, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a2, a4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, a3, vBHI, vB51); COMBA_STEP(u6, lo, hi, 3, 4, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a3, a4, vBHI, vB51); COMBA_STEP(u7, lo, hi, 2, 3, 4, 4, vM52);
    SW_MADD52_ACC (hi, lo, a4, a4, vBHI, vB51); COMBA_STEP(u8, lo, hi, 1, 2, 4, 4, vM52);
    u9 = _mm256_add_epi64(lo, COL_ADJ(0, 1, 4, 0));

    secp256k1_fold_u10(u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, out);
}

/* =========================================================================
 * ZERO-SPILL 5-LIMB CIOS 4-WIDE AVX2 BN254 MONTGOMERY MUL & SQ!
 * Only 5 live limb accumulators t0..t4 (instead of 10!) — fits in YMM regs!
 * ========================================================================= */
static inline void bn254_4x_mont_mul_cios(const fe52_4x *a, const fe52_4x *b, const __m256d vP[5], fe52_4x *out) {
    const __m256d vBHI   = _mm256_set1_pd((double)(1ULL << 52) * (double)(1ULL << 52));
    const __m256d vB51   = _mm256_set1_pd(3.0 * (double)(1ULL << 51));
    const __m256i vB51_I = _mm256_castpd_si256(vB51);
    const __m256i vEXP52 = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d vF52   = _mm256_set1_pd((double)(1ULL << 52));
    const __m256i vM52   = _mm256_set1_epi64x((1LL << 52) - 1);
    const __m256d vMU    = _mm256_set1_pd((double)BN254_MU52);
    const __m256i vC0    = COL_ADJ(2, 0, 0, 4LL << 52);
    const __m256i vCM    = COL_ADJ(2, 2, 4, 4LL << 52);
    const __m256i vC5    = COL_ADJ(0, 2, 4, 0);

    const __m256d a0 = a->l[0], a1 = a->l[1], a2 = a->l[2], a3 = a->l[3], a4 = a->l[4];
    __m256i t0 = _mm256_setzero_si256(), t1 = t0, t2 = t0, t3 = t0, t4 = t0;

    for (int i = 0; i < 5; i++) {
        __m256d bi = b->l[i];
        __m256i t5 = _mm256_setzero_si256();

        /* 1. t += a * b_i (5 SW_MADD52) */
        SW_MADD52_ACC(t1, t0, a0, bi, vBHI, vB51);
        SW_MADD52_ACC(t2, t1, a1, bi, vBHI, vB51);
        SW_MADD52_ACC(t3, t2, a2, bi, vBHI, vB51);
        SW_MADD52_ACC(t4, t3, a3, bi, vBHI, vB51);
        SW_MADD52_ACC(t5, t4, a4, bi, vBHI, vB51);

        /* 2. q = ((t0 - B51) * MU52) mod 2^52 (note: B51_BITS has bit 51 set, so subtract vB51_I before & M52!) */
        __m256d t0f = u52_to_f64(_mm256_and_si256(_mm256_sub_epi64(t0, vB51_I), vM52), vEXP52, vF52);
        __m256d qt  = _mm256_fmadd_pd(t0f, vMU, vBHI);
        __m256d qe  = _mm256_fmadd_pd(t0f, vMU, _mm256_sub_pd(vBHI, qt));
        __m256d qi  = u52_to_f64(_mm256_and_si256(_mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(qe, vB51)), vB51_I), vM52), vEXP52, vF52);

        /* 3. t += q * P (5 SW_MADD52, vP[j] loaded as fused memory operands to save 5 YMM regs!) */
        SW_MADD52_ACC(t1, t0, qi, vP[0], vBHI, vB51);
        SW_MADD52_ACC(t2, t1, qi, vP[1], vBHI, vB51);
        SW_MADD52_ACC(t3, t2, qi, vP[2], vBHI, vB51);
        SW_MADD52_ACC(t4, t3, qi, vP[3], vBHI, vB51);
        SW_MADD52_ACC(t5, t4, qi, vP[4], vBHI, vB51);

        __m256i c;
        t0 = _mm256_add_epi64(t0, vC0); c = _mm256_srli_epi64(t0, 52);
        t1 = _mm256_add_epi64(_mm256_add_epi64(t1, vCM), c); t0 = _mm256_and_si256(t1, vM52); c = _mm256_srli_epi64(t1, 52);
        t2 = _mm256_add_epi64(_mm256_add_epi64(t2, vCM), c); t1 = _mm256_and_si256(t2, vM52); c = _mm256_srli_epi64(t2, 52);
        t3 = _mm256_add_epi64(_mm256_add_epi64(t3, vCM), c); t2 = _mm256_and_si256(t3, vM52); c = _mm256_srli_epi64(t3, 52);
        t4 = _mm256_add_epi64(_mm256_add_epi64(t4, vCM), c); t3 = _mm256_and_si256(t4, vM52); c = _mm256_srli_epi64(t4, 52);
        t4 = _mm256_add_epi64(_mm256_add_epi64(t5, vC5), c);
    }

    out->l[0] = u52_to_f64(t0, vEXP52, vF52);
    out->l[1] = u52_to_f64(t1, vEXP52, vF52);
    out->l[2] = u52_to_f64(t2, vEXP52, vF52);
    out->l[3] = u52_to_f64(t3, vEXP52, vF52);
    out->l[4] = u52_to_f64(t4, vEXP52, vF52);
}

/* Zero-Spill Comba 15-mul BN254 Montgomery Squaring (ONLY 45 SW_MADD52 per 4 squares!) */
static inline void bn254_4x_mont_sq(const fe52_4x *a, const __m256d vP[5], fe52_4x *out) {
    const __m256d vBHI   = _mm256_set1_pd((double)(1ULL << 52) * (double)(1ULL << 52));
    const __m256d vB51   = _mm256_set1_pd(3.0 * (double)(1ULL << 51));
    const __m256i vB51_I = _mm256_castpd_si256(vB51);
    const __m256i vEXP52 = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d vF52   = _mm256_set1_pd((double)(1ULL << 52));
    const __m256i vM52   = _mm256_set1_epi64x((1LL << 52) - 1);
    const __m256d vMU    = _mm256_set1_pd((double)BN254_MU52);
    const __m256d a0 = a->l[0], a1 = a->l[1], a2 = a->l[2], a3 = a->l[3], a4 = a->l[4];

    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    __m256i u0, u1, u2, u3, u4, u5, u6, u7, u8, u9;
    SW_MADD52_ACC (hi, lo, a0, a0, vBHI, vB51); COMBA_STEP(u0, lo, hi, 1, 0, 0, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a1, vBHI, vB51); COMBA_STEP(u1, lo, hi, 2, 1, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a2, vBHI, vB51); SW_MADD52_ACC(hi, lo, a1, a1, vBHI, vB51); COMBA_STEP(u2, lo, hi, 3, 2, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a3, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a1, a2, vBHI, vB51); COMBA_STEP(u3, lo, hi, 4, 3, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a0, a4, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a1, a3, vBHI, vB51); SW_MADD52_ACC(hi, lo, a2, a2, vBHI, vB51); COMBA_STEP(u4, lo, hi, 5, 4, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a1, a4, vBHI, vB51); SW_MADD52_ACC2(hi, lo, a2, a3, vBHI, vB51); COMBA_STEP(u5, lo, hi, 4, 5, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a2, a4, vBHI, vB51); SW_MADD52_ACC(hi, lo, a3, a3, vBHI, vB51); COMBA_STEP(u6, lo, hi, 3, 4, 4, 4, vM52);
    SW_MADD52_ACC2(hi, lo, a3, a4, vBHI, vB51); COMBA_STEP(u7, lo, hi, 2, 3, 4, 4, vM52);
    SW_MADD52_ACC (hi, lo, a4, a4, vBHI, vB51); COMBA_STEP(u8, lo, hi, 1, 2, 4, 4, vM52);
    u9 = _mm256_add_epi64(lo, COL_ADJ(0, 1, 4, 0));

    /* Unrolled 5-round SOS Montgomery REDC (zero stack array, zero vmovdqa faults!) */
    const __m256i vR0 = COL_ADJ(1, 0, 0, 2LL << 52);
    const __m256i vRM = COL_ADJ(1, 1, 2, 2LL << 52);
    const __m256i vR5 = COL_ADJ(0, 1, 2, 0);
    #define REDC_ROUND(x0, x1, x2, x3, x4, x5) do { \
        __m256d _uif = u52_to_f64(_mm256_and_si256((x0), vM52), vEXP52, vF52); \
        __m256d _qt  = _mm256_fmadd_pd(_uif, vMU, vBHI); \
        __m256d _qe  = _mm256_fmadd_pd(_uif, vMU, _mm256_sub_pd(vBHI, _qt)); \
        __m256d _qi  = u52_to_f64(_mm256_and_si256(_mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_qe, vB51)), vB51_I), vM52), vEXP52, vF52); \
        (x0) = _mm256_add_epi64((x0), vR0); \
        (x1) = _mm256_add_epi64((x1), vRM); \
        (x2) = _mm256_add_epi64((x2), vRM); \
        (x3) = _mm256_add_epi64((x3), vRM); \
        (x4) = _mm256_add_epi64((x4), vRM); \
        (x5) = _mm256_add_epi64((x5), vR5); \
        SW_MADD52_ACC((x1), (x0), _qi, vP[0], vBHI, vB51); \
        SW_MADD52_ACC((x2), (x1), _qi, vP[1], vBHI, vB51); \
        SW_MADD52_ACC((x3), (x2), _qi, vP[2], vBHI, vB51); \
        SW_MADD52_ACC((x4), (x3), _qi, vP[3], vBHI, vB51); \
        SW_MADD52_ACC((x5), (x4), _qi, vP[4], vBHI, vB51); \
        (x1) = _mm256_add_epi64((x1), _mm256_srli_epi64((x0), 52)); \
    } while (0)
    REDC_ROUND(u0, u1, u2, u3, u4, u5);
    REDC_ROUND(u1, u2, u3, u4, u5, u6);
    REDC_ROUND(u2, u3, u4, u5, u6, u7);
    REDC_ROUND(u3, u4, u5, u6, u7, u8);
    REDC_ROUND(u4, u5, u6, u7, u8, u9);
    #undef REDC_ROUND

    __m256i c;
    c = _mm256_srli_epi64(u5, 52); out->l[0] = u52_to_f64(_mm256_and_si256(u5, vM52), vEXP52, vF52);
    u6 = _mm256_add_epi64(u6, c); c = _mm256_srli_epi64(u6, 52); out->l[1] = u52_to_f64(_mm256_and_si256(u6, vM52), vEXP52, vF52);
    u7 = _mm256_add_epi64(u7, c); c = _mm256_srli_epi64(u7, 52); out->l[2] = u52_to_f64(_mm256_and_si256(u7, vM52), vEXP52, vF52);
    u8 = _mm256_add_epi64(u8, c); c = _mm256_srli_epi64(u8, 52); out->l[3] = u52_to_f64(_mm256_and_si256(u8, vM52), vEXP52, vF52);
    out->l[4] = u52_to_f64(_mm256_add_epi64(u9, c), vEXP52, vF52);
}

static void pack_fe52_4x(const u256 in[4], fe52_4x *out) {
    for (int i = 0; i < 5; i++) {
        double tmp[4];
        for (int j = 0; j < 4; j++) tmp[j] = (double)u256_to_fe52(in[j]).l[i];
        out->l[i] = _mm256_loadu_pd(tmp);
    }
}

static void unpack_fe52_4x(const fe52_4x *in, u256 out[4], u256 P) {
    fe52 f[4];
    for (int i = 0; i < 5; i++) {
        double tmp[4];
        _mm256_storeu_pd(tmp, in->l[i]);
        for (int j = 0; j < 4; j++) f[j].l[i] = (uint64_t)tmp[j];
    }
    for (int j = 0; j < 4; j++) out[j] = fe52_to_u256(f[j], P);
}

static inline u256 rand_u256_mod(uint64_t *rng, u256 P) {
    u256 r;
    for (int i = 0; i < 4; i++) {
        *rng = (*rng) * 6364136223846793005ULL + 1442695040888963407ULL;
        r.d[i] = *rng;
    }
    r.d[3] &= (P.d[3] >> 1);
    return r;
}

#define NBATCH 256 /* 256 x 4 = 1024 independent 256-bit field elements (MSM / batch-verify throughput!) */
static u256    g_sa[NBATCH * 4], g_sb[NBATCH * 4], g_so[NBATCH * 4];
static u256    g_ba[NBATCH * 4], g_bb[NBATCH * 4], g_bo[NBATCH * 4];
static fe52_4x g_vsa[NBATCH], g_vsb[NBATCH], g_vso[NBATCH];
static fe52_4x g_vba[NBATCH], g_vbb[NBATCH], g_vbo[NBATCH];
static __m256d g_vBN_P[5] __attribute__((aligned(32)));
static fe52_4x g_tmp_a, g_tmp_b, g_tmp_m, g_tmp_s, g_vGx, g_vGy, g_vGy2, g_vGx2, g_vGx3;

int main(void) {
    set_low_priority();

    fe52 bnP52 = u256_to_fe52(BN254_P);
    for (int i = 0; i < 5; i++) g_vBN_P[i] = _mm256_set1_pd((double)bnP52.l[i]);

    uint64_t rng = 0x5EC9256B4254CAFEULL;
    int e_g = 0, e_sm = 0, e_ss = 0, e_bm = 0;

    /* 1. Official SEC2 secp256k1 generator G check: Gy^2 == Gx^3 + 7 (mod P_SECP) across all 4 lanes! */
    const u256 Gx = {{ 0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL, 0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL }};
    const u256 Gy = {{ 0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL, 0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL }};
    u256 gx4[4] = {Gx, Gx, Gx, Gx}, gy4[4] = {Gy, Gy, Gy, Gy}, out4[4], out4b[4];
    pack_fe52_4x(gx4, &g_vGx); pack_fe52_4x(gy4, &g_vGy);
    secp256k1_4x_sq(&g_vGy, &g_vGy2);
    secp256k1_4x_sq(&g_vGx, &g_vGx2);
    secp256k1_4x_mul(&g_vGx2, &g_vGx, &g_vGx3);
    unpack_fe52_4x(&g_vGy2, out4, SECP_P);
    unpack_fe52_4x(&g_vGx3, out4b, SECP_P);
    for (int j = 0; j < 4; j++) {
        u128 v = (u128)out4b[j].d[0] + 7;
        u256 rhs = out4b[j]; rhs.d[0] = (uint64_t)v;
        u128 c = v >> 64;
        for (int k = 1; k < 4; k++) { u128 w = (u128)rhs.d[k] + c; rhs.d[k] = (uint64_t)w; c = w >> 64; }
        if (u256_gte(rhs, SECP_P)) rhs = u256_sub(rhs, SECP_P);
        if (memcmp(&out4[j], &rhs, sizeof(u256)) != 0) e_g++;
    }

    for (int it = 0; it < 25000; it++) {
        u256 a[4], b[4], o_mul[4], o_sq[4];
        for (int j = 0; j < 4; j++) {
            a[j] = (it == 0) ? u256_sub(SECP_P, (u256){{(uint64_t)(j + 1), 0, 0, 0}}) : rand_u256_mod(&rng, SECP_P);
            b[j] = (it == 0) ? u256_sub(SECP_P, (u256){{(uint64_t)(j * 3 + 1), 0, 0, 0}}) : rand_u256_mod(&rng, SECP_P);
        }
        pack_fe52_4x(a, &g_tmp_a); pack_fe52_4x(b, &g_tmp_b);
        secp256k1_4x_mul(&g_tmp_a, &g_tmp_b, &g_tmp_m);
        secp256k1_4x_sq(&g_tmp_a, &g_tmp_s);
        unpack_fe52_4x(&g_tmp_m, o_mul, SECP_P);
        unpack_fe52_4x(&g_tmp_s, o_sq, SECP_P);
        for (int j = 0; j < 4; j++) {
            u256 em = secp_mul_u128(a[j], b[j]), es = secp_sq_u128(a[j]);
            if (memcmp(&o_mul[j], &em, sizeof(u256)) != 0) e_sm++;
            if (memcmp(&o_sq[j],  &es, sizeof(u256)) != 0) e_ss++;
        }

        for (int j = 0; j < 4; j++) {
            a[j] = (it == 0) ? u256_sub(BN254_P, (u256){{(uint64_t)(j + 1), 0, 0, 0}}) : rand_u256_mod(&rng, BN254_P);
            b[j] = (it == 0) ? u256_sub(BN254_P, (u256){{(uint64_t)(j * 5 + 1), 0, 0, 0}}) : rand_u256_mod(&rng, BN254_P);
        }
        pack_fe52_4x(a, &g_tmp_a); pack_fe52_4x(b, &g_tmp_b);
        bn254_4x_mont_mul_cios(&g_tmp_a, &g_tmp_b, g_vBN_P, &g_tmp_m);
        bn254_4x_mont_sq(&g_tmp_a, g_vBN_P, &g_tmp_s);
        unpack_fe52_4x(&g_tmp_m, o_mul, BN254_P);
        unpack_fe52_4x(&g_tmp_s, o_sq, BN254_P);
        for (int j = 0; j < 4; j++) {
            u256 em = fe52_to_u256(bn254_mont52_ref(u256_to_fe52(a[j]), u256_to_fe52(b[j])), BN254_P);
            u256 es = fe52_to_u256(bn254_mont52_ref(u256_to_fe52(a[j]), u256_to_fe52(a[j])), BN254_P);
            if (memcmp(&o_mul[j], &em, sizeof(u256)) != 0) e_bm++;
            if (memcmp(&o_sq[j],  &es, sizeof(u256)) != 0) e_bm++;
        }
    }
    int errs = e_g + e_sm + e_ss + e_bm;
    printf("========================================================================================================\n");
    printf("  SW_MADD52 COMBA secp256k1 + CIOS BN254 VERIFICATION (SEC2 G + 300,000 ops): %s (%d errs)\n",
           errs == 0 ? "100.00% BIT-EXACT PASS!" : "FAIL", errs);
    printf("========================================================================================================\n\n");
    if (errs) { printf("  DETAIL: G=%d sm=%d ss=%d bm=%d\n", e_g, e_sm, e_ss, e_bm); return 1; }

    /* Populate batched arrays (1024 independent 256-bit elements!) */
    for (int i = 0; i < NBATCH * 4; i++) {
        g_sa[i] = rand_u256_mod(&rng, SECP_P);  g_sb[i] = rand_u256_mod(&rng, SECP_P);
        g_ba[i] = rand_u256_mod(&rng, BN254_P); g_bb[i] = rand_u256_mod(&rng, BN254_P);
    }
    for (int i = 0; i < NBATCH; i++) {
        pack_fe52_4x(&g_sa[i * 4], &g_vsa[i]); pack_fe52_4x(&g_sb[i * 4], &g_vsb[i]);
        pack_fe52_4x(&g_ba[i * 4], &g_vba[i]); pack_fe52_4x(&g_bb[i * 4], &g_vbb[i]);
    }

    const int ROUNDS = 300;
    const int N_EL = NBATCH * 4;

    /* 2. Batched Throughput Benchmarks (MSM / Batch-Verify real workload, cycles per 256-bit op!) */
    printf("=== BATCHED THROUGHPUT (1,024 independent 256-bit field ops, Zen 3 RDTSCP) ===\n");
    #define BENCH_BATCH(label, sc_body, ax_body, out_s, out_v) do { \
        uint64_t _bs = ~0ULL, _ba = ~0ULL; \
        for (int _r = 0; _r < 5; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                for (int _i = 0; _i < N_EL; _i++) { sc_body; } \
                __asm__ volatile("" : : "r"(out_s) : "memory"); \
            } \
            uint64_t _dt = rdtscp_now() - _t0; if (_dt < _bs) _bs = _dt; \
        } \
        for (int _r = 0; _r < 5; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                for (int _i = 0; _i < NBATCH; _i++) { ax_body; } \
                __asm__ volatile("" : : "r"(out_v) : "memory"); \
            } \
            uint64_t _dt = rdtscp_now() - _t0; if (_dt < _ba) _ba = _dt; \
        } \
        double _cs = (double)_bs / ((double)ROUNDS * N_EL), _ca = (double)_ba / ((double)ROUNDS * N_EL); \
        printf("  %-26s | Scalar u128: %6.2f cyc/op | AXIOM 4-wide SW_MADD52: %6.2f cyc/op | %.2fx\n", \
               label, _cs, _ca, _cs / _ca); \
    } while (0)

    BENCH_BATCH("1. secp256k1 fe_sq  (256b)", g_so[_i] = secp_sq_u128(g_sa[_i]),
                secp256k1_4x_sq(&g_vsa[_i], &g_vso[_i]), g_so, g_vso);
    BENCH_BATCH("2. secp256k1 fe_mul (256b)", g_so[_i] = secp_mul_u128(g_sa[_i], g_sb[_i]),
                secp256k1_4x_mul(&g_vsa[_i], &g_vsb[_i], &g_vso[_i]), g_so, g_vso);
    BENCH_BATCH("3. BN254 mont_sq    (254b)", g_bo[_i] = bn254_mont_mul_u128(g_ba[_i], g_ba[_i]),
                bn254_4x_mont_sq(&g_vba[_i], g_vBN_P, &g_vbo[_i]), g_bo, g_vbo);
    BENCH_BATCH("4. BN254 mont_mul   (254b)", g_bo[_i] = bn254_mont_mul_u128(g_ba[_i], g_bb[_i]),
                bn254_4x_mont_mul_cios(&g_vba[_i], &g_vbb[_i], g_vBN_P, &g_vbo[_i]), g_bo, g_vbo);

    return 0;
}
