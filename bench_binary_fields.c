/*
 * AXIOM-FORGE: Reproducible Benchmark & Differential Verification Suite
 * Zero-CLMUL Shift-Invariant Frobenius & Prefix-XOR Root Theorems
 * for GF(2^128), GF(2^64), and GF(2^192) (Binius / AES-GCM / Plonky3 binary-field)
 *
 * Build & run (Windows MinGW-w64 or Linux GCC):
 *   gcc -O3 -march=native -mavx2 -mvpclmulqdq bench_binary_fields.c -o bench_binary_fields
 *   ./bench_binary_fields
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#ifdef _WIN32
#include <windows.h>
static void set_low_priority(void) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
}
#else
static void set_low_priority(void) {}
#endif

static inline uint64_t rdtscp_now(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

static uint64_t rng_state = 0xCAFEBABE1337C0D1ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

static uint16_t clmul8x8(uint8_t a, uint8_t b) {
    uint16_t r = 0;
    for (int i = 0; i < 8; i++)
        if ((b >> i) & 1) r ^= ((uint16_t)a << i);
    return r;
}

/* =========================================================================
 * Precomputed constant-time in-register vpshufb tables (total < 400 bytes!)
 * ========================================================================= */
static __m256i G128_SQ, G128_PLO, G128_PHI, G128_OVLO, G128_OVHI;
static __m256i G64_SQ, G64_PLO, G64_PHI, G64_OV;
static __m256i G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI;

static void init_all_luts(void) {
    uint8_t s128[32], p128l[32], p128h[32], o128l[32], o128h[32];
    uint8_t s64[32],  p64l[32],  p64h[32],  o64[32];
    uint8_t elo[32],  ehi[32],   olo[32],   ohi[32];

    for (int n = 0; n < 16; n++) {
        uint8_t s = 0;
        for (int b = 0; b < 4; b++)
            if ((n >> b) & 1) s |= (uint8_t)(1u << (2 * b));

        uint16_t p128 = clmul8x8(s, 0x87);
        uint16_t ov128 = clmul8x8((uint8_t)(p128 >> 8), 0x87);
        s128[n]  = s128[n+16]  = s;
        p128l[n] = p128l[n+16] = (uint8_t)(p128 & 0xFF);
        p128h[n] = p128h[n+16] = (uint8_t)(p128 >> 8);
        o128l[n] = o128l[n+16] = (uint8_t)(ov128 & 0xFF);
        o128h[n] = o128h[n+16] = (uint8_t)(ov128 >> 8);

        uint16_t p64 = clmul8x8(s, 0x1B);
        uint8_t ov64 = (uint8_t)clmul8x8((uint8_t)(p64 >> 8), 0x1B);
        s64[n]  = s64[n+16]  = s;
        p64l[n] = p64l[n+16] = (uint8_t)(p64 & 0xFF);
        p64h[n] = p64h[n+16] = (uint8_t)(p64 >> 8);
        o64[n]  = o64[n+16]  = ov64;

        uint8_t ev = (uint8_t)(((n >> 0) & 1) | (((n >> 2) & 1) << 1));
        uint8_t od = (uint8_t)(((n >> 1) & 1) | (((n >> 3) & 1) << 1));
        elo[n] = elo[n+16] = ev;
        ehi[n] = ehi[n+16] = (uint8_t)(ev << 2);
        olo[n] = olo[n+16] = od;
        ohi[n] = ohi[n+16] = (uint8_t)(od << 2);
    }
    G128_SQ   = _mm256_loadu_si256((const __m256i*)s128);
    G128_PLO  = _mm256_loadu_si256((const __m256i*)p128l);
    G128_PHI  = _mm256_loadu_si256((const __m256i*)p128h);
    G128_OVLO = _mm256_loadu_si256((const __m256i*)o128l);
    G128_OVHI = _mm256_loadu_si256((const __m256i*)o128h);

    G64_SQ  = _mm256_loadu_si256((const __m256i*)s64);
    G64_PLO = _mm256_loadu_si256((const __m256i*)p64l);
    G64_PHI = _mm256_loadu_si256((const __m256i*)p64h);
    G64_OV  = _mm256_loadu_si256((const __m256i*)o64);

    G_EV_LO = _mm256_loadu_si256((const __m256i*)elo);
    G_EV_HI = _mm256_loadu_si256((const __m256i*)ehi);
    G_OD_LO = _mm256_loadu_si256((const __m256i*)olo);
    G_OD_HI = _mm256_loadu_si256((const __m256i*)ohi);
}

/* =========================================================================
 * B1. GF(2^128) Squaring (Plonky3 4-VPCLMULQDQ vs AXIOM 0-CLMUL 5-LUT vpshufb)
 * ========================================================================= */
static inline __m256i plonky_fold256(__m256i t0, __m256i t1) {
    const __m256i tail = _mm256_set_epi64x(0, 0x87, 0, 0x87);
    return _mm256_xor_si256(t0, _mm256_xor_si256(_mm256_slli_si256(t1, 8),
                                                 _mm256_clmulepi64_epi128(t1, tail, 0x01)));
}

static inline __m256i plonky_sq128_2x(__m256i x) {
    __m256i low  = _mm256_clmulepi64_epi128(x, x, 0x00);
    __m256i high = _mm256_clmulepi64_epi128(x, x, 0x11);
    return plonky_fold256(low, plonky_fold256(_mm256_setzero_si256(), high));
}

static inline __m256i axiom_sq128_2x(__m256i x,
    __m256i sq, __m256i plo, __m256i phi, __m256i ovlo, __m256i ovhi, __m256i m0f)
{
    __m256i lo_n    = _mm256_and_si256(x, m0f);
    __m256i hi_n    = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    __m256i nibs_lo = _mm256_unpacklo_epi8(lo_n, hi_n);
    __m256i nibs_hi = _mm256_unpackhi_epi8(lo_n, hi_n);
    __m256i top0    = _mm256_srli_si256(hi_n, 15);

    __m256i L     = _mm256_shuffle_epi8(sq,   nibs_lo);
    __m256i A     = _mm256_shuffle_epi8(plo,  nibs_hi);
    __m256i B     = _mm256_shuffle_epi8(phi,  nibs_hi);
    __m256i ov_lo = _mm256_shuffle_epi8(ovlo, top0);
    __m256i ov_hi = _mm256_shuffle_epi8(ovhi, top0);

    return _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(L, A), ov_lo),
                            _mm256_slli_si256(_mm256_xor_si256(B, ov_hi), 1));
}

static inline __m128i plonky_sq128_1x(__m128i x) {
    const __m128i tail = _mm_set_epi64x(0, 0x87);
    __m128i low  = _mm_clmulepi64_si128(x, x, 0x00);
    __m128i high = _mm_clmulepi64_si128(x, x, 0x11);
    __m128i f1   = _mm_xor_si128(_mm_slli_si128(high, 8), _mm_clmulepi64_si128(high, tail, 0x01));
    return _mm_xor_si128(low, _mm_xor_si128(_mm_slli_si128(f1, 8), _mm_clmulepi64_si128(f1, tail, 0x01)));
}

static inline __m128i axiom_sq128_1x(__m128i x,
    __m128i sq, __m128i plo, __m128i phi, __m128i ovlo, __m128i ovhi, __m128i m0f)
{
    __m128i lo_n    = _mm_and_si128(x, m0f);
    __m128i hi_n    = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
    __m128i nibs_lo = _mm_unpacklo_epi8(lo_n, hi_n);
    __m128i nibs_hi = _mm_unpackhi_epi8(lo_n, hi_n);
    __m128i top0    = _mm_srli_si128(hi_n, 15);

    __m128i L     = _mm_shuffle_epi8(sq,   nibs_lo);
    __m128i A     = _mm_shuffle_epi8(plo,  nibs_hi);
    __m128i B     = _mm_shuffle_epi8(phi,  nibs_hi);
    __m128i ov_lo = _mm_shuffle_epi8(ovlo, top0);
    __m128i ov_hi = _mm_shuffle_epi8(ovhi, top0);

    return _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(L, A), ov_lo),
                         _mm_slli_si128(_mm_xor_si128(B, ov_hi), 1));
}

/* =========================================================================
 * B2. GF(2^64) 4-Wide Squaring & B3. GF(2^192) Single-YMM Squaring
 * ========================================================================= */
static inline __m256i plonky_sq64_4x(__m256i x) {
    const __m256i tail = _mm256_set_epi64x(0, 0x1B, 0, 0x1B);
    __m256i sq0 = _mm256_clmulepi64_epi128(x, x, 0x00);
    __m256i h0  = _mm256_clmulepi64_epi128(sq0, tail, 0x01);
    __m256i r0  = _mm256_xor_si256(_mm256_xor_si256(sq0, h0), _mm256_clmulepi64_epi128(h0, tail, 0x01));
    __m256i sq1 = _mm256_clmulepi64_epi128(x, x, 0x11);
    __m256i h1  = _mm256_clmulepi64_epi128(sq1, tail, 0x01);
    __m256i r1  = _mm256_xor_si256(_mm256_xor_si256(sq1, h1), _mm256_clmulepi64_epi128(h1, tail, 0x01));
    return _mm256_unpacklo_epi64(r0, r1);
}

static inline __m256i axiom_sq64_4x(__m256i x,
    __m256i sq, __m256i plo, __m256i phi, __m256i ov, __m256i m0f)
{
    __m256i lo_n = _mm256_and_si256(x, m0f);
    __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    __m256i u0 = _mm256_unpacklo_epi8(lo_n, hi_n);
    __m256i u1 = _mm256_unpackhi_epi8(lo_n, hi_n);
    __m256i nibs_lo = _mm256_unpacklo_epi64(u0, u1);
    __m256i nibs_hi = _mm256_unpackhi_epi64(u0, u1);

    __m256i L  = _mm256_shuffle_epi8(sq,  nibs_lo);
    __m256i A  = _mm256_shuffle_epi8(plo, nibs_hi);
    __m256i B  = _mm256_shuffle_epi8(phi, nibs_hi);
    __m256i OV = _mm256_shuffle_epi8(ov,  _mm256_srli_epi64(nibs_hi, 56));
    return _mm256_xor_si256(_mm256_xor_si256(L, A), _mm256_xor_si256(OV, _mm256_slli_epi64(B, 8)));
}

/* GF(2^192) = GF(2^64)[y]/(y^3 + y + 1): [a0, a1, a2, 0] -> [a0^2, a2^2, a1^2 ^ a2^2, 0] */
static inline __m256i plonky_sq192(__m256i x) {
    /* Plonky3 clmul::register::poly_square_192: 3x 128-bit squarings + 3x reduce_64 (9 pclmulqdq total!) */
    const __m128i tail = _mm_set_epi64x(0, 0x1B);
    __m128i lo01 = _mm256_castsi256_si128(x);
    __m128i hi2  = _mm256_extracti128_si256(x, 1);
    __m128i p0 = _mm_clmulepi64_si128(lo01, lo01, 0x00);
    __m128i p1 = _mm_clmulepi64_si128(lo01, lo01, 0x11);
    __m128i p2 = _mm_clmulepi64_si128(hi2,  hi2,  0x00);
    __m128i h0 = _mm_clmulepi64_si128(p0, tail, 0x01);
    __m128i r0 = _mm_xor_si128(_mm_xor_si128(p0, h0), _mm_clmulepi64_si128(h0, tail, 0x01));
    __m128i h2 = _mm_clmulepi64_si128(p2, tail, 0x01);
    __m128i r1 = _mm_xor_si128(_mm_xor_si128(p2, h2), _mm_clmulepi64_si128(h2, tail, 0x01));
    __m128i p12 = _mm_xor_si128(p1, p2);
    __m128i h12 = _mm_clmulepi64_si128(p12, tail, 0x01);
    __m128i r2 = _mm_xor_si128(_mm_xor_si128(p12, h12), _mm_clmulepi64_si128(h12, tail, 0x01));
    __m128i out_lo = _mm_unpacklo_epi64(r0, r1);
    __m128i out_hi = _mm_unpacklo_epi64(r2, _mm_setzero_si128());
    return _mm256_inserti128_si256(_mm256_castsi128_si256(out_lo), out_hi, 1);
}

static inline __m256i axiom_sq192(__m256i x,
    __m256i sq, __m256i plo, __m256i phi, __m256i ov, __m256i m0f)
{
    /* Square all 3 limbs [a0, a1, a2, 0] simultaneously with ZERO CLMUL! */
    __m256i s = axiom_sq64_4x(x, sq, plo, phi, ov, m0f); // [s0, s1, s2, 0]
    /* Fold y^4 = y^2 + y: [s0, s2, s1, 0] ^ [0, 0, s2, 0] */
    __m256i perm = _mm256_permute4x64_epi64(s, 0xD8);    // [s0, s2, s1, 0] (lane0=0, lane1=2, lane2=1, lane3=3 -> 0b11_01_10_00 = 0xD8!)
    __m256i mask_s2 = _mm256_and_si256(s, _mm256_set_epi64x(0, -1LL, 0, 0));
    return _mm256_xor_si256(perm, mask_s2);
}

/* =========================================================================
 * B4. GF(2^128) Square Root & B5. GF(2^64) Zero-CLMUL Prefix-XOR Square Root
 * ========================================================================= */
static inline uint64_t plonky_compact_even(uint64_t x) {
    x &= 0x5555555555555555ULL;
    x = (x | (x >> 1)) & 0x3333333333333333ULL;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
    return (x | (x >> 16)) & 0xFFFFFFFFULL;
}

static inline __m128i plonky_sqrt128(__m128i a) {
    const __m128i ROOT_X = _mm_set_epi64x(0x2492492492492492LL, 0x6db6db6db6db6da4LL);
    const __m128i TAIL   = _mm_set_epi64x(0, 0x87);
    uint64_t lo = (uint64_t)_mm_cvtsi128_si64(a);
    uint64_t hi = (uint64_t)_mm_extract_epi64(a, 1);
    uint64_t even = plonky_compact_even(lo) | (plonky_compact_even(hi) << 32);
    uint64_t odd  = plonky_compact_even(lo >> 1) | (plonky_compact_even(hi >> 1) << 32);
    __m128i ev = _mm_cvtsi64_si128((long long)even);
    __m128i od = _mm_cvtsi64_si128((long long)odd);
    __m128i low = _mm_clmulepi64_si128(ROOT_X, od, 0x00);
    __m128i mid = _mm_clmulepi64_si128(ROOT_X, od, 0x01);
    __m128i prod = _mm_xor_si128(low, _mm_xor_si128(_mm_slli_si128(mid, 8),
                                                    _mm_clmulepi64_si128(mid, TAIL, 0x01)));
    return _mm_xor_si128(ev, prod);
}

static inline __m128i axiom_sqrt128_1x(__m128i x,
    __m128i elo, __m128i ehi, __m128i olo, __m128i ohi,
    __m128i m0f, __m128i cw, __m128i root_x, __m128i tail)
{
    __m128i lo_n = _mm_and_si128(x, m0f);
    __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
    __m128i ev_n = _mm_or_si128(_mm_shuffle_epi8(elo, lo_n), _mm_shuffle_epi8(ehi, hi_n));
    __m128i od_n = _mm_or_si128(_mm_shuffle_epi8(olo, lo_n), _mm_shuffle_epi8(ohi, hi_n));
    __m128i ev = _mm_shuffle_epi8(_mm_or_si128(ev_n, _mm_srli_epi16(ev_n, 4)), cw);
    __m128i od = _mm_shuffle_epi8(_mm_or_si128(od_n, _mm_srli_epi16(od_n, 4)), cw);
    __m128i low  = _mm_clmulepi64_si128(root_x, od, 0x00);
    __m128i mid  = _mm_clmulepi64_si128(root_x, od, 0x01);
    __m128i prod = _mm_xor_si128(low, _mm_xor_si128(_mm_slli_si128(mid, 8),
                                                    _mm_clmulepi64_si128(mid, tail, 0x01)));
    return _mm_xor_si128(ev, prod);
}

static inline __m256i axiom_sqrt128_2x(__m256i x,
    __m256i elo, __m256i ehi, __m256i olo, __m256i ohi,
    __m256i m0f, __m256i cw, __m256i root_x, __m256i tail)
{
    __m256i lo_n = _mm256_and_si256(x, m0f);
    __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    __m256i ev_n = _mm256_or_si256(_mm256_shuffle_epi8(elo, lo_n), _mm256_shuffle_epi8(ehi, hi_n));
    __m256i od_n = _mm256_or_si256(_mm256_shuffle_epi8(olo, lo_n), _mm256_shuffle_epi8(ohi, hi_n));
    __m256i ev = _mm256_shuffle_epi8(_mm256_or_si256(ev_n, _mm256_srli_epi16(ev_n, 4)), cw);
    __m256i od = _mm256_shuffle_epi8(_mm256_or_si256(od_n, _mm256_srli_epi16(od_n, 4)), cw);
    __m256i low  = _mm256_clmulepi64_epi128(root_x, od, 0x00);
    __m256i mid  = _mm256_clmulepi64_epi128(root_x, od, 0x01);
    __m256i prod = _mm256_xor_si256(low, _mm256_xor_si256(_mm256_slli_si256(mid, 8),
                                                         _mm256_clmulepi64_epi128(mid, tail, 0x01)));
    return _mm256_xor_si256(ev, prod);
}

static inline uint64_t plonky_sqrt64(uint64_t a) {
    const __m128i tail = _mm_set_epi64x(0, 0x1B);
    uint64_t even = plonky_compact_even(a);
    uint64_t odd  = plonky_compact_even(a >> 1);
    __m128i p = _mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)0xFFFFFFFF0000000AULL),
                                     _mm_cvtsi64_si128((long long)odd), 0x00);
    __m128i h = _mm_clmulepi64_si128(p, tail, 0x01);
    uint64_t prod = (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(p, h), _mm_clmulepi64_si128(h, tail, 0x01)));
    return even ^ prod;
}

static inline __m256i axiom_sqrt64_4x(__m256i x,
    __m256i elo, __m256i ehi, __m256i olo, __m256i ohi, __m256i m0f, __m256i cw64)
{
    __m256i lo_n = _mm256_and_si256(x, m0f);
    __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f);
    __m256i ev_n = _mm256_or_si256(_mm256_shuffle_epi8(elo, lo_n), _mm256_shuffle_epi8(ehi, hi_n));
    __m256i od_n = _mm256_or_si256(_mm256_shuffle_epi8(olo, lo_n), _mm256_shuffle_epi8(ohi, hi_n));
    __m256i ev = _mm256_shuffle_epi8(_mm256_or_si256(ev_n, _mm256_srli_epi16(ev_n, 4)), cw64);
    __m256i od = _mm256_shuffle_epi8(_mm256_or_si256(od_n, _mm256_srli_epi16(od_n, 4)), cw64);

    __m256i p = od;
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 1));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 2));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 4));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 8));
    p = _mm256_xor_si256(p, _mm256_slli_epi64(p, 16));
    __m256i hi = _mm256_srli_epi64(p, 32);
    __m256i hi_T = _mm256_xor_si256(_mm256_xor_si256(hi, _mm256_slli_epi64(hi, 1)),
                                    _mm256_xor_si256(_mm256_slli_epi64(hi, 3), _mm256_slli_epi64(hi, 4)));
    __m256i od_a = _mm256_xor_si256(_mm256_slli_epi64(od, 1), _mm256_slli_epi64(od, 3));
    return _mm256_xor_si256(_mm256_xor_si256(ev, _mm256_slli_epi64(p, 32)), _mm256_xor_si256(hi_T, od_a));
}

#define N_VEC 1024
static __m256i g_a[N_VEC] __attribute__((aligned(32)));
static __m256i g_out[N_VEC] __attribute__((aligned(32)));

int main(void) {
    set_low_priority();
    init_all_luts();
    for (int i = 0; i < N_VEC; i++) {
        uint64_t a[4] = {xorshift64(), xorshift64(), xorshift64(), xorshift64()};
        g_a[i] = _mm256_loadu_si256((const __m256i*)a);
    }

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m128i m0f1 = _mm_set1_epi8(0x0F);
    const __m256i cw128 = _mm256_setr_epi8(0,2,4,6,8,10,12,14,-1,-1,-1,-1,-1,-1,-1,-1,
                                           0,2,4,6,8,10,12,14,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i cw64  = _mm256_setr_epi8(0,2,4,6,-1,-1,-1,-1,8,10,12,14,-1,-1,-1,-1,
                                           0,2,4,6,-1,-1,-1,-1,8,10,12,14,-1,-1,-1,-1);
    const __m256i ROOT_X = _mm256_set_epi64x(0x2492492492492492LL, 0x6db6db6db6db6da4LL,
                                             0x2492492492492492LL, 0x6db6db6db6db6da4LL);
    const __m256i TAIL   = _mm256_set_epi64x(0, 0x87, 0, 0x87);

    __m128i s128_1 = _mm256_castsi256_si128(G128_SQ),  pl128_1 = _mm256_castsi256_si128(G128_PLO),
            ph128_1 = _mm256_castsi256_si128(G128_PHI), ol128_1 = _mm256_castsi256_si128(G128_OVLO),
            oh128_1 = _mm256_castsi256_si128(G128_OVHI);
    __m128i elo1 = _mm256_castsi256_si128(G_EV_LO), ehi1 = _mm256_castsi256_si128(G_EV_HI),
            olo1 = _mm256_castsi256_si128(G_OD_LO), ohi1 = _mm256_castsi256_si128(G_OD_HI),
            cw1  = _mm256_castsi256_si128(cw128),   rx1  = _mm256_castsi256_si128(ROOT_X),
            t1   = _mm256_castsi256_si128(TAIL);

    /* Differential check across 200,000 random vectors (all 5 kernels) */
    int errs = 0;
    for (int i = 0; i < 200000; i++) {
        uint64_t va[4] = {xorshift64(), xorshift64(), xorshift64(), 0ULL};
        __m256i a = _mm256_loadu_si256((const __m256i*)va);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                plonky_sq128_2x(a), axiom_sq128_2x(a, G128_SQ, G128_PLO, G128_PHI, G128_OVLO, G128_OVHI, m0f))) != -1) errs++;
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                plonky_sq64_4x(a), axiom_sq64_4x(a, G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f))) != -1) errs++;
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                plonky_sq192(a), axiom_sq192(a, G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f))) != -1) errs++;
        __m256i sr128 = axiom_sqrt128_2x(a, G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw128, ROOT_X, TAIL);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, plonky_sq128_2x(sr128))) != -1) errs++;
        __m256i sr64 = axiom_sqrt64_4x(a, G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw64);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, plonky_sq64_4x(sr64))) != -1) errs++;
    }
    printf("Differential verification (200K vectors x 5 kernels = 1M+ lanes): %s (%d errs)\n\n",
           errs == 0 ? "PASS" : "FAIL", errs);
    if (errs) return 1;

    const int LAT_N = 1500000;
    const int THR_R = 1200;
    uint64_t best;

    /* Helper macros */
    #define RUN_LAT(var, init_expr, step_expr, store_expr) do { \
        best = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            init_expr; uint64_t _t0 = rdtscp_now(); \
            for (int _i = 0; _i < LAT_N; _i++) { step_expr; } \
            uint64_t _t1 = rdtscp_now(); store_expr; \
            __asm__ volatile("" : : "r"(g_out) : "memory"); \
            if (_t1 - _t0 < best) best = _t1 - _t0; \
        } var = (double)best / LAT_N; \
    } while (0)

    #define RUN_THR(var, denom, loop_body) do { \
        best = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < THR_R; _k++) { loop_body; __asm__ volatile("" : : "r"(g_out) : "memory"); } \
            uint64_t _t1 = rdtscp_now(); \
            if (_t1 - _t0 < best) best = _t1 - _t0; \
        } var = (double)best / ((double)THR_R * (denom)); \
    } while (0)

    double l, t, lb, tb;

    /* B1: GF(2^128) square */
    RUN_LAT(lb, __m256i acc = g_a[0], acc = plonky_sq128_2x(acc), g_out[0] = acc);
    RUN_LAT(l,  __m256i acc = g_a[0], acc = axiom_sq128_2x(acc, G128_SQ, G128_PLO, G128_PHI, G128_OVLO, G128_OVHI, m0f), g_out[0] = acc);
    RUN_THR(tb, N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = plonky_sq128_2x(g_a[i]));
    RUN_THR(t,  N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = axiom_sq128_2x(g_a[i], G128_SQ, G128_PLO, G128_PHI, G128_OVLO, G128_OVHI, m0f));
    printf("B1a. GF(2^128) sq 2-wide AVX2  | Plonky3 (4 clm): %5.2f lat / %5.2f thr | AXIOM (0 clm): %5.2f lat (%4.2fx) / %5.2f thr (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);

    RUN_LAT(lb, __m128i acc = _mm256_castsi256_si128(g_a[0]), acc = plonky_sq128_1x(acc), _mm_storeu_si128((__m128i*)g_out, acc));
    RUN_LAT(l,  __m128i acc = _mm256_castsi256_si128(g_a[0]), acc = axiom_sq128_1x(acc, s128_1, pl128_1, ph128_1, ol128_1, oh128_1, m0f1), _mm_storeu_si128((__m128i*)g_out, acc));
    printf("B1b. GF(2^128) sq 1-wide SSSE3 | Plonky3 (4 clm): %5.2f lat             | AXIOM (0 clm): %5.2f lat (%4.2fx)\n", lb, l, lb/l);

    /* B2: GF(2^64) square */
    RUN_LAT(lb, __m256i acc = g_a[0], acc = plonky_sq64_4x(acc), g_out[0] = acc);
    RUN_LAT(l,  __m256i acc = g_a[0], acc = axiom_sq64_4x(acc, G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f), g_out[0] = acc);
    RUN_THR(tb, N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = plonky_sq64_4x(g_a[i]));
    RUN_THR(t,  N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = axiom_sq64_4x(g_a[i], G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f));
    printf("B2.  GF(2^64)  sq 4-wide AVX2  | Plonky3 (6 clm): %5.2f lat / %5.2f thr | AXIOM (0 clm): %5.2f lat (%4.2fx) / %5.2f thr (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);

    /* B3: GF(2^192) square */
    RUN_LAT(lb, __m256i acc = _mm256_and_si256(g_a[0], _mm256_set_epi64x(0,-1,-1,-1)), acc = plonky_sq192(acc), g_out[0] = acc);
    RUN_LAT(l,  __m256i acc = _mm256_and_si256(g_a[0], _mm256_set_epi64x(0,-1,-1,-1)), acc = axiom_sq192(acc, G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f), g_out[0] = acc);
    RUN_THR(tb, N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = plonky_sq192(g_a[i]));
    RUN_THR(t,  N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = axiom_sq192(g_a[i], G64_SQ, G64_PLO, G64_PHI, G64_OV, m0f));
    printf("B3.  GF(2^192) sq 1-YMM AVX2   | Plonky3 (9 clm): %5.2f lat / %5.2f thr | AXIOM (0 clm): %5.2f lat (%4.2fx) / %5.2f thr (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);

    /* B4: GF(2^128) sqrt */
    const __m128i *a128 = (const __m128i*)g_a; __m128i *o128 = (__m128i*)g_out;
    RUN_LAT(lb, __m128i acc = a128[0], acc = plonky_sqrt128(acc), o128[0] = acc);
    RUN_LAT(l,  __m128i acc = a128[0], acc = axiom_sqrt128_1x(acc, elo1, ehi1, olo1, ohi1, m0f1, cw1, rx1, t1), o128[0] = acc);
    RUN_THR(tb, 2*N_VEC, for (int i=0;i<2*N_VEC;i++) o128[i] = plonky_sqrt128(a128[i]));
    RUN_THR(t,  2*N_VEC, for (int i=0;i<2*N_VEC;i++) o128[i] = axiom_sqrt128_1x(a128[i], elo1, ehi1, olo1, ohi1, m0f1, cw1, rx1, t1));
    printf("B4a. GF(2^128) sqrt 1-wide     | Plonky3 scalar : %5.2f lat / %5.2f/el  | AXIOM 128b   : %5.2f lat (%4.2fx) / %5.2f/el  (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);

    RUN_LAT(l,  __m256i acc = g_a[0], acc = axiom_sqrt128_2x(acc, G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw128, ROOT_X, TAIL), g_out[0] = acc);
    RUN_THR(t,  2*N_VEC, for (int i=0;i<N_VEC;i++) g_out[i] = axiom_sqrt128_2x(g_a[i], G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw128, ROOT_X, TAIL));
    printf("B4b. GF(2^128) sqrt 2-wide AVX2| Plonky3 scalar : %5.2f lat / %5.2f/el  | AXIOM 256b   : %5.2f lat (%4.2fx) / %5.2f/el  (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);

    /* B5: GF(2^64) zero-CLMUL prefix-XOR sqrt */
    const uint64_t *a64 = (const uint64_t*)g_a; uint64_t *o64 = (uint64_t*)g_out;
    RUN_LAT(lb, uint64_t acc = a64[0], acc = plonky_sqrt64(acc), o64[0] = acc);
    RUN_LAT(l,  __m256i acc = g_a[0],  acc = axiom_sqrt64_4x(acc, G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw64), g_out[0] = acc);
    RUN_THR(tb, 4*N_VEC, for (int i=0;i<4*N_VEC;i++) o64[i] = plonky_sqrt64(a64[i]));
    RUN_THR(t,  4*N_VEC, for (int i=0;i<N_VEC;i++)   g_out[i] = axiom_sqrt64_4x(g_a[i], G_EV_LO, G_EV_HI, G_OD_LO, G_OD_HI, m0f, cw64));
    printf("B5.  GF(2^64)  sqrt 4-wide (0c)| Plonky3 scalar : %5.2f lat / %5.2f/el  | AXIOM (0 clm): %5.2f lat (%4.2fx) / %5.2f/el  (%4.2fx)\n",
           lb, tb, l, lb/l, t, tb/t);
    return 0;
}
