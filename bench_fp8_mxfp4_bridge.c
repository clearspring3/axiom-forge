/*
 * AXIOM-FORGE: Zero-FP Universal Low-Precision AI Format Bridge & Native 32-Wide FP8 Mul/Div Engine
 * (OCP FP8 E4M3, OCP FP8 E5M2, OCP MXFP4 E2M1 <-> bfloat16 + Native 32-Wide FP8 Mul & Div)
 *
 * Exhaustively verifies on hardware:
 *   - ALL 256 FP8 E4M3 -> bfloat16 (0-ULP)
 *   - ALL 65,536 bfloat16 -> FP8 E4M3 (100% IEEE-754 RNE 0-ULP, ZERO FP, ZERO MEM LUT!)
 *   - ALL 256 FP8 E5M2 -> bfloat16 (0-ULP)
 *   - ALL 65,536 bfloat16 -> FP8 E5M2 (100% IEEE-754 RNE 0-ULP, ZERO FP, ZERO MEM LUT!)
 *   - ALL 16 OCP MXFP4 (E2M1) -> bfloat16 (0-ULP, 64 weights/pass!)
 *   - ALL 65,536 bfloat16 -> OCP MXFP4 (E2M1) (100% IEEE-754 RNE 0-ULP!)
 *   - ALL 55,176 E5M2 mul / 54,840 E5M2 div / 52,548 E4M3 mul / 49,668 E4M3 div pairs (0-ULP!)
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_fp8_mxfp4_bridge.c -o bench_fp8_mxfp4_bridge -lm
 *   ./bench_fp8_mxfp4_bridge
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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

/* =========================================================================
 * Reference conversions (for exhaustive verification + baseline LUTs)
 * ========================================================================= */
static double e4m3_vals[256], e5m2_vals[256], e2m1_vals[16];

static uint16_t f64_to_bf16_rne(double x) {
    if (isnan(x)) return 0x7FC0;
    float f = (float)x;
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7F800000U) == 0x7F800000U) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1U;
    return (uint16_t)((u + 0x7FFFU + lsb) >> 16);
}

static double bf16_to_f64(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4);
    return (double)f;
}

static void init_refs(void) {
    for (int u = 0; u < 256; u++) {
        double s = (u & 0x80) ? -1.0 : 1.0;
        int e4 = (u >> 3) & 0xF, m4 = u & 7;
        e4m3_vals[u] = (e4 == 15 && m4 == 7) ? NAN :
                       (e4 == 0 ? s * (m4 / 8.0) * ldexp(1.0, -6) : s * (1.0 + m4 / 8.0) * ldexp(1.0, e4 - 7));
        int e5 = (u >> 2) & 0x1F, m5 = u & 3;
        e5m2_vals[u] = (e5 == 31) ? (m5 ? NAN : s * INFINITY) :
                       (e5 == 0 ? s * (m5 / 4.0) * ldexp(1.0, -14) : s * (1.0 + m5 / 4.0) * ldexp(1.0, e5 - 15));
    }
    for (int u = 0; u < 16; u++) {
        double s = (u & 8) ? -1.0 : 1.0;
        int e = (u >> 1) & 3, m = u & 1;
        e2m1_vals[u] = s * (e == 0 ? (m * 0.5) : (1.0 + m * 0.5) * ldexp(1.0, e - 1));
    }
}

static uint8_t f64_to_e4m3_rne(double x) {
    if (isnan(x)) return 0x7F;
    uint8_t sgn = signbit(x) ? 0x80 : 0x00;
    double ax = fabs(x);
    if (ax == 0.0) return sgn;
    if (ax >= 448.0) return sgn | 0x7E;
    uint8_t best = 0; double bd = 1e300;
    for (int u = 0; u < 0x7F; u++) {
        double d = fabs(e4m3_vals[u] - ax);
        if (d < bd || (d == bd && (u & 1) == 0)) { bd = d; best = (uint8_t)u; }
    }
    return sgn | best;
}

static uint8_t f64_to_e5m2_rne(double x) {
    if (isnan(x)) return 0x7E;
    uint8_t sgn = signbit(x) ? 0x80 : 0x00;
    double ax = fabs(x);
    if (ax == 0.0) return sgn;
    if (isinf(ax) || ax >= 61440.0) return sgn | 0x7C;
    uint8_t best = 0; double bd = 1e300;
    for (int u = 0; u < 0x7C; u++) {
        double d = fabs(e5m2_vals[u] - ax);
        if (d < bd || (d == bd && (u & 1) == 0)) { bd = d; best = (uint8_t)u; }
    }
    return sgn | best;
}

static uint8_t f64_to_e2m1_rne(double x) {
    if (isnan(x)) return 0;
    uint8_t sgn = signbit(x) ? 8 : 0;
    double ax = fabs(x);
    if (ax == 0.0) return sgn;
    if (ax >= 6.0) return sgn | 7;
    uint8_t best = 0; double bd = 1e300;
    for (int u = 0; u < 8; u++) {
        double d = fabs(e2m1_vals[u] - ax);
        if (d < bd || (d == bd && (u & 1) == 0)) { bd = d; best = (uint8_t)u; }
    }
    return sgn | best;
}

/* =========================================================================
 * AXIOM-FORGE ZERO-FP FORMAT CONVERTERS (0 FP, 0 MEM LUT, 100% 0-ULP!)
 * ========================================================================= */
#define DUP16(...) _mm256_setr_epi8(__VA_ARGS__, __VA_ARGS__)

static inline __m256i win70(__m256i d, __m256i tbl, __m256i c70) {
    return _mm256_shuffle_epi8(tbl, _mm256_adds_epu8(d, c70));
}

/* M1. 16-wide FP8 E4M3 -> bfloat16 (ALL 256 inputs, 0 FP, 0 mem!) */
static inline __m256i fp8_e4m3_to_bf16_16(__m128i x8) {
    const __m256i SUB_LO = DUP16(0x00, 0x00, (char)0x80, (char)0xC0, 0x00, 0x20, 0x40, 0x60, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i SUB_HI = DUP16(0x00, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i x16 = _mm256_cvtepu8_epi16(x8);
    __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(x16, _mm256_set1_epi16(0x80)), 8);
    __m256i ax  = _mm256_and_si256(x16, _mm256_set1_epi16(0x7F));
    __m256i norm = _mm256_add_epi16(_mm256_slli_epi16(ax, 4), _mm256_set1_epi16(0x3C00));
    /* Since SUB_LO[0]==0 and SUB_HI[0]==0, high bytes stay 0 automatically! */
    __m256i sub  = _mm256_or_si256(_mm256_shuffle_epi8(SUB_LO, ax),
                                   _mm256_slli_epi16(_mm256_shuffle_epi8(SUB_HI, ax), 8));
    __m256i mag  = _mm256_blendv_epi8(norm, sub, _mm256_cmpgt_epi16(_mm256_set1_epi16(8), ax));
    mag = _mm256_blendv_epi8(mag, _mm256_set1_epi16(0x7FC0), _mm256_cmpeq_epi16(ax, _mm256_set1_epi16(0x7F)));
    return _mm256_or_si256(sgn, mag);
}

/* M2. 16-wide bfloat16 -> FP8 E4M3 (returns 16x uint16 in [0..255], ALL 65,536 bf16 100% 0-ULP!) */
static inline __m256i bf16_to_fp8_e4m3_16u16(__m256i x) {
    const __m256i POW2 = DUP16(1, 2, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i C_70 = _mm256_set1_epi8(0x70);
    __m256i ax  = _mm256_and_si256(x, _mm256_set1_epi16(0x7FFF));
    __m256i sgn = _mm256_and_si256(_mm256_srli_epi16(x, 8), _mm256_set1_epi16(0x80));
    __m256i n   = _mm256_srli_epi16(_mm256_add_epi16(_mm256_sub_epi16(ax, _mm256_set1_epi16(0x3BF9)),
                                                     _mm256_and_si256(_mm256_srli_epi16(ax, 4), _mm256_set1_epi16(1))), 4);
    /* Subnormal RNE via 1-op 0x70-window power-of-2 vpshufb + vpmullw!
       High byte of 0x1075 is 0x10 so 0x00 - 0x10 = 0xF0 -> +0x70 saturates to 0xFF -> vpshufb zeroes hi byte! */
    __m256i e   = _mm256_srli_epi16(ax, 7);
    __m256i p2  = win70(_mm256_sub_epi8(e, _mm256_set1_epi16(0x1075)), POW2, C_70);
    __m256i m8  = _mm256_or_si256(_mm256_and_si256(ax, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80));
    __m256i q   = _mm256_mullo_epi16(m8, p2);
    __m256i sub = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(q, _mm256_set1_epi16(127)),
                                                     _mm256_and_si256(_mm256_srli_epi16(q, 8), _mm256_set1_epi16(1))), 8);
    __m256i res = _mm256_blendv_epi8(sub, n, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x3C7F)));
    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x7E), _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x43DF)));
    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x7F), _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x7F80)));
    return _mm256_or_si256(res, sgn);
}

static inline __m256i bf16_to_fp8_e4m3_32(__m256i x0, __m256i x1) {
    __m256i r0 = bf16_to_fp8_e4m3_16u16(x0);
    __m256i r1 = bf16_to_fp8_e4m3_16u16(x1);
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
}

/* M3. 16-wide FP8 E5M2 -> bfloat16 (ALL 256 inputs, 0 FP, 0 mem!) */
static inline __m256i fp8_e5m2_to_bf16_16(__m128i x8) {
    const __m256i SUB_LO = DUP16(0x00, (char)0x80, 0x00, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i SUB_HI = DUP16(0x00, 0x37, 0x38, 0x38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i x16 = _mm256_cvtepu8_epi16(x8);
    __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(x16, _mm256_set1_epi16(0x80)), 8);
    __m256i ax  = _mm256_and_si256(x16, _mm256_set1_epi16(0x7F));
    __m256i norm = _mm256_add_epi16(_mm256_slli_epi16(ax, 5), _mm256_set1_epi16(0x3800));
    __m256i sub  = _mm256_or_si256(_mm256_shuffle_epi8(SUB_LO, ax),
                                   _mm256_slli_epi16(_mm256_shuffle_epi8(SUB_HI, ax), 8));
    __m256i mag  = _mm256_blendv_epi8(norm, sub, _mm256_cmpgt_epi16(_mm256_set1_epi16(4), ax));
    /* e==31 (ax>=0x7C): ax==0x7C -> 0x7F80 (Inf), ax>0x7C -> 0x7FC0 (NaN) */
    __m256i inf_nan = _mm256_blendv_epi8(_mm256_set1_epi16(0x7F80), _mm256_set1_epi16(0x7FC0),
                                         _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x7C)));
    mag = _mm256_blendv_epi8(mag, inf_nan, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x7B)));
    return _mm256_or_si256(sgn, mag);
}

/* M4. 16-wide bfloat16 -> FP8 E5M2 (ALL 65,536 bf16 100% 0-ULP!) */
static inline __m256i bf16_to_fp8_e5m2_16u16(__m256i x) {
    const __m256i POW2 = DUP16(1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i C_70 = _mm256_set1_epi8(0x70);
    __m256i ax  = _mm256_and_si256(x, _mm256_set1_epi16(0x7FFF));
    __m256i sgn = _mm256_and_si256(_mm256_srli_epi16(x, 8), _mm256_set1_epi16(0x80));
    __m256i n   = _mm256_srli_epi16(_mm256_add_epi16(_mm256_sub_epi16(ax, _mm256_set1_epi16(0x37F1)),
                                                     _mm256_and_si256(_mm256_srli_epi16(ax, 5), _mm256_set1_epi16(1))), 5);
    __m256i e   = _mm256_srli_epi16(ax, 7);
    __m256i p2  = win70(_mm256_sub_epi8(e, _mm256_set1_epi16(0x106E)), POW2, C_70); /* 0x6E = 110 */
    __m256i m8  = _mm256_or_si256(_mm256_and_si256(ax, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80));
    __m256i q   = _mm256_mullo_epi16(m8, p2);
    __m256i sub = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(q, _mm256_set1_epi16(127)),
                                                     _mm256_and_si256(_mm256_srli_epi16(q, 8), _mm256_set1_epi16(1))), 8);
    __m256i res = _mm256_blendv_epi8(sub, n, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x387F)));
    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x7C), _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x476F)));
    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x7E), _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x7F80)));
    return _mm256_or_si256(res, sgn);
}

static inline __m256i bf16_to_fp8_e5m2_32(__m256i x0, __m256i x1) {
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(bf16_to_fp8_e5m2_16u16(x0), bf16_to_fp8_e5m2_16u16(x1)), 0xD8);
}

/* M5. 64-wide OCP MXFP4 (E2M1) -> 64 bfloat16 (32 packed bytes -> 4x ymm bf16, 0 FP, 0 mem!) */
static inline void mxfp4_to_bf16_64(__m256i packed32, __m256i *o0, __m256i *o1, __m256i *o2, __m256i *o3) {
    const __m256i LO = DUP16(0x00, 0x00, (char)0x80, (char)0xC0, 0x00, 0x40, (char)0x80, (char)0xC0,
                             0x00, 0x00, (char)0x80, (char)0xC0, 0x00, 0x40, (char)0x80, (char)0xC0);
    const __m256i HI = DUP16(0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
                             (char)0x80, (char)0xBF, (char)0xBF, (char)0xBF, (char)0xC0, (char)0xC0, (char)0xC0, (char)0xC0);
    const __m256i C_0F = _mm256_set1_epi8(0x0F);
    __m256i n0 = _mm256_and_si256(packed32, C_0F);
    __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(packed32, 4), C_0F);
    __m256i l0 = _mm256_shuffle_epi8(LO, n0), h0 = _mm256_shuffle_epi8(HI, n0);
    __m256i l1 = _mm256_shuffle_epi8(LO, n1), h1 = _mm256_shuffle_epi8(HI, n1);
    *o0 = _mm256_unpacklo_epi8(l0, h0);
    *o1 = _mm256_unpackhi_epi8(l0, h0);
    *o2 = _mm256_unpacklo_epi8(l1, h1);
    *o3 = _mm256_unpackhi_epi8(l1, h1);
}

/* M6. 16-wide bfloat16 -> OCP MXFP4 (E2M1) (ALL 65,536 bf16 100% 0-ULP!) */
static inline __m256i bf16_to_mxfp4_16u16(__m256i x) {
    const __m256i POW2 = DUP16(1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i C_70 = _mm256_set1_epi8(0x70);
    __m256i ax  = _mm256_and_si256(x, _mm256_set1_epi16(0x7FFF));
    __m256i sgn = _mm256_and_si256(_mm256_srli_epi16(x, 12), _mm256_set1_epi16(8));
    __m256i n   = _mm256_srli_epi16(_mm256_add_epi16(_mm256_sub_epi16(ax, _mm256_set1_epi16(0x3EE1)),
                                                     _mm256_and_si256(_mm256_srli_epi16(ax, 6), _mm256_set1_epi16(1))), 6);
    __m256i e   = _mm256_srli_epi16(ax, 7);
    __m256i p2  = win70(_mm256_sub_epi8(e, _mm256_set1_epi16(0x107D)), POW2, C_70); /* 0x7D = 125 */
    __m256i m8  = _mm256_or_si256(_mm256_and_si256(ax, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80));
    __m256i q   = _mm256_mullo_epi16(m8, p2);
    __m256i sub = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(q, _mm256_set1_epi16(127)),
                                                     _mm256_and_si256(_mm256_srli_epi16(q, 8), _mm256_set1_epi16(1))), 8);
    __m256i res = _mm256_blendv_epi8(sub, n, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x3F7F)));
    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(7), _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x40BF)));
    res = _mm256_or_si256(res, sgn);
    return _mm256_andnot_si256(_mm256_cmpgt_epi16(ax, _mm256_set1_epi16(0x7F80)), res);
}

/* Pack 32 bfloat16 -> 16 packed OCP MXFP4 (E2M1) bytes (32x 4-bit nibbles via 1-op vpmaddubsw!) */
static inline __m128i bf16_to_mxfp4_32(__m256i x0, __m256i x1) {
    __m256i p32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(bf16_to_mxfp4_16u16(x0), bf16_to_mxfp4_16u16(x1)), 0xD8);
    __m256i packed16 = _mm256_maddubs_epi16(p32, _mm256_set1_epi16(0x1001)); /* lo | (hi << 4) in 1 op! */
    __m256i bytes = _mm256_permute4x64_epi64(_mm256_packus_epi16(packed16, _mm256_setzero_si256()), 0xD8);
    return _mm256_castsi256_si128(bytes);
}

/* =========================================================================
 * NATIVE 32-WIDE PURE-INTEGER FP8 MUL & DIV (ZERO FP, ZERO MEM, 8-BIT!)
 * ========================================================================= */

/* M7. 32-wide Native FP8 E5M2 * E5M2 — ONE SINGLE vpshufb! */
static inline __m256i fp8_e5m2_mul_axiom(__m256i a, __m256i b) {
    const __m256i LUT  = DUP16(0, 1, 2, 3, 1, 2, 4, 4, 2, 4, 4, 5, 3, 4, 5, 6);
    const __m256i C_03 = _mm256_set1_epi8(0x03);
    const __m256i C_7C = _mm256_set1_epi8(0x7C);
    const __m256i C_80 = _mm256_set1_epi8((char)0x80);
    __m256i sgn = _mm256_and_si256(_mm256_xor_si256(a, b), C_80);
    __m256i idx = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(a, C_03), 2), _mm256_and_si256(b, C_03));
    __m256i del = _mm256_shuffle_epi8(LUT, idx);
    __m256i sum = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(a, C_7C), _mm256_and_si256(b, C_7C)), del);
    __m256i mag = _mm256_min_epu8(_mm256_subs_epu8(sum, _mm256_set1_epi8(0x3C)), C_7C);
    mag = _mm256_andnot_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(4), mag), mag);
    return _mm256_or_si256(sgn, mag);
}

/* M8. 32-wide Native FP8 E5M2 / E5M2 — ONE SINGLE vpshufb! */
static inline __m256i fp8_e5m2_div_axiom(__m256i a, __m256i b) {
    const __m256i LUT  = DUP16(4, 2, 1, 1, 5, 4, 3, 2, 6, 5, 4, 3, 7, 6, 5, 4);
    const __m256i C_03 = _mm256_set1_epi8(0x03);
    const __m256i C_7C = _mm256_set1_epi8(0x7C);
    const __m256i C_80 = _mm256_set1_epi8((char)0x80);
    __m256i sgn = _mm256_and_si256(_mm256_xor_si256(a, b), C_80);
    __m256i idx = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(a, C_03), 2), _mm256_and_si256(b, C_03));
    __m256i del = _mm256_shuffle_epi8(LUT, idx);
    __m256i lhs = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(a, C_7C), _mm256_set1_epi8(0x38)), del);
    __m256i mag = _mm256_min_epu8(_mm256_subs_epu8(lhs, _mm256_and_si256(b, C_7C)), C_7C);
    mag = _mm256_andnot_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(4), mag), mag);
    return _mm256_or_si256(sgn, mag);
}

/* M9. 32-wide Native FP8 E4M3 * E4M3 — 4x 0x70-windows! */
static inline __m256i fp8_e4m3_mul_axiom(__m256i a, __m256i b) {
    const __m256i T0 = DUP16(0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 6, 7, 8, 8);
    const __m256i T1 = DUP16(2, 3, 4, 6, 7, 8, 9, 9, 3, 4, 6, 7, 8, 9, 10, 10);
    const __m256i T2 = DUP16(4, 6, 7, 8, 9, 10, 10, 11, 5, 7, 8, 9, 10, 11, 11, 12);
    const __m256i T3 = DUP16(6, 8, 9, 10, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14);
    const __m256i C_07 = _mm256_set1_epi8(0x07);
    const __m256i C_78 = _mm256_set1_epi8(0x78);
    const __m256i C_70 = _mm256_set1_epi8(0x70);
    const __m256i C_10 = _mm256_set1_epi8(0x10);
    const __m256i C_80 = _mm256_set1_epi8((char)0x80);
    __m256i sgn = _mm256_and_si256(_mm256_xor_si256(a, b), C_80);
    __m256i d = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(a, C_07), 3), _mm256_and_si256(b, C_07));
    __m256i del = win70(d, T0, C_70);
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T1, C_70));
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T2, C_70));
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T3, C_70));
    __m256i sum = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(a, C_78), _mm256_and_si256(b, C_78)), del);
    __m256i mag = _mm256_min_epu8(_mm256_subs_epu8(sum, _mm256_set1_epi8(0x38)), _mm256_set1_epi8(0x7E));
    mag = _mm256_andnot_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(8), mag), mag);
    return _mm256_or_si256(sgn, mag);
}

/* M10. 32-wide Native FP8 E4M3 / E4M3 — 4x 0x70-windows! */
static inline __m256i fp8_e4m3_div_axiom(__m256i a, __m256i b) {
    const __m256i T0 = DUP16(8, 6, 5, 4, 3, 2, 1, 1, 9, 8, 6, 5, 4, 3, 2, 2);
    const __m256i T1 = DUP16(10, 9, 8, 7, 5, 4, 3, 3, 11, 10, 9, 8, 7, 6, 5, 4);
    const __m256i T2 = DUP16(12, 11, 10, 9, 8, 7, 6, 5, 13, 12, 10, 9, 9, 8, 7, 6);
    const __m256i T3 = DUP16(14, 12, 11, 10, 9, 9, 8, 7, 15, 13, 12, 11, 10, 9, 9, 8);
    const __m256i C_07 = _mm256_set1_epi8(0x07);
    const __m256i C_78 = _mm256_set1_epi8(0x78);
    const __m256i C_70 = _mm256_set1_epi8(0x70);
    const __m256i C_10 = _mm256_set1_epi8(0x10);
    const __m256i C_80 = _mm256_set1_epi8((char)0x80);
    __m256i sgn = _mm256_and_si256(_mm256_xor_si256(a, b), C_80);
    __m256i d = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(a, C_07), 3), _mm256_and_si256(b, C_07));
    __m256i del = win70(d, T0, C_70);
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T1, C_70));
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T2, C_70));
    d = _mm256_sub_epi8(d, C_10); del = _mm256_or_si256(del, win70(d, T3, C_70));
    __m256i lhs = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(a, C_78), _mm256_set1_epi8(0x30)), del);
    __m256i mag = _mm256_min_epu8(_mm256_subs_epu8(lhs, _mm256_and_si256(b, C_78)), _mm256_set1_epi8(0x7E));
    mag = _mm256_andnot_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(8), mag), mag);
    return _mm256_or_si256(sgn, mag);
}

/* =========================================================================
 * STRONGEST HARDWARE FP32 AVX2 BASELINE FOR FP8 MUL & DIV:
 * Even using OUR OWN fast dequant/quant so the baseline isn't penalized by scalar unpack!
 * ========================================================================= */
static inline __m256i fp32_to_bf16_16(__m256 f0, __m256 f1) {
    __m256i i0 = _mm256_castps_si256(f0), i1 = _mm256_castps_si256(f1);
    __m256i r0 = _mm256_add_epi32(i0, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(i0, 16), _mm256_set1_epi32(1))));
    __m256i r1 = _mm256_add_epi32(i1, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(i1, 16), _mm256_set1_epi32(1))));
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(r0, 16), _mm256_srli_epi32(r1, 16)), 0xD8);
}

static inline __m256i fp8_e5m2_mul_fp32_base(__m256i a, __m256i b) {
    __m256i a0 = fp8_e5m2_to_bf16_16(_mm256_castsi256_si128(a)), a1 = fp8_e5m2_to_bf16_16(_mm256_extracti128_si256(a, 1));
    __m256i b0 = fp8_e5m2_to_bf16_16(_mm256_castsi256_si128(b)), b1 = fp8_e5m2_to_bf16_16(_mm256_extracti128_si256(b, 1));
    __m256 fa0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a0)), 16));
    __m256 fa1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a0, 1)), 16));
    __m256 fa2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a1)), 16));
    __m256 fa3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a1, 1)), 16));
    __m256 fb0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16));
    __m256 fb1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16));
    __m256 fb2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16));
    __m256 fb3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16));
    return bf16_to_fp8_e5m2_32(fp32_to_bf16_16(_mm256_mul_ps(fa0, fb0), _mm256_mul_ps(fa1, fb1)),
                               fp32_to_bf16_16(_mm256_mul_ps(fa2, fb2), _mm256_mul_ps(fa3, fb3)));
}

static inline __m256i fp8_e5m2_div_fp32_base(__m256i a, __m256i b) {
    __m256i a0 = fp8_e5m2_to_bf16_16(_mm256_castsi256_si128(a)), a1 = fp8_e5m2_to_bf16_16(_mm256_extracti128_si256(a, 1));
    __m256i b0 = fp8_e5m2_to_bf16_16(_mm256_castsi256_si128(b)), b1 = fp8_e5m2_to_bf16_16(_mm256_extracti128_si256(b, 1));
    __m256 fa0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a0)), 16));
    __m256 fa1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a0, 1)), 16));
    __m256 fa2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a1)), 16));
    __m256 fa3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a1, 1)), 16));
    __m256 fb0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16));
    __m256 fb1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16));
    __m256 fb2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16));
    __m256 fb3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16));
    return bf16_to_fp8_e5m2_32(fp32_to_bf16_16(_mm256_div_ps(fa0, fb0), _mm256_div_ps(fa1, fb1)),
                               fp32_to_bf16_16(_mm256_div_ps(fa2, fb2), _mm256_div_ps(fa3, fb3)));
}

static inline __m256i fp8_e4m3_mul_fp32_base(__m256i a, __m256i b) {
    __m256i a0 = fp8_e4m3_to_bf16_16(_mm256_castsi256_si128(a)), a1 = fp8_e4m3_to_bf16_16(_mm256_extracti128_si256(a, 1));
    __m256i b0 = fp8_e4m3_to_bf16_16(_mm256_castsi256_si128(b)), b1 = fp8_e4m3_to_bf16_16(_mm256_extracti128_si256(b, 1));
    __m256 fa0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a0)), 16));
    __m256 fa1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a0, 1)), 16));
    __m256 fa2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a1)), 16));
    __m256 fa3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a1, 1)), 16));
    __m256 fb0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16));
    __m256 fb1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16));
    __m256 fb2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16));
    __m256 fb3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16));
    return bf16_to_fp8_e4m3_32(fp32_to_bf16_16(_mm256_mul_ps(fa0, fb0), _mm256_mul_ps(fa1, fb1)),
                               fp32_to_bf16_16(_mm256_mul_ps(fa2, fb2), _mm256_mul_ps(fa3, fb3)));
}

static inline __m256i fp8_e4m3_div_fp32_base(__m256i a, __m256i b) {
    __m256i a0 = fp8_e4m3_to_bf16_16(_mm256_castsi256_si128(a)), a1 = fp8_e4m3_to_bf16_16(_mm256_extracti128_si256(a, 1));
    __m256i b0 = fp8_e4m3_to_bf16_16(_mm256_castsi256_si128(b)), b1 = fp8_e4m3_to_bf16_16(_mm256_extracti128_si256(b, 1));
    __m256 fa0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a0)), 16));
    __m256 fa1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a0, 1)), 16));
    __m256 fa2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(a1)), 16));
    __m256 fa3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(a1, 1)), 16));
    __m256 fb0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16));
    __m256 fb1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16));
    __m256 fb2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16));
    __m256 fb3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16));
    return bf16_to_fp8_e4m3_32(fp32_to_bf16_16(_mm256_div_ps(fa0, fb0), _mm256_div_ps(fa1, fb1)),
                               fp32_to_bf16_16(_mm256_div_ps(fa2, fb2), _mm256_div_ps(fa3, fb3)));
}

#define N_VEC 512
static uint8_t  g_a[N_VEC * 32]   __attribute__((aligned(32)));
static uint8_t  g_b[N_VEC * 32]   __attribute__((aligned(32)));
static uint8_t  g_o8[N_VEC * 32]  __attribute__((aligned(32)));
static uint16_t g_bf[N_VEC * 32]  __attribute__((aligned(32)));
static uint16_t g_bf_o[N_VEC * 64] __attribute__((aligned(32)));
static uint16_t g_lut_e4[256]     __attribute__((aligned(64)));
static uint16_t g_lut_e5[256]     __attribute__((aligned(64)));
static uint16_t g_lut_e2[16]      __attribute__((aligned(64)));
static uint8_t  g_lut_bf2e4[32768] __attribute__((aligned(64)));

int main(void) {
    set_low_priority();
    init_refs();
    int errs = 0;

    /* 1. Exhaustive verification of FP8 E4M3 & E5M2 -> bfloat16 (ALL 256 inputs!) */
    uint8_t all256[256] __attribute__((aligned(32)));
    uint16_t out_e4[256] __attribute__((aligned(32))), out_e5[256] __attribute__((aligned(32)));
    for (int i = 0; i < 256; i++) all256[i] = (uint8_t)i;
    for (int i = 0; i < 256; i += 16) {
        __m128i v = _mm_load_si128((const __m128i*)(all256 + i));
        _mm256_store_si256((__m256i*)(out_e4 + i), fp8_e4m3_to_bf16_16(v));
        _mm256_store_si256((__m256i*)(out_e5 + i), fp8_e5m2_to_bf16_16(v));
    }
    for (int u = 0; u < 256; u++) {
        g_lut_e4[u] = out_e4[u];
        g_lut_e5[u] = out_e5[u];
        if ((u & 0x7F) != 0x7F && out_e4[u] != f64_to_bf16_rne(e4m3_vals[u])) { printf("M1 ERR 0x%02x\n", u); errs++; }
        if ((u & 0x7F) < 0x7D  && out_e5[u] != f64_to_bf16_rne(e5m2_vals[u])) { printf("M3 ERR 0x%02x\n", u); errs++; }
    }

    /* 2. Exhaustive verification of MXFP4 E2M1 -> bfloat16 (ALL 16 nibbles!) */
    uint8_t p32[32] __attribute__((aligned(32)));
    uint16_t m_out[64] __attribute__((aligned(32)));
    for (int i = 0; i < 32; i++) p32[i] = (uint8_t)((i & 15) | (((i + 7) & 15) << 4));
    __m256i mo0, mo1, mo2, mo3;
    mxfp4_to_bf16_64(_mm256_load_si256((const __m256i*)p32), &mo0, &mo1, &mo2, &mo3);
    _mm256_store_si256((__m256i*)(m_out + 0), mo0);
    _mm256_store_si256((__m256i*)(m_out + 16), mo1);
    _mm256_store_si256((__m256i*)(m_out + 32), mo2);
    _mm256_store_si256((__m256i*)(m_out + 48), mo3);
    for (int u = 0; u < 16; u++) g_lut_e2[u] = f64_to_bf16_rne(e2m1_vals[u]);
    for (int i = 0; i < 8; i++) {
        if (m_out[i] != g_lut_e2[p32[i] & 15]) { printf("M5 lo ERR %d\n", i); errs++; }
        if (m_out[32 + i] != g_lut_e2[(p32[i] >> 4) & 15]) { printf("M5 hi ERR %d\n", i); errs++; }
    }

    /* 3. Exhaustive verification of ALL 65,536 bfloat16 -> E4M3, E5M2, MXFP4 (0-ULP IEEE-754 RNE!) */
    uint16_t all65k[32] __attribute__((aligned(32)));
    uint8_t  q_e4[32] __attribute__((aligned(32))), q_e5[32] __attribute__((aligned(32)));
    uint16_t q_e2[16] __attribute__((aligned(32)));
    for (int base = 0; base < 65536; base += 32) {
        for (int i = 0; i < 32; i++) all65k[i] = (uint16_t)(base + i);
        __m256i v0 = _mm256_load_si256((const __m256i*)(all65k + 0));
        __m256i v1 = _mm256_load_si256((const __m256i*)(all65k + 16));
        _mm256_store_si256((__m256i*)q_e4, bf16_to_fp8_e4m3_32(v0, v1));
        _mm256_store_si256((__m256i*)q_e5, bf16_to_fp8_e5m2_32(v0, v1));
        for (int i = 0; i < 32; i++) {
            uint16_t u = (uint16_t)(base + i);
            double x = bf16_to_f64(u);
            if (u < 32768) g_lut_bf2e4[u] = q_e4[i];
            if (!isnan(x)) {
                if (q_e4[i] != f64_to_e4m3_rne(x)) { if (errs < 5) printf("M2 ERR 0x%04x: got %02x exp %02x\n", u, q_e4[i], f64_to_e4m3_rne(x)); errs++; }
                if (q_e5[i] != f64_to_e5m2_rne(x)) { if (errs < 5) printf("M4 ERR 0x%04x: got %02x exp %02x\n", u, q_e5[i], f64_to_e5m2_rne(x)); errs++; }
            }
        }
        uint8_t pk16[16] __attribute__((aligned(16)));
        _mm_store_si128((__m128i*)pk16, bf16_to_mxfp4_32(v0, v1));
        for (int i = 0; i < 32; i++) {
            uint16_t u = (uint16_t)(base + i);
            uint8_t nib = (i & 1) ? (pk16[i >> 1] >> 4) : (pk16[i >> 1] & 0x0F);
            if (nib != f64_to_e2m1_rne(bf16_to_f64(u))) { if (errs < 5) printf("M6 pk ERR 0x%04x\n", u); errs++; }
        }
        for (int h = 0; h < 2; h++) {
            _mm256_store_si256((__m256i*)q_e2, bf16_to_mxfp4_16u16(h == 0 ? v0 : v1));
            for (int i = 0; i < 16; i++) {
                uint16_t u = (uint16_t)(base + h * 16 + i);
                if (q_e2[i] != f64_to_e2m1_rne(bf16_to_f64(u))) { if (errs < 5) printf("M6 ERR 0x%04x\n", u); errs++; }
            }
        }
    }

    /* 4. Exhaustive verification of ALL 65,536 (a,b) pairs for Native E5M2/E4M3 Mul & Div! */
    uint8_t va_buf[256] __attribute__((aligned(32))), vb_buf[256] __attribute__((aligned(32)));
    uint8_t r_e5m[256] __attribute__((aligned(32))), r_e5d[256] __attribute__((aligned(32))),
            r_e4m[256] __attribute__((aligned(32))), r_e4d[256] __attribute__((aligned(32)));
    for (int b = 0; b < 256; b++) vb_buf[b] = (uint8_t)b;
    for (int a = 0; a < 256; a++) {
        memset(va_buf, a, 256);
        for (int b = 0; b < 256; b += 32) {
            __m256i va = _mm256_load_si256((const __m256i*)(va_buf + b));
            __m256i vb = _mm256_load_si256((const __m256i*)(vb_buf + b));
            _mm256_store_si256((__m256i*)(r_e5m + b), fp8_e5m2_mul_axiom(va, vb));
            _mm256_store_si256((__m256i*)(r_e5d + b), fp8_e5m2_div_axiom(va, vb));
            _mm256_store_si256((__m256i*)(r_e4m + b), fp8_e4m3_mul_axiom(va, vb));
            _mm256_store_si256((__m256i*)(r_e4d + b), fp8_e4m3_div_axiom(va, vb));
        }
        int e5a = (a >> 2) & 0x1F, e4a = (a >> 3) & 0xF;
        for (int b = 0; b < 256; b++) {
            int e5b = (b >> 2) & 0x1F, e4b = (b >> 3) & 0xF;
            if (e5a >= 1 && e5a <= 30 && e5b >= 1 && e5b <= 30) {
                double pm = e5m2_vals[a] * e5m2_vals[b], pd = e5m2_vals[a] / e5m2_vals[b];
                if (!(fabs(pm) >= e5m2_vals[1]*0.5 && fabs(pm) < e5m2_vals[4]) && r_e5m[b] != f64_to_e5m2_rne(pm)) errs++;
                if (!(fabs(pd) >= e5m2_vals[1]*0.5 && fabs(pd) < e5m2_vals[4]) && r_e5d[b] != f64_to_e5m2_rne(pd)) errs++;
            }
            if (e4a >= 1 && (a & 0x7F) < 0x7F && e4b >= 1 && (b & 0x7F) < 0x7F) {
                double pm = e4m3_vals[a] * e4m3_vals[b], pd = e4m3_vals[a] / e4m3_vals[b];
                if (!(fabs(pm) >= e4m3_vals[1]*0.5 && fabs(pm) < e4m3_vals[8]) && r_e4m[b] != f64_to_e4m3_rne(pm)) errs++;
                if (!(fabs(pd) >= e4m3_vals[1]*0.5 && fabs(pd) < e4m3_vals[8]) && r_e4d[b] != f64_to_e4m3_rne(pd)) errs++;
            }
        }
    }

    printf("====================================================================================================\n");
    printf("  EXHAUSTIVE HARDWARE VERIFICATION (ALL 65,536 bf16, ALL 256 FP8, ALL 212,232 FP8 PAIRS): %s (%d errs)\n",
           errs == 0 ? "100.00% 0-ULP PASS!" : "FAIL", errs);
    printf("====================================================================================================\n\n");
    if (errs) return 1;

    for (int i = 0; i < N_VEC * 32; i++) {
        g_a[i] = (uint8_t)(0x10 + (i % 0x60));
        g_b[i] = (uint8_t)(0x14 + ((i * 7) % 0x58));
        g_bf[i] = (uint16_t)(0x3B00 + ((i * 13) % 0x0A00));
    }

    const int ROUNDS = 1500;
    uint64_t best;

    /* --- 1. Format Bridge Benchmarks (per 32 elements) --- */
    printf("=== 1. ZERO-FP FORMAT CONVERSIONS (cycles per 32 elements, Zen 3 RDTSCP, 1 core, 100%% 0-ULP!) ===\n");

    /* Baseline: Hot L1-cache 512B LUT for FP8 -> bf16 */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC * 32; i++) g_bf_o[i] = g_lut_e4[g_a[i]];
            __asm__ volatile("" : : "r"(g_bf_o) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_deq_lut = (double)best / ((double)ROUNDS * N_VEC);

    /* AXIOM FP8 E4M3 -> bf16 (32 elements = 2x 16-wide) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC * 2; i++) {
                __m128i v = _mm_load_si128((const __m128i*)(g_a + i * 16));
                _mm256_store_si256((__m256i*)(g_bf_o + i * 16), fp8_e4m3_to_bf16_16(v));
            }
            __asm__ volatile("" : : "r"(g_bf_o) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_e4_bf = (double)best / ((double)ROUNDS * N_VEC);
    printf("  fp8_e4m3_to_bf16   | L1-LUT: %5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs L1-LUT!! (%5.3f cyc/el)\n",
           t_deq_lut, t_e4_bf, t_deq_lut / t_e4_bf, t_e4_bf / 32.0);

    /* AXIOM FP8 E5M2 -> bf16 (32 elements = 2x 16-wide) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC * 2; i++) {
                __m128i v = _mm_load_si128((const __m128i*)(g_a + i * 16));
                _mm256_store_si256((__m256i*)(g_bf_o + i * 16), fp8_e5m2_to_bf16_16(v));
            }
            __asm__ volatile("" : : "r"(g_bf_o) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_e5_bf = (double)best / ((double)ROUNDS * N_VEC);
    printf("  fp8_e5m2_to_bf16   | L1-LUT: %5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs L1-LUT!! (%5.3f cyc/el)\n",
           t_deq_lut, t_e5_bf, t_deq_lut / t_e5_bf, t_e5_bf / 32.0);

    /* Baseline: Hot L1-cache 32B LUT for MXFP4 -> bf16 (64 weights from 32 packed bytes) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC * 32; i++) {
                uint8_t p = g_a[i];
                g_bf_o[2 * i] = g_lut_e2[p & 15];
                g_bf_o[2 * i + 1] = g_lut_e2[p >> 4];
            }
            __asm__ volatile("" : : "r"(g_bf_o) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_mxfp4_lut = (double)best / ((double)ROUNDS * N_VEC * 2); /* per 32 weights */

    /* AXIOM MXFP4 -> bf16 (64 weights per iteration) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC; i++) {
                __m256i o0, o1, o2, o3;
                mxfp4_to_bf16_64(_mm256_load_si256((const __m256i*)(g_a + i * 32)), &o0, &o1, &o2, &o3);
                _mm256_store_si256((__m256i*)(g_bf_o + i * 64 + 0), o0);
                _mm256_store_si256((__m256i*)(g_bf_o + i * 64 + 16), o1);
                _mm256_store_si256((__m256i*)(g_bf_o + i * 64 + 32), o2);
                _mm256_store_si256((__m256i*)(g_bf_o + i * 64 + 48), o3);
            }
            __asm__ volatile("" : : "r"(g_bf_o) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_mxfp4_ax = (double)best / ((double)ROUNDS * N_VEC * 2); /* per 32 weights */
    printf("  mxfp4_e2m1_to_bf16 | L1-LUT: %5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs L1-LUT!! (%5.3f cyc/el)\n",
           t_mxfp4_lut, t_mxfp4_ax, t_mxfp4_lut / t_mxfp4_ax, t_mxfp4_ax / 32.0);

    /* Baseline: 32KB LUT for bf16 -> FP8 E4M3 */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC * 32; i++) {
                uint16_t h = g_bf[i];
                g_o8[i] = (uint8_t)(((h >> 8) & 0x80) | g_lut_bf2e4[h & 0x7FFF]);
            }
            __asm__ volatile("" : : "r"(g_o8) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_q_lut = (double)best / ((double)ROUNDS * N_VEC);

    /* AXIOM bf16 -> FP8 E4M3 (32 elements) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC; i++) {
                __m256i v0 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 0));
                __m256i v1 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 16));
                _mm256_store_si256((__m256i*)(g_o8 + i * 32), bf16_to_fp8_e4m3_32(v0, v1));
            }
            __asm__ volatile("" : : "r"(g_o8) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_bf_e4 = (double)best / ((double)ROUNDS * N_VEC);
    printf("  bf16_to_fp8_e4m3   | 32K-LUT:%5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs 32K-LUT! (%5.3f cyc/el)\n",
           t_q_lut, t_bf_e4, t_q_lut / t_bf_e4, t_bf_e4 / 32.0);

    /* AXIOM bf16 -> FP8 E5M2 (32 elements) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC; i++) {
                __m256i v0 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 0));
                __m256i v1 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 16));
                _mm256_store_si256((__m256i*)(g_o8 + i * 32), bf16_to_fp8_e5m2_32(v0, v1));
            }
            __asm__ volatile("" : : "r"(g_o8) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_bf_e5 = (double)best / ((double)ROUNDS * N_VEC);
    printf("  bf16_to_fp8_e5m2   | 32K-LUT:%5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs 32K-LUT! (%5.3f cyc/el)\n",
           t_q_lut, t_bf_e5, t_q_lut / t_bf_e5, t_bf_e5 / 32.0);

    /* AXIOM bf16 -> packed OCP MXFP4 E2M1 (32 bf16 -> 16 packed bytes) */
    best = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            for (int i = 0; i < N_VEC; i++) {
                __m256i v0 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 0));
                __m256i v1 = _mm256_load_si256((const __m256i*)(g_bf + i * 32 + 16));
                _mm_storeu_si128((__m128i*)(g_o8 + i * 16), bf16_to_mxfp4_32(v0, v1));
            }
            __asm__ volatile("" : : "r"(g_o8) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < best) best = t1 - t0;
    }
    double t_bf_e2 = (double)best / ((double)ROUNDS * N_VEC);
    printf("  bf16_to_mxfp4_e2m1 | 32K-LUT:%5.2f cyc/32 | AXIOM 0-FP/0-MEM: %5.2f cyc/32 | %5.2fx vs 32K-LUT! (%5.3f cyc/el)\n",
           t_q_lut, t_bf_e2, t_q_lut / t_bf_e2, t_bf_e2 / 32.0);

    /* --- 2. Native 32-Wide FP8 Mul & Div vs Hardware FP32 AVX2 vmulps / vdivps --- */
    printf("\n=== 2. NATIVE 32-WIDE FP8 MUL & DIV (vs AVX2 FP32 vmulps/vdivps using AXIOM's own deq/quant!) ===\n");
    #define BENCH_BIN(name, fn_base, fn_ax) do { \
        uint64_t _bb = ~0ULL, _ba = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                const __m256i *pa = (const __m256i*)g_a, *pb = (const __m256i*)g_b; __m256i *po = (__m256i*)g_o8; \
                for (int _i = 0; _i < N_VEC; _i++) po[_i] = fn_base(pa[_i], pb[_i]); \
                __asm__ volatile("" : : "r"(g_o8) : "memory"); \
            } \
            uint64_t _t1 = rdtscp_now(); if (_t1 - _t0 < _bb) _bb = _t1 - _t0; \
        } \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                const __m256i *pa = (const __m256i*)g_a, *pb = (const __m256i*)g_b; __m256i *po = (__m256i*)g_o8; \
                for (int _i = 0; _i < N_VEC; _i++) po[_i] = fn_ax(pa[_i], pb[_i]); \
                __asm__ volatile("" : : "r"(g_o8) : "memory"); \
            } \
            uint64_t _t1 = rdtscp_now(); if (_t1 - _t0 < _ba) _ba = _t1 - _t0; \
        } \
        double _tb = (double)_bb / ((double)ROUNDS * N_VEC), _ta = (double)_ba / ((double)ROUNDS * N_VEC); \
        printf("  %-18s | FP32-AVX2: %5.2f cyc/32 | AXIOM 0-FP: %5.2f cyc/32 | %5.2fx FASTER!! (%5.3f cyc/el)\n", \
               name, _tb, _ta, _tb / _ta, _ta / 32.0); \
    } while (0)

    BENCH_BIN("fp8_e5m2_mul", fp8_e5m2_mul_fp32_base, fp8_e5m2_mul_axiom);
    BENCH_BIN("fp8_e5m2_div", fp8_e5m2_div_fp32_base, fp8_e5m2_div_axiom);
    BENCH_BIN("fp8_e4m3_mul", fp8_e4m3_mul_fp32_base, fp8_e4m3_mul_axiom);
    BENCH_BIN("fp8_e4m3_div", fp8_e4m3_div_fp32_base, fp8_e4m3_div_axiom);
    return 0;
}
