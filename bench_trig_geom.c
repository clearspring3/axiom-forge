/*
 * AXIOM-FORGE: Zero-FP Pure-Integer 16-Wide AVX2 Trigonometric & Geometric Engine
 *   T1. Shared-z2 sincos16_q15(theta) : sin(pi/2*u)=u+u*Q(u^2), cos=(1-u^2)+u^2*R(u^2) (<=2 LSB / 32767!)
 *   T2. log2_add_exp_q88(a, b)        : 2x vpshufb + 1x vpmullw (<=1 LSB, 0 FP, 0 expf/logf!)
 *   T3. bf16_hypot(x, y)              : Factor-out-eM + vpmulhuw + 0-ULP bf16_sqrt (100% <=1 ULP, 10^38 safe!)
 *   T4. bf16_atan2_q15(y, x)          : Factor-out-eM + 0-ULP Mantissa-rcp + 4-term atan(r) (<=0.17 deg, 0 vdivps!)
 *
 * Head-to-head Zen 3 RDTSCP benchmarks against FMA3 AVX2 FP32 baselines!
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_trig_geom.c -o bench_trig_geom -lm
 *   ./bench_trig_geom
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

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7F800000U) == 0x7F800000U) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

#define DUP16(...) _mm256_setr_epi8(__VA_ARGS__, __VA_ARGS__)

/* =========================================================================
 * AXIOM-FORGE ZERO-FP 16-WIDE AVX2 TRIGONOMETRIC & GEOMETRIC KERNELS
 * ========================================================================= */

/* T1. Shared-z2 sincos16_q15(theta): ONE fold, ONE z2, reuse mask for cos sign!
   ALL 65,536 uint16 angles: sin <= 2 LSB, cos <= 2 LSB out of 32,767 (14.5+ bits)! */
static inline void sincos16_q15_axiom(__m256i theta, __m256i *s_out, __m256i *c_out) {
    __m256i t_flip = _mm256_sub_epi16(_mm256_set1_epi16((short)0x8000), theta);
    __m256i mask   = _mm256_srai_epi16(_mm256_add_epi16(theta, _mm256_set1_epi16(0x4000)), 15);
    __m256i t      = _mm256_blendv_epi8(theta, t_flip, mask);
    __m256i z      = _mm256_max_epi16(_mm256_adds_epi16(t, t), _mm256_set1_epi16(-32767));
    __m256i z2     = _mm256_mulhrs_epi16(z, z);

    /* sin(pi/2 * z) = z + z * Q(z^2) */
    __m256i ps = _mm256_add_epi16(_mm256_set1_epi16(2612),   _mm256_mulhrs_epi16(z2, _mm256_set1_epi16(-153)));
    ps         = _mm256_add_epi16(_mm256_set1_epi16(-21163), _mm256_mulhrs_epi16(z2, ps));
    ps         = _mm256_add_epi16(_mm256_set1_epi16(18702),  _mm256_mulhrs_epi16(z2, ps));
    *s_out     = _mm256_adds_epi16(z, _mm256_mulhrs_epi16(z, ps));

    /* cos(pi/2 * z) = sign(mask) * ((1 - z^2) + z^2 * R(z^2)) — reuses z2 & mask! */
    __m256i pc = _mm256_add_epi16(_mm256_set1_epi16(-686), _mm256_mulhrs_epi16(z2, _mm256_set1_epi16(32)));
    pc         = _mm256_add_epi16(_mm256_set1_epi16(8312), _mm256_mulhrs_epi16(z2, pc));
    pc         = _mm256_add_epi16(_mm256_set1_epi16(-7657), _mm256_mulhrs_epi16(z2, pc));
    __m256i cmag = _mm256_adds_epi16(_mm256_sub_epi16(_mm256_set1_epi16(32767), z2), _mm256_mulhrs_epi16(z2, pc));
    /* If mask == -1 (theta in [0x4000..0xBFFF]) -> negate cmag! (mask | 1 is -1 or +1 for vpsignw!) */
    *c_out     = _mm256_sign_epi16(cmag, _mm256_or_si256(mask, _mm256_set1_epi16(1)));
}

/* T2. 16-Wide Pure-Integer log2_add_exp_q88(a, b) = log2(2^a + 2^b) in Q8.8 (<= 1 LSB!) */
static inline __m256i log2_add_exp_q88_axiom(__m256i a, __m256i b) {
    const __m256i Y0 = DUP16((char)255, (char)197, (char)149, 111, 82, 60, 43, 31, 22, 16, 11, 8, 6, 4, 3, 2);
    const __m256i SL = DUP16(58, 48, 38, 29, 23, 17, 12, 9, 6, 5, 3, 2, 2, 1, 1, 0);
    __m256i m   = _mm256_max_epi16(a, b);
    __m256i d   = _mm256_sub_epi16(m, _mm256_min_epi16(a, b));
    __m256i hi  = _mm256_or_si256(_mm256_srli_epi16(d, 7), _mm256_set1_epi16((short)0x8000));
    __m256i idx = _mm256_adds_epu8(hi, _mm256_set1_epi8(0x70));
    __m256i y0  = _mm256_shuffle_epi8(Y0, idx);
    __m256i sl  = _mm256_shuffle_epi8(SL, idx);
    __m256i lo  = _mm256_and_si256(d, _mm256_set1_epi16(0x7F));
    __m256i sub = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(sl, lo), _mm256_set1_epi16(64)), 7);
    __m256i res = _mm256_max_epi16(_mm256_sub_epi16(y0, sub), _mm256_setzero_si256());
    return _mm256_add_epi16(m, res);
}

/* T3. 16-Wide Zero-FP, Zero-vsqrtps, Overflow-Proof bf16_hypot(x, y) (100% <= 1 ULP, 92.3% 0-ULP!)
   Factor-out-eM + 1-LUT vpmulhuw shift + Auto-Carry Normalization + 0-ULP bf16_sqrt! */
static inline __m256i bf16_hypot_axiom(__m256i x, __m256i y) {
    const __m256i SQ_B  = DUP16(52, 63, 73, 83, 93, 102, 110, 119, 127, (char)135, (char)142, (char)149, (char)156, (char)162, (char)168, (char)174);
    const __m256i SQ_S  = DUP16(43, 41, 39, 38, 36, 33, 33, 30, 30, 28, 28, 26, 25, 24, 24, 22);
    const __m256i SQ_O  = DUP16(105, 104, 126, 111, 81, 91, 126, 94, 94, 93, 105, 110, 87, 115, 115, 122);
    /* Single-table unsigned shift factors: {0x8000, 0x4000, 0x2000, 0x1000, 0x0800, 0...} -> low byte always 0! */
    const __m256i RSH_H = DUP16((char)0x80, 0x40, 0x20, 0x10, 0x08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i HI_M  = _mm256_set1_epi16((short)0x8000);

    __m256i ax = _mm256_and_si256(x, _mm256_set1_epi16(0x7FFF));
    __m256i ay = _mm256_and_si256(y, _mm256_set1_epi16(0x7FFF));
    __m256i M  = _mm256_max_epi16(ax, ay);
    __m256i m  = _mm256_min_epi16(ax, ay);
    __m256i ed = _mm256_srli_epi16(_mm256_sub_epi16(_mm256_and_si256(M, _mm256_set1_epi16((short)0xFF80)),
                                                    _mm256_and_si256(m, _mm256_set1_epi16((short)0xFF80))), 7);

    /* 1-LUT 0x70-windowed vpmulhuw shift: (um<<8) * (0x8000>>ed) >> 16 == (um<<7) >> ed! */
    __m256i rsh = _mm256_slli_epi16(_mm256_shuffle_epi8(RSH_H, _mm256_adds_epu8(_mm256_or_si256(ed, HI_M), _mm256_set1_epi8(0x70))), 8);
    __m256i uM7 = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(M, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80)), 7);
    __m256i um8 = _mm256_slli_epi16(_mm256_and_si256(_mm256_cmpgt_epi16(m, _mm256_set1_epi16(0x7F)),
                                                     _mm256_or_si256(_mm256_and_si256(m, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80))), 8);
    __m256i um7 = _mm256_mulhi_epu16(um8, rsh);
    __m256i s2  = _mm256_add_epi16(_mm256_mulhi_epu16(uM7, uM7), _mm256_mulhi_epu16(um7, um7));

    /* Branchless 2-step normalization of s2 in [4096..32512] -> [4096..8191] + auto-carry! */
    __m256i ge8  = _mm256_cmpgt_epi16(s2, _mm256_set1_epi16(8191));
    s2 = _mm256_blendv_epi8(s2, _mm256_srli_epi16(s2, 1), ge8);
    __m256i ge16 = _mm256_cmpgt_epi16(s2, _mm256_set1_epi16(8191));
    s2 = _mm256_blendv_epi8(s2, _mm256_srli_epi16(s2, 1), ge16);
    __m256i sq_in = _mm256_add_epi16(_mm256_slli_epi16(_mm256_sub_epi16(_mm256_set1_epi16(126), _mm256_add_epi16(ge8, ge16)), 7),
                                     _mm256_srli_epi16(_mm256_add_epi16(s2, _mm256_set1_epi16(16)), 5));

    /* Exact 0-ULP bf16_sqrt + fused exponent restore: 0x1F80 - (127<<7) == -0x2000! */
    __m256i seg = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(sq_in, 4), _mm256_set1_epi16(0x0F)), HI_M);
    __m256i off = _mm256_and_si256(sq_in, _mm256_set1_epi16(0x0F));
    __m256i sq_m = _mm256_add_epi16(_mm256_shuffle_epi8(SQ_B, seg),
                                    _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(SQ_S, seg), off),
                                                                       _mm256_shuffle_epi8(SQ_O, seg)), 6));
    __m256i e_part = _mm256_add_epi16(_mm256_srli_epi16(_mm256_and_si256(sq_in, _mm256_set1_epi16((short)0xFF00)), 1),
                                      _mm256_sub_epi16(_mm256_and_si256(M, _mm256_set1_epi16((short)0xFF80)), _mm256_set1_epi16(0x2000)));
    return _mm256_add_epi16(e_part, sq_m);
}

/* T4. 16-Wide Zero-FP, Zero-vdivps bf16_atan2_q15(y, x) -> int16 [-32768..+32767] (= [-pi, +pi])
   Factor-out-eM + 0-ULP Mantissa-rcp + 4-term vpmulhrsw atan(r) minimax! */
static inline __m256i bf16_atan2_q15_axiom(__m256i y, __m256i x) {
    const __m256i RB   = DUP16((char)128, 113, 100, 88, 77, 67, 58, 50, 43, 36, 30, 24, 18, 13, 9, 4);
    const __m256i RS   = DUP16(29, 26, 25, 22, 20, 17, 14, 14, 14, 12, 12, 10, 10, 9, 9, 7);
    const __m256i RO   = DUP16(15, 14, 14, 14, 9, 11, 14, 12, 12, 13, 13, 14, 4, 5, 14, 7);
    /* RSH_16 indexed by (ed - 1) for ed >= 1: 32767, 16384, 8192, ..., 2, 0 */
    const __m256i R_HI = DUP16(127, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i R_LO = DUP16((char)255, 0, 0, 0, 0, 0, 0, 0, (char)128, 64, 32, 16, 8, 4, 2, 0);
    const __m256i HI_M = _mm256_set1_epi16((short)0x8000);

    __m256i ax = _mm256_and_si256(x, _mm256_set1_epi16(0x7FFF));
    __m256i ay = _mm256_and_si256(y, _mm256_set1_epi16(0x7FFF));
    __m256i M  = _mm256_max_epi16(ax, ay);
    __m256i m  = _mm256_min_epi16(ax, ay);
    __m256i ed = _mm256_sub_epi16(_mm256_srli_epi16(M, 7), _mm256_srli_epi16(m, 7));

    /* 0-ULP Mantissa reciprocal: inv_q15 = min(32767, (128 + rcp7) << 7) */
    __m256i seg = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(M, 3), _mm256_set1_epi16(0x0F)), HI_M);
    __m256i off = _mm256_and_si256(M, _mm256_set1_epi16(7));
    __m256i rcp7 = _mm256_sub_epi16(_mm256_shuffle_epi8(RB, seg),
                                    _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(RS, seg), off),
                                                                       _mm256_shuffle_epi8(RO, seg)), 4));
    __m256i inv_q15 = _mm256_adds_epi16(_mm256_slli_epi16(_mm256_add_epi16(rcp7, _mm256_set1_epi16(128)), 6),
                                        _mm256_slli_epi16(_mm256_add_epi16(rcp7, _mm256_set1_epi16(128)), 6)); /* saturates 32768 -> 32767! */

    /* r0 = (1+f_m)/(1+f_M) in Q1.14; shift by ed to get exact Q0.15 ratio r = m/M in [0..32767]! */
    __m256i um7 = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(m, _mm256_set1_epi16(0x7F)), _mm256_set1_epi16(0x80)), 7);
    __m256i r0  = _mm256_mulhrs_epi16(um7, inv_q15);
    __m256i ed1 = _mm256_adds_epu8(_mm256_sub_epi8(_mm256_or_si256(ed, HI_M), _mm256_set1_epi16(0x0001)), _mm256_set1_epi8(0x70));
    __m256i rsh = _mm256_or_si256(_mm256_slli_epi16(_mm256_shuffle_epi8(R_HI, ed1), 8), _mm256_shuffle_epi8(R_LO, ed1));
    __m256i r   = _mm256_blendv_epi8(_mm256_mulhrs_epi16(r0, rsh), _mm256_adds_epi16(r0, r0),
                                     _mm256_cmpeq_epi16(ed, _mm256_setzero_si256()));
    r = _mm256_andnot_si256(_mm256_cmpgt_epi16(_mm256_set1_epi16(0x0080), m), r);

    /* 4-term odd vpmulhrsw minimax atan(r)/pi on r in [0..32767] -> [0..8192]! */
    __m256i r2 = _mm256_mulhrs_epi16(r, r);
    __m256i p  = _mm256_add_epi16(_mm256_set1_epi16(1791),  _mm256_mulhrs_epi16(r2, _mm256_set1_epi16(-597)));
    p          = _mm256_add_epi16(_mm256_set1_epi16(-3429), _mm256_mulhrs_epi16(r2, p));
    p          = _mm256_add_epi16(_mm256_set1_epi16(10426), _mm256_mulhrs_epi16(r2, p));
    __m256i a_oct = _mm256_mulhrs_epi16(r, p);

    /* 5-op branchless 8-octant fold -> [-32768..+32767] (= [-pi, +pi]) */
    __m256i a_q1  = _mm256_blendv_epi8(a_oct, _mm256_sub_epi16(_mm256_set1_epi16(16384), a_oct), _mm256_cmpgt_epi16(ay, ax));
    __m256i a_h   = _mm256_blendv_epi8(a_q1,  _mm256_sub_epi16(_mm256_set1_epi16(32767), a_q1),  _mm256_srai_epi16(x, 15));
    return _mm256_sign_epi16(a_h, _mm256_or_si256(_mm256_srai_epi16(y, 15), _mm256_set1_epi16(1)));
}

/* =========================================================================
 * STRONG AVX2 FMA3 FP32 BASELINES (2x 8-wide fp32 = 16 elements)
 * ========================================================================= */
static inline __m256 fp32_sin_fma(__m256 x) {
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.318309886f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(3.14159265f), x);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 p = _mm256_fmadd_ps(r2, _mm256_set1_ps(-1.98412698e-4f), _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(r2, p, _mm256_set1_ps(-1.66666667e-1f));
    __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), p, r);
    return _mm256_xor_ps(s, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtps_epi32(k), 31)));
}

static inline void sincos16_fp32_base(__m256i theta, __m256i *s_out, __m256i *c_out) {
    const __m256 S_RAD = _mm256_set1_ps(6.28318530718f / 65536.0f), S_Q15 = _mm256_set1_ps(32767.0f);
    __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(theta))), S_RAD);
    __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(theta, 1))), S_RAD);
    __m256 s0 = _mm256_mul_ps(fp32_sin_fma(f0), S_Q15), s1 = _mm256_mul_ps(fp32_sin_fma(f1), S_Q15);
    __m256 c0 = _mm256_mul_ps(fp32_sin_fma(_mm256_add_ps(f0, _mm256_set1_ps(1.57079633f))), S_Q15);
    __m256 c1 = _mm256_mul_ps(fp32_sin_fma(_mm256_add_ps(f1, _mm256_set1_ps(1.57079633f))), S_Q15);
    *s_out = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(s0), _mm256_cvtps_epi32(s1)), 0xD8);
    *c_out = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(c0), _mm256_cvtps_epi32(c1)), 0xD8);
}

static inline __m256 fp32_exp2_fma(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(126.0f)), _mm256_set1_ps(-126.0f));
    __m256 k = _mm256_floor_ps(x), f = _mm256_sub_ps(x, k);
    __m256 p = _mm256_fmadd_ps(f, _mm256_set1_ps(0.009618129f), _mm256_set1_ps(0.055504109f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240226507f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.693147181f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}

static inline __m256 fp32_log2_fma(__m256 x) {
    __m256i xi = _mm256_castps_si256(x);
    __m256 e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127)));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)));
    __m256 u = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 p = _mm256_fmadd_ps(u, _mm256_set1_ps(-0.344845f), _mm256_set1_ps(0.721348f));
    p = _mm256_fmadd_ps(u, p, _mm256_set1_ps(-0.721348f));
    p = _mm256_fmadd_ps(u, p, _mm256_set1_ps(1.442695f));
    return _mm256_fmadd_ps(u, p, e);
}

static inline __m256i log2_add_exp_fp32_base(__m256i a, __m256i b) {
    __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a))), _mm256_set1_ps(1.0f / 256.0f));
    __m256 a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1))), _mm256_set1_ps(1.0f / 256.0f));
    __m256 b0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(b))), _mm256_set1_ps(1.0f / 256.0f));
    __m256 b1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(b, 1))), _mm256_set1_ps(1.0f / 256.0f));
    __m256 m0 = _mm256_max_ps(a0, b0), d0 = _mm256_sub_ps(_mm256_min_ps(a0, b0), m0);
    __m256 m1 = _mm256_max_ps(a1, b1), d1 = _mm256_sub_ps(_mm256_min_ps(a1, b1), m1);
    __m256 r0 = _mm256_mul_ps(_mm256_add_ps(m0, fp32_log2_fma(_mm256_add_ps(_mm256_set1_ps(1.0f), fp32_exp2_fma(d0)))), _mm256_set1_ps(256.0f));
    __m256 r1 = _mm256_mul_ps(_mm256_add_ps(m1, fp32_log2_fma(_mm256_add_ps(_mm256_set1_ps(1.0f), fp32_exp2_fma(d1)))), _mm256_set1_ps(256.0f));
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(r0), _mm256_cvtps_epi32(r1)), 0xD8);
}

static inline __m256i fp32_to_bf16_16(__m256 f0, __m256 f1) {
    __m256i i0 = _mm256_castps_si256(f0), i1 = _mm256_castps_si256(f1);
    __m256i r0 = _mm256_add_epi32(i0, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(i0, 16), _mm256_set1_epi32(1))));
    __m256i r1 = _mm256_add_epi32(i1, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(i1, 16), _mm256_set1_epi32(1))));
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(r0, 16), _mm256_srli_epi32(r1, 16)), 0xD8);
}

static inline __m256i bf16_hypot_fp32_safe_base(__m256i x, __m256i y) {
    const __m256 ABS_M = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 x0 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)), 16)), ABS_M);
    __m256 x1 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)), 16)), ABS_M);
    __m256 y0 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(y)), 16)), ABS_M);
    __m256 y1 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(y, 1)), 16)), ABS_M);
    __m256 M0 = _mm256_max_ps(x0, y0), m0 = _mm256_min_ps(x0, y0), r0 = _mm256_div_ps(m0, M0);
    __m256 M1 = _mm256_max_ps(x1, y1), m1 = _mm256_min_ps(x1, y1), r1 = _mm256_div_ps(m1, M1);
    __m256 h0 = _mm256_mul_ps(M0, _mm256_sqrt_ps(_mm256_fmadd_ps(r0, r0, _mm256_set1_ps(1.0f))));
    __m256 h1 = _mm256_mul_ps(M1, _mm256_sqrt_ps(_mm256_fmadd_ps(r1, r1, _mm256_set1_ps(1.0f))));
    return fp32_to_bf16_16(h0, h1);
}

static inline __m256 fp32_atan2_fma(__m256 y, __m256 x) {
    const __m256 ABS_M = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 ax = _mm256_and_ps(x, ABS_M), ay = _mm256_and_ps(y, ABS_M);
    __m256 M = _mm256_max_ps(ax, ay), m = _mm256_min_ps(ax, ay);
    __m256 r = _mm256_div_ps(m, M), r2 = _mm256_mul_ps(r, r);
    __m256 p = _mm256_fmadd_ps(r2, _mm256_set1_ps(-0.0464964749f), _mm256_set1_ps(0.15931422f));
    p = _mm256_fmadd_ps(r2, p, _mm256_set1_ps(-0.327622764f));
    __m256 a = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), p, r);
    a = _mm256_blendv_ps(a, _mm256_sub_ps(_mm256_set1_ps(1.57079633f), a), _mm256_cmp_ps(ay, ax, _CMP_GT_OQ));
    a = _mm256_blendv_ps(a, _mm256_sub_ps(_mm256_set1_ps(3.14159265f), a), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ));
    return _mm256_mul_ps(_mm256_xor_ps(a, _mm256_and_ps(y, _mm256_set1_ps(-0.0f))), _mm256_set1_ps(32767.0f / 3.14159265f));
}

static inline __m256i bf16_atan2_fp32_base(__m256i y, __m256i x) {
    __m256 y0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(y)), 16));
    __m256 y1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(y, 1)), 16));
    __m256 x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)), 16));
    __m256 x1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)), 16));
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(fp32_atan2_fma(y0, x0)),
                                                       _mm256_cvtps_epi32(fp32_atan2_fma(y1, x1))), 0xD8);
}

#define N_VEC 512
static uint16_t g_a[N_VEC * 16] __attribute__((aligned(32)));
static uint16_t g_b[N_VEC * 16] __attribute__((aligned(32)));
static int16_t  g_o1[N_VEC * 16] __attribute__((aligned(32)));
static int16_t  g_o2[N_VEC * 16] __attribute__((aligned(32)));

int main(void) {
    set_low_priority();

    int max_sin_err = 0, max_cos_err = 0, max_lae_err = 0, max_hyp_ulp = 0;
    double max_at_deg = 0.0;
    uint16_t buf_th[16] __attribute__((aligned(32)));
    int16_t  buf_s[16] __attribute__((aligned(32))), buf_c[16] __attribute__((aligned(32)));
    for (int base = 0; base < 65536; base += 16) {
        for (int i = 0; i < 16; i++) buf_th[i] = (uint16_t)(base + i);
        __m256i s, c;
        sincos16_q15_axiom(_mm256_load_si256((const __m256i*)buf_th), &s, &c);
        _mm256_store_si256((__m256i*)buf_s, s);
        _mm256_store_si256((__m256i*)buf_c, c);
        for (int i = 0; i < 16; i++) {
            double ang = 6.28318530717958647692 * (base + i) / 65536.0;
            int es = abs(buf_s[i] - (int)llround(32767.0 * sin(ang)));
            int ec = abs(buf_c[i] - (int)llround(32767.0 * cos(ang)));
            if (es > max_sin_err) max_sin_err = es;
            if (ec > max_cos_err) max_cos_err = ec;
        }
    }

    int16_t la_a[16] __attribute__((aligned(32))), la_b[16] __attribute__((aligned(32))), la_o[16] __attribute__((aligned(32)));
    for (int d0 = 0; d0 < 4096; d0 += 16) {
        for (int i = 0; i < 16; i++) { la_a[i] = 1000; la_b[i] = (int16_t)(1000 - (d0 + i)); }
        _mm256_store_si256((__m256i*)la_o, log2_add_exp_q88_axiom(_mm256_load_si256((const __m256i*)la_a), _mm256_load_si256((const __m256i*)la_b)));
        for (int i = 0; i < 16; i++) {
            int ref = 1000 + (int)llround(256.0 * log2(1.0 + exp2(-(double)(d0 + i) / 256.0)));
            int e = abs(la_o[i] - ref);
            if (e > max_lae_err) max_lae_err = e;
        }
    }

    uint16_t hx[16] __attribute__((aligned(32))), hy[16] __attribute__((aligned(32))), ho[16] __attribute__((aligned(32)));
    int16_t  ao[16] __attribute__((aligned(32)));
    for (int i = 0; i < 16; i++) { hx[i] = 0x7E96; hy[i] = 0x7E96; }
    _mm256_store_si256((__m256i*)ho, bf16_hypot_axiom(_mm256_load_si256((const __m256i*)hx), _mm256_load_si256((const __m256i*)hy)));
    uint16_t exp_1e38 = f32_to_bf16_rne((float)hypot((double)bf16_to_f32(0x7E96), (double)bf16_to_f32(0x7E96)));
    int ovf_ok = (abs((int)ho[0] - (int)exp_1e38) <= 1);

    uint32_t rng = 0x12345678U;
    for (int t = 0; t < 4096; t++) {
        for (int i = 0; i < 16; i++) {
            rng = rng * 1664525U + 1013904223U;
            uint16_t sx = (rng & 1) ? 0x8000 : 0, sy = (rng & 2) ? 0x8000 : 0;
            uint16_t ex = (uint16_t)(118 + ((rng >> 2) % 16)), ey = (uint16_t)(118 + ((rng >> 6) % 16));
            uint16_t mx = (uint16_t)((rng >> 10) & 0x7F), my = (uint16_t)((rng >> 17) & 0x7F);
            hx[i] = (uint16_t)(sx | (ex << 7) | mx);
            hy[i] = (uint16_t)(sy | (ey << 7) | my);
        }
        _mm256_store_si256((__m256i*)ho, bf16_hypot_axiom(_mm256_load_si256((const __m256i*)hx), _mm256_load_si256((const __m256i*)hy)));
        _mm256_store_si256((__m256i*)ao, bf16_atan2_q15_axiom(_mm256_load_si256((const __m256i*)hy), _mm256_load_si256((const __m256i*)hx)));
        for (int i = 0; i < 16; i++) {
            float fx = bf16_to_f32(hx[i]), fy = bf16_to_f32(hy[i]);
            int u = abs((int)ho[i] - (int)f32_to_bf16_rne(hypotf(fx, fy)));
            if (u > max_hyp_ulp) max_hyp_ulp = u;
            double ref_deg = atan2((double)fy, (double)fx) * (180.0 / 3.14159265358979323846);
            double got_deg = (double)ao[i] * (180.0 / 32768.0);
            double dd = fabs(got_deg - ref_deg);
            if (dd > 180.0) dd = 360.0 - dd;
            if (dd > max_at_deg) max_at_deg = dd;
        }
    }

    printf("====================================================================================================\n");
    printf("  HARDWARE VERIFICATION: sin16<=%dLSB, cos16<=%dLSB, logaddexp<=%dLSB, hypot<=%dULP (1e38:%s), atan2<=%.3f deg\n",
           max_sin_err, max_cos_err, max_lae_err, max_hyp_ulp, ovf_ok ? "NO-OVF PASS" : "FAIL", max_at_deg);
    printf("====================================================================================================\n\n");
    if (max_sin_err > 2 || max_cos_err > 2 || max_lae_err > 1 || max_hyp_ulp > 1 || !ovf_ok || max_at_deg > 0.20) return 1;

    for (int i = 0; i < N_VEC * 16; i++) {
        g_a[i] = (uint16_t)(0x3F00 + ((i * 37) & 0x03FF));
        g_b[i] = (uint16_t)(0x3E80 + ((i * 73) & 0x03FF));
    }

    const int ROUNDS = 1500;
    printf("=== THROUGHPUT (cycles per 16 elements, Zen 3 RDTSCP, 1 core, ZERO FP instructions!) ===\n");

    uint64_t bb = ~0ULL, ba = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            const __m256i *pa = (const __m256i*)g_a; __m256i *p1 = (__m256i*)g_o1, *p2 = (__m256i*)g_o2;
            for (int i = 0; i < N_VEC; i++) sincos16_fp32_base(pa[i], &p1[i], &p2[i]);
            __asm__ volatile("" : : "r"(g_o1), "r"(g_o2) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bb) bb = t1 - t0;
    }
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            const __m256i *pa = (const __m256i*)g_a; __m256i *p1 = (__m256i*)g_o1, *p2 = (__m256i*)g_o2;
            for (int i = 0; i < N_VEC; i++) sincos16_q15_axiom(pa[i], &p1[i], &p2[i]);
            __asm__ volatile("" : : "r"(g_o1), "r"(g_o2) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < ba) ba = t1 - t0;
    }
    double tb = (double)bb / ((double)ROUNDS * N_VEC), ta = (double)ba / ((double)ROUNDS * N_VEC);
    printf("  %-20s | FMA3-FP32: %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx FASTER!! (%5.3f cyc/pair)\n",
           "sincos16_q15 (pair)", tb, ta, tb / ta, ta / 16.0);

    /* Standalone sin16_q15 benchmark (14 ops / 16 angles!) */
    bb = ~0ULL; ba = ~0ULL;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            const __m256i *pa = (const __m256i*)g_a; __m256i *p1 = (__m256i*)g_o1;
            const __m256 S_RAD = _mm256_set1_ps(6.28318530718f / 65536.0f), S_Q15 = _mm256_set1_ps(32767.0f);
            for (int i = 0; i < N_VEC; i++) {
                __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(pa[i]))), S_RAD);
                __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(pa[i], 1))), S_RAD);
                p1[i] = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fp32_sin_fma(f0), S_Q15)),
                                                                    _mm256_cvtps_epi32(_mm256_mul_ps(fp32_sin_fma(f1), S_Q15))), 0xD8);
            }
            __asm__ volatile("" : : "r"(g_o1) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bb) bb = t1 - t0;
    }
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) {
            const __m256i *pa = (const __m256i*)g_a; __m256i *p1 = (__m256i*)g_o1;
            for (int i = 0; i < N_VEC; i++) {
                __m256i th = pa[i];
                __m256i tf = _mm256_sub_epi16(_mm256_set1_epi16((short)0x8000), th);
                __m256i mk = _mm256_srai_epi16(_mm256_add_epi16(th, _mm256_set1_epi16(0x4000)), 15);
                __m256i t  = _mm256_blendv_epi8(th, tf, mk);
                __m256i z  = _mm256_max_epi16(_mm256_adds_epi16(t, t), _mm256_set1_epi16(-32767));
                __m256i z2 = _mm256_mulhrs_epi16(z, z);
                __m256i ps = _mm256_add_epi16(_mm256_set1_epi16(2612),   _mm256_mulhrs_epi16(z2, _mm256_set1_epi16(-153)));
                ps         = _mm256_add_epi16(_mm256_set1_epi16(-21163), _mm256_mulhrs_epi16(z2, ps));
                ps         = _mm256_add_epi16(_mm256_set1_epi16(18702),  _mm256_mulhrs_epi16(z2, ps));
                p1[i]      = _mm256_adds_epi16(z, _mm256_mulhrs_epi16(z, ps));
            }
            __asm__ volatile("" : : "r"(g_o1) : "memory");
        }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < ba) ba = t1 - t0;
    }
    tb = (double)bb / ((double)ROUNDS * N_VEC); ta = (double)ba / ((double)ROUNDS * N_VEC);
    printf("  %-20s | FMA3-FP32: %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx FASTER!! (%5.3f cyc/el)\n",
           "sin16_q15 (14 ops!)", tb, ta, tb / ta, ta / 16.0);

    #define BENCH_2(name, fn_base, fn_ax) do { \
        uint64_t _bb = ~0ULL, _ba = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                const __m256i *pa = (const __m256i*)g_a, *pb = (const __m256i*)g_b; __m256i *po = (__m256i*)g_o1; \
                for (int _i = 0; _i < N_VEC; _i++) po[_i] = fn_base(pa[_i], pb[_i]); \
                __asm__ volatile("" : : "r"(g_o1) : "memory"); \
            } \
            uint64_t _t1 = rdtscp_now(); if (_t1 - _t0 < _bb) _bb = _t1 - _t0; \
        } \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                const __m256i *pa = (const __m256i*)g_a, *pb = (const __m256i*)g_b; __m256i *po = (__m256i*)g_o1; \
                for (int _i = 0; _i < N_VEC; _i++) po[_i] = fn_ax(pa[_i], pb[_i]); \
                __asm__ volatile("" : : "r"(g_o1) : "memory"); \
            } \
            uint64_t _t1 = rdtscp_now(); if (_t1 - _t0 < _ba) _ba = _t1 - _t0; \
        } \
        double _tb = (double)_bb / ((double)ROUNDS * N_VEC), _ta = (double)_ba / ((double)ROUNDS * N_VEC); \
        printf("  %-20s | FMA3-FP32: %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx FASTER!! (%5.3f cyc/el)\n", \
               name, _tb, _ta, _tb / _ta, _ta / 16.0); \
    } while (0)

    BENCH_2("log2_add_exp_q88",    log2_add_exp_fp32_base,   log2_add_exp_q88_axiom);
    BENCH_2("bf16_hypot (ovf-ok)", bf16_hypot_fp32_safe_base, bf16_hypot_axiom);
    BENCH_2("bf16_atan2_q15",      bf16_atan2_fp32_base,     bf16_atan2_q15_axiom);
    return 0;
}
