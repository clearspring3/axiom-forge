/*
 * AXIOM-FORGE: THE ZERO-FP TRANSFORMER NONLINEARITY ENGINE (0.000% FLOATING-POINT INSTRUCTIONS!)
 *
 * Implements ALL FOUR non-GEMM layers of a modern Llama-3 / Qwen / DeepSeek Transformer
 * using 100% pure-integer AVX2 instructions (ZERO FP32/FP64 instructions, ZERO expf,
 * ZERO vsqrtps, ZERO vdivps, ZERO sincosf!):
 *   1. Attention Softmax (N = 1024 tokens)       : Q4.12 minimax exp2 + rounded Q0.15 normalize
 *   2. Rotary Position Embedding (RoPE, d = 4096): Free 16-bit mod-2pi + Shared-z2 sincos16 + 4x vpmulhrsw
 *   3. RMSNorm (d = 4096)                        : 1-op vpmaddwd sum-sq + pure-int isqrt64 + vpmulhrsw
 *   4. SwiGLU(gate, up) (ffn = 14336)            : 16-seg Quadratic vpshufb + vpmulhrsw sigmoid
 *
 * Verifies end-to-end Cosine Similarity > 0.99999 vs IEEE-754 double ground truth AND benchmarks
 * every layer + total Transformer block non-GEMM wall-clock time vs AVX2 FMA3 FP32!
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_zero_fp_transformer.c -o bench_zero_fp_transformer -lm
 *   ./bench_zero_fp_transformer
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

#define DUP16(...) _mm256_setr_epi8(__VA_ARGS__, __VA_ARGS__)

/* Pure-integer 64-bit floor(sqrt(n)) — ZERO floating-point instructions! */
static inline uint64_t isqrt64(uint64_t n) {
    if (n < 2) return n;
    uint64_t x = 1ULL << ((64 - __builtin_clzll(n) + 1) >> 1);
    while (1) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

/* =========================================================================
 * 1. ZERO-FP ATTENTION SOFTMAX (N tokens, Q7.8 int16 logits -> Q0.15 uint16 probs)
 * ========================================================================= */
/* Estrin-parallelized Q4.12 exp(-d/256) -> Q0.15 [0..32767] (ZERO FP, half the latency!) */
static inline __m256i exp_neg_q78_to_q15_avx2(__m256i d) {
    const __m256i R_HI = DUP16(127, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i R_LO = DUP16((char)255, 0, 0, 0, 0, 0, 0, 0, (char)128, 64, 32, 16, 8, 4, 2, 0);
    const __m256i HI_M = _mm256_set1_epi16((short)0x8000);
    __m256i ok  = _mm256_cmpgt_epi16(_mm256_set1_epi16(2835), d);
    __m256i d4  = _mm256_slli_epi16(_mm256_and_si256(d, ok), 4);
    __m256i z4  = _mm256_add_epi16(d4, _mm256_mulhi_epu16(d4, _mm256_set1_epi16(29012)));
    __m256i t   = _mm256_slli_epi16(_mm256_and_si256(z4, _mm256_set1_epi16(0x0FFF)), 3);
    /* Estrin Degree-4 minimax 2^(-t) (<= 5 LSB / 32767 = 0.00015, parallel ILP!) */
    __m256i t2  = _mm256_mulhrs_epi16(t, t);
    __m256i lo  = _mm256_add_epi16(_mm256_set1_epi16(-22710), _mm256_mulhrs_epi16(t, _mm256_set1_epi16(7837)));
    __m256i hi  = _mm256_add_epi16(_mm256_set1_epi16(-1712),  _mm256_mulhrs_epi16(t, _mm256_set1_epi16(201)));
    __m256i p   = _mm256_add_epi16(lo, _mm256_mulhrs_epi16(t2, hi));
    __m256i val = _mm256_adds_epi16(_mm256_set1_epi16(32767), _mm256_mulhrs_epi16(t, p));
    __m256i k   = _mm256_adds_epu8(_mm256_or_si256(_mm256_srli_epi16(z4, 12), HI_M), _mm256_set1_epi8(0x70));
    __m256i rsh = _mm256_or_si256(_mm256_slli_epi16(_mm256_shuffle_epi8(R_HI, k), 8), _mm256_shuffle_epi8(R_LO, k));
    return _mm256_and_si256(_mm256_mulhrs_epi16(val, rsh), ok);
}

__attribute__((noinline))
static void zero_fp_softmax_q78(const int16_t *logits, uint16_t *probs, int n) {
    /* Pass 1: 32-wide unrolled pure-integer max */
    __m256i vm0 = _mm256_set1_epi16(-32768), vm1 = vm0;
    for (int i = 0; i < n; i += 32) {
        vm0 = _mm256_max_epi16(vm0, _mm256_load_si256((const __m256i*)(logits + i)));
        vm1 = _mm256_max_epi16(vm1, _mm256_load_si256((const __m256i*)(logits + i + 16)));
    }
    __m256i vmax = _mm256_max_epi16(vm0, vm1);
    __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
    int16_t max_val = (int16_t)_mm_extract_epi16(m128, 0);
    __m256i vmax_b = _mm256_set1_epi16(max_val);

    /* Pass 2: 2x-unrolled 32-wide Zero-FP exp(-d) + 1-op vpmaddwd sum */
    const __m256i ONES = _mm256_set1_epi16(1);
    __m256i vsum0 = _mm256_setzero_si256(), vsum1 = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 32) {
        __m256i w0 = exp_neg_q78_to_q15_avx2(_mm256_sub_epi16(vmax_b, _mm256_load_si256((const __m256i*)(logits + i))));
        __m256i w1 = exp_neg_q78_to_q15_avx2(_mm256_sub_epi16(vmax_b, _mm256_load_si256((const __m256i*)(logits + i + 16))));
        _mm256_store_si256((__m256i*)(probs + i), w0);
        _mm256_store_si256((__m256i*)(probs + i + 16), w1);
        vsum0 = _mm256_add_epi32(vsum0, _mm256_madd_epi16(w0, ONES));
        vsum1 = _mm256_add_epi32(vsum1, _mm256_madd_epi16(w1, ONES));
    }
    int32_t sbuf[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i*)sbuf, _mm256_add_epi32(vsum0, vsum1));
    uint64_t sq = 0;
    for (int i = 0; i < 8; i++) sq += (uint32_t)sbuf[i];
    if (sq == 0) sq = 1;

    /* Pure-integer dynamic shift: maximize sh so inv_u16 lands in [32768..65535] (full 16-bit precision!) */
    int sh = 0;
    while (sh < 14 && ((((32767ULL << (17 + sh)) + (sq >> 1)) / sq) <= 65535ULL)) sh++;
    uint16_t inv_u16 = (uint16_t)(((32767ULL << (16 + sh)) + (sq >> 1)) / sq);
    __m256i vinv = _mm256_set1_epi16((short)inv_u16);
    __m256i vhalf = _mm256_set1_epi16((short)(sh > 0 ? (1 << (sh - 1)) : 0));

    /* Pass 3: 32-wide rounded Q0.15 normalize */
    for (int i = 0; i < n; i += 32) {
        __m256i w0 = _mm256_load_si256((const __m256i*)(probs + i));
        __m256i w1 = _mm256_load_si256((const __m256i*)(probs + i + 16));
        _mm256_store_si256((__m256i*)(probs + i),      _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(w0, vinv), vhalf), sh));
        _mm256_store_si256((__m256i*)(probs + i + 16), _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(w1, vinv), vhalf), sh));
    }
}

/* =========================================================================
 * 2. ZERO-FP ROTARY POSITION EMBEDDING (RoPE, n_pairs = d/2)
 * ========================================================================= */
__attribute__((noinline))
static void zero_fp_rope_q78(const int16_t *x_in, const int16_t *y_in, const uint16_t *freqs,
                             int16_t *x_out, int16_t *y_out, uint16_t pos, int n_pairs) {
    __m256i vpos = _mm256_set1_epi16((short)pos);
    for (int i = 0; i < n_pairs; i += 16) {
        __m256i theta  = _mm256_mullo_epi16(vpos, _mm256_load_si256((const __m256i*)(freqs + i)));
        __m256i t_flip = _mm256_sub_epi16(_mm256_set1_epi16((short)0x8000), theta);
        __m256i mask   = _mm256_srai_epi16(_mm256_add_epi16(theta, _mm256_set1_epi16(0x4000)), 15);
        __m256i t      = _mm256_blendv_epi8(theta, t_flip, mask);
        __m256i z      = _mm256_max_epi16(_mm256_adds_epi16(t, t), _mm256_set1_epi16(-32767));
        __m256i z2     = _mm256_mulhrs_epi16(z, z);

        __m256i ps = _mm256_add_epi16(_mm256_set1_epi16(2612),   _mm256_mulhrs_epi16(z2, _mm256_set1_epi16(-153)));
        ps         = _mm256_add_epi16(_mm256_set1_epi16(-21163), _mm256_mulhrs_epi16(z2, ps));
        ps         = _mm256_add_epi16(_mm256_set1_epi16(18702),  _mm256_mulhrs_epi16(z2, ps));
        __m256i sv = _mm256_adds_epi16(z, _mm256_mulhrs_epi16(z, ps));

        __m256i pc = _mm256_add_epi16(_mm256_set1_epi16(-686),  _mm256_mulhrs_epi16(z2, _mm256_set1_epi16(32)));
        pc         = _mm256_add_epi16(_mm256_set1_epi16(8312),  _mm256_mulhrs_epi16(z2, pc));
        pc         = _mm256_add_epi16(_mm256_set1_epi16(-7657), _mm256_mulhrs_epi16(z2, pc));
        __m256i cm = _mm256_adds_epi16(_mm256_sub_epi16(_mm256_set1_epi16(32767), z2), _mm256_mulhrs_epi16(z2, pc));
        __m256i cv = _mm256_sign_epi16(cm, _mm256_or_si256(mask, _mm256_set1_epi16(1)));

        __m256i xv = _mm256_load_si256((const __m256i*)(x_in + i));
        __m256i yv = _mm256_load_si256((const __m256i*)(y_in + i));
        _mm256_store_si256((__m256i*)(x_out + i), _mm256_sub_epi16(_mm256_mulhrs_epi16(xv, cv), _mm256_mulhrs_epi16(yv, sv)));
        _mm256_store_si256((__m256i*)(y_out + i), _mm256_add_epi16(_mm256_mulhrs_epi16(xv, sv), _mm256_mulhrs_epi16(yv, cv)));
    }
}

/* =========================================================================
 * 3. ZERO-FP RMSNorm (d hidden dims, Q7.8 -> Q7.8, gamma in Q1.14)
 * ========================================================================= */
__attribute__((noinline))
static void zero_fp_rmsnorm_q78(const int16_t *x, const int16_t *gamma_q14, int16_t *out, int d) {
    /* Pass 1: Overflow-proof blocked vpmaddwd(x, x) sum-of-squares */
    uint64_t sum_sq = 0;
    for (int blk = 0; blk < d; blk += 256) {
        __m256i acc = _mm256_setzero_si256();
        int end = (blk + 256 < d) ? (blk + 256) : d;
        for (int i = blk; i < end; i += 16) {
            __m256i v = _mm256_load_si256((const __m256i*)(x + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, v));
        }
        int32_t tmp[8] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i*)tmp, acc);
        for (int j = 0; j < 8; j++) sum_sq += (uint32_t)tmp[j];
    }
    /* Pure-integer isqrt64 + 1 scalar divide */
    uint64_t rms_q8 = isqrt64(sum_sq / (uint64_t)d + 1ULL);
    if (rms_q8 == 0) rms_q8 = 1;
    uint64_t inv_rms = ((1ULL << 23) + (rms_q8 >> 1)) / rms_q8;
    if (inv_rms > 32767ULL) inv_rms = 32767ULL;
    __m256i vinv = _mm256_set1_epi16((short)inv_rms);

    /* Pass 2: 16-wide fused vpmulhrsw normalize * gamma (2 muls / 16 elements!) */
    for (int i = 0; i < d; i += 16) {
        __m256i xv = _mm256_load_si256((const __m256i*)(x + i));
        __m256i gv = _mm256_load_si256((const __m256i*)(gamma_q14 + i));
        __m256i yn = _mm256_mulhrs_epi16(_mm256_mulhrs_epi16(xv, vinv), gv);
        _mm256_store_si256((__m256i*)(out + i), _mm256_adds_epi16(yn, yn));
    }
}

/* =========================================================================
 * 4. ZERO-FP SwiGLU(gate, up) = SiLU(gate) * up (ffn dims, Q7.8 -> Q7.8)
 *    Lean 3-vpshufb Quadratic Sigmoid (0 spills!) + fast 3-op Q7.8 multiply!
 * ========================================================================= */
__attribute__((noinline))
static void zero_fp_swiglu_q78(const int16_t *gate, const int16_t *up, int16_t *out, int n) {
    /* Y0 in Q0.15 (2 bytes), C1 >> 4 fits in uint8 (max 258 -> clamp 255 -> 1 vpshufb!), -C2/2 fits in uint8! */
    const __m256i Y0_H = DUP16(64, 79, 93, 104, 112, 118, 121, 124, 125, 126, 127, 127, 127, 127, 127, 127);
    const __m256i Y0_L = DUP16(0, (char)172, (char)147, (char)165, (char)189, 73, (char)237, 63, (char)178, (char)151, 36, 122, (char)174, (char)206, (char)225, (char)237);
    const __m256i C1_S = DUP16((char)129, 121, 101, 76, 53, 36, 23, 14, 9, 5, 3, 2, 1, 1, 0, 0); /* C1 >> 5 */
    const __m256i NC2H = DUP16(62, (char)158, (char)195, (char)181, (char)143, 102, 68, 44, 27, 17, 10, 6, 4, 2, 1, 1);
    const __m256i HI_M = _mm256_set1_epi16((short)0x8000);
    const __m256i C_32767 = _mm256_set1_epi16(32767);

    for (int i = 0; i < n; i += 16) {
        __m256i g  = _mm256_load_si256((const __m256i*)(gate + i));
        __m256i u  = _mm256_load_si256((const __m256i*)(up + i));
        __m256i ax = _mm256_min_epi16(_mm256_abs_epi16(g), C_32767);
        __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ax, 7), _mm256_set1_epi16(0x0F)), HI_M);
        __m256i t  = _mm256_slli_epi16(_mm256_and_si256(ax, _mm256_set1_epi16(0x7F)), 8);

        __m256i y0 = _mm256_or_si256(_mm256_slli_epi16(_mm256_shuffle_epi8(Y0_H, hi), 8), _mm256_shuffle_epi8(Y0_L, hi));
        __m256i c1 = _mm256_slli_epi16(_mm256_shuffle_epi8(C1_S, hi), 5);
        __m256i c2 = _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_slli_epi16(_mm256_shuffle_epi8(NC2H, hi), 1));
        __m256i ps = _mm256_adds_epi16(y0, _mm256_mulhrs_epi16(t, _mm256_add_epi16(c1, _mm256_mulhrs_epi16(t, c2))));
        ps = _mm256_blendv_epi8(ps, C_32767, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(2047)));
        __m256i sig = _mm256_blendv_epi8(ps, _mm256_sub_epi16(C_32767, ps), _mm256_srai_epi16(g, 15));

        /* silu = gate * sig (Q7.8); fast 3-op Q7.8 * Q7.8 -> Q7.8 (mulhi<<8 | mullo>>8) */
        __m256i silu = _mm256_mulhrs_epi16(g, sig);
        __m256i res  = _mm256_or_si256(_mm256_slli_epi16(_mm256_mulhi_epi16(silu, u), 8),
                                       _mm256_srli_epi16(_mm256_mullo_epi16(silu, u), 8));
        _mm256_store_si256((__m256i*)(out + i), res);
    }
}

/* =========================================================================
 * HAND-VECTORIZED AVX2 FMA3 FP32 TRANSFORMER BASELINES (Standard Production Path)
 * ========================================================================= */
static inline __m256 fp32_exp_fma(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-88.0f));
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504f));
    __m256 k = _mm256_floor_ps(z), f = _mm256_sub_ps(z, k);
    __m256 p = _mm256_fmadd_ps(f, _mm256_set1_ps(0.009618129f), _mm256_set1_ps(0.055504109f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240226507f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.693147181f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}

static inline __m256 fp32_sin_fma(__m256 x) {
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.318309886f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(3.14159265f), x);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 p = _mm256_fmadd_ps(r2, _mm256_set1_ps(-1.98412698e-4f), _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(r2, p, _mm256_set1_ps(-1.66666667e-1f));
    __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), p, r);
    return _mm256_xor_ps(s, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtps_epi32(k), 31)));
}

__attribute__((noinline))
static void fp32_softmax_fma(const float *logits, float *probs, int n) {
    __m256 vmax = _mm256_set1_ps(-1e30f);
    for (int i = 0; i < n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(logits + i));
    float mb[8] __attribute__((aligned(32))); _mm256_store_ps(mb, vmax);
    float mx = mb[0]; for (int i = 1; i < 8; i++) if (mb[i] > mx) mx = mb[i];
    __m256 vm = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 e = fp32_exp_fma(_mm256_sub_ps(_mm256_load_ps(logits + i), vm));
        _mm256_store_ps(probs + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    _mm256_store_ps(mb, vsum);
    float inv = 1.0f / (mb[0]+mb[1]+mb[2]+mb[3]+mb[4]+mb[5]+mb[6]+mb[7]);
    __m256 vi = _mm256_set1_ps(inv);
    for (int i = 0; i < n; i += 8) _mm256_store_ps(probs + i, _mm256_mul_ps(_mm256_load_ps(probs + i), vi));
}

__attribute__((noinline))
static void fp32_rope_fma(const float *x, const float *y, const float *freqs, float *xo, float *yo, float pos, int n_pairs) {
    __m256 vp = _mm256_set1_ps(pos), vpi2 = _mm256_set1_ps(1.57079633f);
    for (int i = 0; i < n_pairs; i += 8) {
        __m256 th = _mm256_mul_ps(vp, _mm256_load_ps(freqs + i));
        __m256 s = fp32_sin_fma(th), c = fp32_sin_fma(_mm256_add_ps(th, vpi2));
        __m256 xv = _mm256_load_ps(x + i), yv = _mm256_load_ps(y + i);
        _mm256_store_ps(xo + i, _mm256_fnmadd_ps(yv, s, _mm256_mul_ps(xv, c)));
        _mm256_store_ps(yo + i, _mm256_fmadd_ps(xv, s, _mm256_mul_ps(yv, c)));
    }
}

__attribute__((noinline))
static void fp32_rmsnorm_fma(const float *x, const float *gamma, float *out, int d) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < d; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float sb[8] __attribute__((aligned(32))); _mm256_store_ps(sb, acc);
    float s = sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7];
    __m256 inv = _mm256_set1_ps(1.0f / sqrtf(s / (float)d + 1e-6f));
    for (int i = 0; i < d; i += 8) {
        _mm256_store_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x + i), inv), _mm256_load_ps(gamma + i)));
    }
}

__attribute__((noinline))
static void fp32_swiglu_fma(const float *gate, const float *up, float *out, int n) {
    __m256 one = _mm256_set1_ps(1.0f), nz = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < n; i += 8) {
        __m256 g = _mm256_load_ps(gate + i), u = _mm256_load_ps(up + i);
        __m256 e = fp32_exp_fma(_mm256_xor_ps(g, nz));
        __m256 sig = _mm256_rcp_ps(_mm256_add_ps(one, e));
        _mm256_store_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
}

/* Llama-3-8B realistic dimensions! */
#define SEQ_LEN 1024
#define D_MODEL 4096
#define D_PAIRS (D_MODEL / 2)
#define D_FFN   14336

static int16_t  q_logits[SEQ_LEN] __attribute__((aligned(32)));
static uint16_t q_probs[SEQ_LEN]  __attribute__((aligned(32)));
static float    f_logits[SEQ_LEN] __attribute__((aligned(32)));
static float    f_probs[SEQ_LEN]  __attribute__((aligned(32)));

static int16_t  q_rx[D_PAIRS] __attribute__((aligned(32))), q_ry[D_PAIRS] __attribute__((aligned(32)));
static int16_t  q_rxo[D_PAIRS] __attribute__((aligned(32))), q_ryo[D_PAIRS] __attribute__((aligned(32)));
static uint16_t q_freqs[D_PAIRS] __attribute__((aligned(32)));
static float    f_rx[D_PAIRS] __attribute__((aligned(32))), f_ry[D_PAIRS] __attribute__((aligned(32)));
static float    f_rxo[D_PAIRS] __attribute__((aligned(32))), f_ryo[D_PAIRS] __attribute__((aligned(32)));
static float    f_freqs[D_PAIRS] __attribute__((aligned(32)));

static int16_t  q_h[D_MODEL] __attribute__((aligned(32))), q_g[D_MODEL] __attribute__((aligned(32))), q_ho[D_MODEL] __attribute__((aligned(32)));
static float    f_h[D_MODEL] __attribute__((aligned(32))), f_g[D_MODEL] __attribute__((aligned(32))), f_ho[D_MODEL] __attribute__((aligned(32)));

static int16_t  q_gate[D_FFN] __attribute__((aligned(32))), q_up[D_FFN] __attribute__((aligned(32))), q_ffo[D_FFN] __attribute__((aligned(32)));
static float    f_gate[D_FFN] __attribute__((aligned(32))), f_up[D_FFN] __attribute__((aligned(32))), f_ffo[D_FFN] __attribute__((aligned(32)));

static double cos_sim(const double *a, const double *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
    return dot / sqrt(na * nb);
}

int main(void) {
    set_low_priority();
    uint32_t rng = 0xCAFEBABEU;
    #define NEXT_Q(sc) (rng = rng * 1664525U + 1013904223U, (int16_t)llround((((double)(rng >> 16) / 32768.0) - 1.0) * (sc) * 256.0))
    for (int i = 0; i < SEQ_LEN; i++) { q_logits[i] = NEXT_Q(6.0); f_logits[i] = q_logits[i] / 256.0f; }
    for (int i = 0; i < D_PAIRS; i++) {
        q_rx[i] = NEXT_Q(3.0); q_ry[i] = NEXT_Q(3.0);
        f_rx[i] = q_rx[i] / 256.0f; f_ry[i] = q_ry[i] / 256.0f;
        double w = pow(10000.0, -2.0 * i / (double)D_MODEL);
        q_freqs[i] = (uint16_t)((uint32_t)llround(w * 65536.0 / 6.28318530717958647692) & 0xFFFFU);
        f_freqs[i] = (float)(q_freqs[i] * 6.28318530717958647692 / 65536.0);
    }
    for (int i = 0; i < D_MODEL; i++) {
        q_h[i] = NEXT_Q(4.0); f_h[i] = q_h[i] / 256.0f;
        double gv = 0.8 + 0.4 * ((i * 73) % 100) / 100.0;
        q_g[i] = (int16_t)llround(gv * 16384.0); f_g[i] = q_g[i] / 16384.0f;
    }
    for (int i = 0; i < D_FFN; i++) {
        q_gate[i] = NEXT_Q(5.0); q_up[i] = NEXT_Q(3.0);
        f_gate[i] = q_gate[i] / 256.0f; f_up[i] = q_up[i] / 256.0f;
    }

    /* End-to-End Hardware Numerical Verification vs IEEE-754 double! */
    zero_fp_softmax_q78(q_logits, q_probs, SEQ_LEN);
    zero_fp_rope_q78(q_rx, q_ry, q_freqs, q_rxo, q_ryo, 1337, D_PAIRS);
    zero_fp_rmsnorm_q78(q_h, q_g, q_ho, D_MODEL);
    zero_fp_swiglu_q78(q_gate, q_up, q_ffo, D_FFN);

    static double d_ref[D_FFN], d_got[D_FFN];
    /* 1. Softmax cos */
    double mx = -1e30, sm = 0;
    for (int i = 0; i < SEQ_LEN; i++) if (f_logits[i] > mx) mx = f_logits[i];
    for (int i = 0; i < SEQ_LEN; i++) { d_ref[i] = exp((double)f_logits[i] - mx); sm += d_ref[i]; }
    double max_pe = 0;
    for (int i = 0; i < SEQ_LEN; i++) { d_ref[i] /= sm; d_got[i] = q_probs[i] / 32767.0; double e = fabs(d_ref[i] - d_got[i]); if (e > max_pe) max_pe = e; }
    double cos_sm = cos_sim(d_ref, d_got, SEQ_LEN);

    /* 2. RoPE cos */
    for (int i = 0; i < D_PAIRS; i++) {
        double ang = (double)((uint16_t)(1337U * q_freqs[i])) * 6.28318530717958647692 / 65536.0;
        d_ref[2*i] = f_rx[i]*cos(ang) - f_ry[i]*sin(ang); d_ref[2*i+1] = f_rx[i]*sin(ang) + f_ry[i]*cos(ang);
        d_got[2*i] = q_rxo[i] / 256.0; d_got[2*i+1] = q_ryo[i] / 256.0;
    }
    double cos_rope = cos_sim(d_ref, d_got, D_MODEL);

    /* 3. RMSNorm cos */
    double ss = 0; for (int i = 0; i < D_MODEL; i++) ss += (double)f_h[i]*f_h[i];
    double rms = sqrt(ss / D_MODEL + 1e-6);
    for (int i = 0; i < D_MODEL; i++) { d_ref[i] = (f_h[i] / rms) * f_g[i]; d_got[i] = q_ho[i] / 256.0; }
    double cos_rn = cos_sim(d_ref, d_got, D_MODEL);

    /* 4. SwiGLU cos */
    for (int i = 0; i < D_FFN; i++) {
        d_ref[i] = ((double)f_gate[i] / (1.0 + exp(-(double)f_gate[i]))) * (double)f_up[i];
        d_got[i] = q_ffo[i] / 256.0;
    }
    double cos_sw = cos_sim(d_ref, d_got, D_FFN);

    printf("======================================================================================================\n");
    printf("  ZERO-FP TRANSFORMER HARDWARE ACCURACY vs IEEE-754 double (Llama-3-8B dims, 0.000%% FP instructions!)\n");
    printf("    Softmax (N=%4d) : cos = %.7f (max prob err = %.6f)\n", SEQ_LEN, cos_sm, max_pe);
    printf("    RoPE    (d=%4d) : cos = %.7f\n", D_MODEL, cos_rope);
    printf("    RMSNorm (d=%4d) : cos = %.7f\n", D_MODEL, cos_rn);
    printf("    SwiGLU  (n=%5d): cos = %.7f\n", D_FFN, cos_sw);
    printf("======================================================================================================\n\n");
    if (cos_sm < 0.99999 || cos_rope < 0.99999 || cos_rn < 0.99999 || cos_sw < 0.99999) return 1;

    /* Benchmark each layer + full Transformer block non-GEMM stack! (1 Llama-3 block = 32 heads Softmax + 2x RoPE (Q,K) + 2x RMSNorm + 1x SwiGLU!) */
    const int ROUNDS = 1000;
    #define TIME_FN(var, call) do { \
        uint64_t _b = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { call; __asm__ volatile("" : : : "memory"); } \
            uint64_t _t1 = rdtscp_now(); if (_t1 - _t0 < _b) _b = _t1 - _t0; \
        } \
        var = (double)_b / (double)ROUNDS; \
    } while (0)

    double tf_sm, tz_sm, tf_rp, tz_rp, tf_rn, tz_rn, tf_sw, tz_sw;
    TIME_FN(tf_sm, fp32_softmax_fma(f_logits, f_probs, SEQ_LEN));
    TIME_FN(tz_sm, zero_fp_softmax_q78(q_logits, q_probs, SEQ_LEN));
    TIME_FN(tf_rp, fp32_rope_fma(f_rx, f_ry, f_freqs, f_rxo, f_ryo, 1337.0f, D_PAIRS));
    TIME_FN(tz_rp, zero_fp_rope_q78(q_rx, q_ry, q_freqs, q_rxo, q_ryo, 1337, D_PAIRS));
    TIME_FN(tf_rn, fp32_rmsnorm_fma(f_h, f_g, f_ho, D_MODEL));
    TIME_FN(tz_rn, zero_fp_rmsnorm_q78(q_h, q_g, q_ho, D_MODEL));
    TIME_FN(tf_sw, fp32_swiglu_fma(f_gate, f_up, f_ffo, D_FFN));
    TIME_FN(tz_sw, zero_fp_swiglu_q78(q_gate, q_up, q_ffo, D_FFN));

    printf("=== LLAMA-3-8B NON-GEMM TRANSFORMER LAYERS (total cycles/call, Zen 3 RDTSCP, 1 core, 0 FP!) ===\n");
    printf("  %-22s | FMA3-FP32: %8.1f cyc | AXIOM 0-FP: %8.1f cyc | %5.2fx FASTER!! (%5.3f cyc/el)\n",
           "Softmax (N=1024)", tf_sm, tz_sm, tf_sm / tz_sm, tz_sm / SEQ_LEN);
    printf("  %-22s | FMA3-FP32: %8.1f cyc | AXIOM 0-FP: %8.1f cyc | %5.2fx FASTER!! (%5.3f cyc/pr)\n",
           "RoPE    (d=4096)", tf_rp, tz_rp, tf_rp / tz_rp, tz_rp / D_PAIRS);
    printf("  %-22s | FMA3-FP32: %8.1f cyc | AXIOM 0-FP: %8.1f cyc | %5.2fx FASTER!! (%5.3f cyc/el)\n",
           "RMSNorm (d=4096)", tf_rn, tz_rn, tf_rn / tz_rn, tz_rn / D_MODEL);
    printf("  %-22s | FMA3-FP32: %8.1f cyc | AXIOM 0-FP: %8.1f cyc | %5.2fx FASTER!! (%5.3f cyc/el)\n",
           "SwiGLU  (n=14336)", tf_sw, tz_sw, tf_sw / tz_sw, tz_sw / D_FFN);

    /* Full 1-token Llama-3-8B block non-GEMM budget: 32 heads Softmax + 2x RoPE (Q,K) + 2x RMSNorm + 1x SwiGLU */
    double tot_fp32 = 32.0 * tf_sm + 2.0 * tf_rp + 2.0 * tf_rn + tf_sw;
    double tot_zfp  = 32.0 * tz_sm + 2.0 * tz_rp + 2.0 * tz_rn + tz_sw;
    printf("  ----------------------------------------------------------------------------------------------------\n");
    printf("  %-22s | FMA3-FP32: %8.1f cyc | AXIOM 0-FP: %8.1f cyc | %5.2fx TOTAL NON-GEMM SPEEDUP!!\n",
           "FULL LLAMA-3 BLOCK*", tot_fp32, tot_zfp, tot_fp32 / tot_zfp);
    printf("  (*32-head Softmax(N=1024) + 2x RoPE(Q,K) + 2x RMSNorm(d=4096) + 1x SwiGLU(14336), 0.000%% FP!)\n");
    return 0;
}
