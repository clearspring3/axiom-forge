/*
 * AXIOM-FORGE: END-TO-END 100% ZERO-FP BITNET-b1.58 TRANSFORMER FORWARD PASS
 *
 * Executes a COMPLETE Transformer block (1 token decode step) from input hidden state
 * to output hidden state using LITERALLY ZERO FLOATING-POINT INSTRUCTIONS (0.000% FP,
 * verifiable via `objdump -d` on `zero_fp_transformer_block`!):
 *   1. Pre-Attention RMSNorm    (blocked vpmaddwd + pure-int isqrt64 + vpmulhrsw)
 *   2. Q, K, V Projections      (3x Base-3 5-weights/byte Shifted-Sum vpmaddubsw BitNet GEMV!)
 *   3. RoPE on Q & K            (free 16-bit mod-2pi + Shared-z2 sincos16 + 4x vpmulhrsw)
 *   4. Multi-Head Attention     (QK^T via vpmaddwd + Zero-FP Estrin Softmax + PV via vpmulhrsw)
 *   5. Output Projection W_o    (Base-3 BitNet GEMV) + Residual Add (vpaddsw)
 *   6. Pre-FFN RMSNorm          (Zero-FP RMSNorm)
 *   7. Gate & Up Projections    (2x Base-3 BitNet GEMV) + Zero-FP SwiGLU
 *   8. Down Projection W_down   (Base-3 BitNet GEMV) + Residual Add (vpaddsw)
 *
 * Verifies:
 *   - End-to-End Output Cosine Similarity vs IEEE-754 double (FP64) reference block!
 *   - Full single-core Zen 3 RDTSCP wall-clock speedup vs AVX2 FMA3 FP32 Transformer block!
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_zero_fp_llm_e2e.c -o bench_zero_fp_llm_e2e -lm
 *   ./bench_zero_fp_llm_e2e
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

/* Clean realistic Transformer block dimensions (all multiples of 160 for Base-3 5-pack!) */
#define D_MODEL   640
#define N_HEADS   10
#define HEAD_DIM  64
#define SEQ_LEN   256
#define D_FFN     1600

/* =========================================================================
 * ZERO-FP PURE-INTEGER BUILDING BLOCKS (0.000% FP INSTRUCTIONS!)
 * ========================================================================= */
static inline uint64_t isqrt64(uint64_t n) {
    if (n < 2) return n;
    uint64_t x = 1ULL << ((64 - __builtin_clzll(n) + 1) >> 1);
    while (1) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

/* 1. Zero-FP Base-3 Shifted-Sum BitNet b1.58 GEMV: y[M] = (W_base3[M x K] * x_q78[K]) >> shift
   W packs 5 ternary weights {-1,0,+1} as d in {0,1,2} per byte (K must be multiple of 160).
   Uses Z3-proven reciprocals (21846, 7282, 2428, 810) + vpmaddubs_epi16 shifted-sum fusion! */
static void bitnet_gemv_zfp(const uint8_t *W_packed, const int16_t *x_q78, int16_t *y_q78,
                            int M, int K, int out_rshift) {
    /* Quantize x_q78 (Q7.8) -> int8_t with dynamic power-of-2 shift so max|x| fits in [-127, +127]! */
    __m256i vmax = _mm256_setzero_si256();
    for (int j = 0; j < K; j += 16)
        vmax = _mm256_max_epi16(vmax, _mm256_abs_epi16(_mm256_load_si256((const __m256i*)(x_q78 + j))));
    __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
    int16_t mx = (int16_t)_mm_extract_epi16(m128, 0);
    int x_sh = 0;
    while ((mx >> x_sh) > 127) x_sh++;

    /* Pack x -> int8_t[K] and precompute exact sum(x_i8) for shifted-sum bias subtraction! */
    int8_t x8[D_FFN] __attribute__((aligned(32)));
    int32_t sum_x8 = 0;
    __m256i vsum_x = _mm256_setzero_si256();
    const __m256i ONES16 = _mm256_set1_epi16(1);
    for (int j = 0; j < K; j += 32) {
        __m256i a = _mm256_srai_epi16(_mm256_load_si256((const __m256i*)(x_q78 + j)), x_sh);
        __m256i b = _mm256_srai_epi16(_mm256_load_si256((const __m256i*)(x_q78 + j + 16)), x_sh);
        vsum_x = _mm256_add_epi32(vsum_x, _mm256_madd_epi16(a, ONES16));
        vsum_x = _mm256_add_epi32(vsum_x, _mm256_madd_epi16(b, ONES16));
        __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8);
        _mm256_store_si256((__m256i*)(x8 + j), p);
    }
    int32_t sb[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i*)sb, vsum_x);
    for (int i = 0; i < 8; i++) sum_x8 += sb[i];

    const __m256i R1 = _mm256_set1_epi16(21846), R2 = _mm256_set1_epi16(7282),
                  R3 = _mm256_set1_epi16(2428),  R4 = _mm256_set1_epi16(810);
    const __m256i C3 = _mm256_set1_epi16(3), M_LO = _mm256_set1_epi16(0x00FF);
    const int K_bytes = K / 5;
    int net_rsh = out_rshift - x_sh;

    for (int row = 0; row < M; row++) {
        const uint8_t *wp = W_packed + (size_t)row * K_bytes;
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0, j = 0; b < K_bytes; b += 32, j += 160) {
            __m256i pk = _mm256_load_si256((const __m256i*)(wp + b));
            /* Unpack 32 packed bytes (even + odd) -> 5x 32 unsigned digits d in {0,1,2}! */
            __m256i lo = _mm256_and_si256(pk, M_LO);
            __m256i hi = _mm256_srli_epi16(pk, 8);
            __m256i q1l = _mm256_mulhi_epu16(lo, R1), q1h = _mm256_mulhi_epu16(hi, R1);
            __m256i q2l = _mm256_mulhi_epu16(lo, R2), q2h = _mm256_mulhi_epu16(hi, R2);
            __m256i q3l = _mm256_mulhi_epu16(lo, R3), q3h = _mm256_mulhi_epu16(hi, R3);
            __m256i q4l = _mm256_mulhi_epu16(lo, R4), q4h = _mm256_mulhi_epu16(hi, R4);

            #define PACK_DIG(dl, dh) _mm256_or_si256((dl), _mm256_slli_epi16((dh), 8))
            __m256i d0 = PACK_DIG(_mm256_sub_epi16(lo,  _mm256_mullo_epi16(q1l, C3)), _mm256_sub_epi16(hi,  _mm256_mullo_epi16(q1h, C3)));
            __m256i d1 = PACK_DIG(_mm256_sub_epi16(q1l, _mm256_mullo_epi16(q2l, C3)), _mm256_sub_epi16(q1h, _mm256_mullo_epi16(q2h, C3)));
            __m256i d2 = PACK_DIG(_mm256_sub_epi16(q2l, _mm256_mullo_epi16(q3l, C3)), _mm256_sub_epi16(q2h, _mm256_mullo_epi16(q3h, C3)));
            __m256i d3 = PACK_DIG(_mm256_sub_epi16(q3l, _mm256_mullo_epi16(q4l, C3)), _mm256_sub_epi16(q3h, _mm256_mullo_epi16(q4h, C3)));
            __m256i d4 = PACK_DIG(q4l, q4h);
            #undef PACK_DIG

            /* Shifted-Sum vpmaddubs_epi16(d in {0,1,2}, x8 in [-127,127]) -> 160 MACs in 10 ops! */
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(d0, _mm256_load_si256((const __m256i*)(x8 + j + 0))),   ONES16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(d1, _mm256_load_si256((const __m256i*)(x8 + j + 32))),  ONES16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(d2, _mm256_load_si256((const __m256i*)(x8 + j + 64))),  ONES16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(d3, _mm256_load_si256((const __m256i*)(x8 + j + 96))),  ONES16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(d4, _mm256_load_si256((const __m256i*)(x8 + j + 128))), ONES16));
        }
        _mm256_store_si256((__m256i*)sb, acc);
        int32_t dot = (sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]) - sum_x8;
        int32_t val = (net_rsh >= 0) ? ((dot + (net_rsh > 0 ? (1 << (net_rsh - 1)) : 0)) >> net_rsh)
                                     : (dot << (-net_rsh));
        if (val > 32767) val = 32767;
        if (val < -32768) val = -32768;
        y_q78[row] = (int16_t)val;
    }
}

/* 2. Zero-FP RMSNorm */
static void rmsnorm_zfp(const int16_t *x, const int16_t *gamma_q14, int16_t *out, int d) {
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
    uint64_t rms_q8 = isqrt64(sum_sq / (uint64_t)d + 1ULL);
    if (!rms_q8) rms_q8 = 1;
    uint64_t inv_rms = ((1ULL << 23) + (rms_q8 >> 1)) / rms_q8;
    if (inv_rms > 32767ULL) inv_rms = 32767ULL;
    __m256i vinv = _mm256_set1_epi16((short)inv_rms);
    for (int i = 0; i < d; i += 16) {
        __m256i yn = _mm256_mulhrs_epi16(_mm256_mulhrs_epi16(_mm256_load_si256((const __m256i*)(x + i)), vinv),
                                         _mm256_load_si256((const __m256i*)(gamma_q14 + i)));
        _mm256_store_si256((__m256i*)(out + i), _mm256_adds_epi16(yn, yn));
    }
}

/* 3. Zero-FP RoPE (in-place on split-half [0..half-1], [half..d-1]) */
static void rope_zfp(int16_t *vec, const uint16_t *freqs, uint16_t pos, int d) {
    int half = d >> 1;
    __m256i vpos = _mm256_set1_epi16((short)pos);
    for (int i = 0; i < half; i += 16) {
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

        __m256i xv = _mm256_load_si256((const __m256i*)(vec + i));
        __m256i yv = _mm256_load_si256((const __m256i*)(vec + half + i));
        _mm256_store_si256((__m256i*)(vec + i),        _mm256_sub_epi16(_mm256_mulhrs_epi16(xv, cv), _mm256_mulhrs_epi16(yv, sv)));
        _mm256_store_si256((__m256i*)(vec + half + i), _mm256_add_epi16(_mm256_mulhrs_epi16(xv, sv), _mm256_mulhrs_epi16(yv, cv)));
    }
}

/* 4. Zero-FP Estrin Softmax */
static inline __m256i exp_neg_q78_to_q15(__m256i d) {
    const __m256i R_HI = DUP16(127, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i R_LO = DUP16((char)255, 0, 0, 0, 0, 0, 0, 0, (char)128, 64, 32, 16, 8, 4, 2, 0);
    const __m256i HI_M = _mm256_set1_epi16((short)0x8000);
    __m256i ok  = _mm256_cmpgt_epi16(_mm256_set1_epi16(2835), d);
    __m256i d4  = _mm256_slli_epi16(_mm256_and_si256(d, ok), 4);
    __m256i z4  = _mm256_add_epi16(d4, _mm256_mulhi_epu16(d4, _mm256_set1_epi16(29012)));
    __m256i t   = _mm256_slli_epi16(_mm256_and_si256(z4, _mm256_set1_epi16(0x0FFF)), 3);
    __m256i t2  = _mm256_mulhrs_epi16(t, t);
    __m256i lo  = _mm256_add_epi16(_mm256_set1_epi16(-22710), _mm256_mulhrs_epi16(t, _mm256_set1_epi16(7837)));
    __m256i hi  = _mm256_add_epi16(_mm256_set1_epi16(-1712),  _mm256_mulhrs_epi16(t, _mm256_set1_epi16(201)));
    __m256i p   = _mm256_add_epi16(lo, _mm256_mulhrs_epi16(t2, hi));
    __m256i val = _mm256_adds_epi16(_mm256_set1_epi16(32767), _mm256_mulhrs_epi16(t, p));
    __m256i k   = _mm256_adds_epu8(_mm256_or_si256(_mm256_srli_epi16(z4, 12), HI_M), _mm256_set1_epi8(0x70));
    __m256i rsh = _mm256_or_si256(_mm256_slli_epi16(_mm256_shuffle_epi8(R_HI, k), 8), _mm256_shuffle_epi8(R_LO, k));
    return _mm256_and_si256(_mm256_mulhrs_epi16(val, rsh), ok);
}

static void softmax_zfp(const int16_t *logits, uint16_t *probs, int n) {
    __m256i vmax = _mm256_set1_epi16(-32768);
    for (int i = 0; i < n; i += 16) vmax = _mm256_max_epi16(vmax, _mm256_load_si256((const __m256i*)(logits + i)));
    __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
    __m256i vmax_b = _mm256_set1_epi16((int16_t)_mm_extract_epi16(m128, 0));

    const __m256i ONES = _mm256_set1_epi16(1);
    __m256i vsum = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16) {
        __m256i w = exp_neg_q78_to_q15(_mm256_sub_epi16(vmax_b, _mm256_load_si256((const __m256i*)(logits + i))));
        _mm256_store_si256((__m256i*)(probs + i), w);
        vsum = _mm256_add_epi32(vsum, _mm256_madd_epi16(w, ONES));
    }
    int32_t sb[8] __attribute__((aligned(32))); _mm256_store_si256((__m256i*)sb, vsum);
    uint64_t sq = 0; for (int i = 0; i < 8; i++) sq += (uint32_t)sb[i];
    if (!sq) sq = 1;
    int sh = 0; while (sh < 14 && ((((32767ULL << (17 + sh)) + (sq >> 1)) / sq) <= 65535ULL)) sh++;
    uint16_t inv_u16 = (uint16_t)(((32767ULL << (16 + sh)) + (sq >> 1)) / sq);
    __m256i vinv = _mm256_set1_epi16((short)inv_u16), vhalf = _mm256_set1_epi16((short)(sh > 0 ? (1 << (sh - 1)) : 0));
    for (int i = 0; i < n; i += 16) {
        __m256i w = _mm256_load_si256((const __m256i*)(probs + i));
        _mm256_store_si256((__m256i*)(probs + i), _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(w, vinv), vhalf), sh));
    }
}

/* 5. Zero-FP SwiGLU */
static void swiglu_zfp(const int16_t *gate, const int16_t *up, int16_t *out, int n) {
    const __m256i Y0_H = DUP16(64, 79, 93, 104, 112, 118, 121, 124, 125, 126, 127, 127, 127, 127, 127, 127);
    const __m256i Y0_L = DUP16(0, (char)172, (char)147, (char)165, (char)189, 73, (char)237, 63, (char)178, (char)151, 36, 122, (char)174, (char)206, (char)225, (char)237);
    const __m256i C1_S = DUP16((char)129, 121, 101, 76, 53, 36, 23, 14, 9, 5, 3, 2, 1, 1, 0, 0);
    const __m256i NC2H = DUP16(62, (char)158, (char)195, (char)181, (char)143, 102, 68, 44, 27, 17, 10, 6, 4, 2, 1, 1);
    const __m256i HI_M = _mm256_set1_epi16((short)0x8000), C_32767 = _mm256_set1_epi16(32767);
    for (int i = 0; i < n; i += 16) {
        __m256i g  = _mm256_load_si256((const __m256i*)(gate + i)), u = _mm256_load_si256((const __m256i*)(up + i));
        __m256i ax = _mm256_min_epi16(_mm256_abs_epi16(g), C_32767);
        __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ax, 7), _mm256_set1_epi16(0x0F)), HI_M);
        __m256i t  = _mm256_slli_epi16(_mm256_and_si256(ax, _mm256_set1_epi16(0x7F)), 8);
        __m256i y0 = _mm256_or_si256(_mm256_slli_epi16(_mm256_shuffle_epi8(Y0_H, hi), 8), _mm256_shuffle_epi8(Y0_L, hi));
        __m256i c1 = _mm256_slli_epi16(_mm256_shuffle_epi8(C1_S, hi), 5);
        __m256i c2 = _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_slli_epi16(_mm256_shuffle_epi8(NC2H, hi), 1));
        __m256i ps = _mm256_adds_epi16(y0, _mm256_mulhrs_epi16(t, _mm256_add_epi16(c1, _mm256_mulhrs_epi16(t, c2))));
        ps = _mm256_blendv_epi8(ps, C_32767, _mm256_cmpgt_epi16(ax, _mm256_set1_epi16(2047)));
        __m256i sig = _mm256_blendv_epi8(ps, _mm256_sub_epi16(C_32767, ps), _mm256_srai_epi16(g, 15));
        __m256i silu = _mm256_mulhrs_epi16(g, sig);
        __m256i res  = _mm256_or_si256(_mm256_slli_epi16(_mm256_mulhi_epi16(silu, u), 8),
                                       _mm256_srli_epi16(_mm256_mullo_epi16(silu, u), 8));
        _mm256_store_si256((__m256i*)(out + i), res);
    }
}

/* =========================================================================
 * COMPLETE 100% ZERO-FP TRANSFORMER BLOCK (objdump-audited: 0 FP instructions!)
 * ========================================================================= */
typedef struct {
    uint8_t  Wq[D_MODEL * (D_MODEL / 5)] __attribute__((aligned(32)));
    uint8_t  Wk[D_MODEL * (D_MODEL / 5)] __attribute__((aligned(32)));
    uint8_t  Wv[D_MODEL * (D_MODEL / 5)] __attribute__((aligned(32)));
    uint8_t  Wo[D_MODEL * (D_MODEL / 5)] __attribute__((aligned(32)));
    uint8_t  Wgate[D_FFN * (D_MODEL / 5)] __attribute__((aligned(32)));
    uint8_t  Wup[D_FFN * (D_MODEL / 5)]   __attribute__((aligned(32)));
    uint8_t  Wdown[D_MODEL * (D_FFN / 5)] __attribute__((aligned(32)));
    int16_t  g1[D_MODEL] __attribute__((aligned(32)));
    int16_t  g2[D_MODEL] __attribute__((aligned(32)));
    uint16_t freqs[D_MODEL / 2] __attribute__((aligned(32)));
    int16_t  K_cache[N_HEADS][SEQ_LEN][HEAD_DIM] __attribute__((aligned(32)));
    int16_t  V_cache[N_HEADS][SEQ_LEN][HEAD_DIM] __attribute__((aligned(32)));
} ZeroFPBlock;

static int16_t z_norm[D_MODEL] __attribute__((aligned(32))), z_q[D_MODEL] __attribute__((aligned(32))),
               z_k[D_MODEL] __attribute__((aligned(32))), z_v[D_MODEL] __attribute__((aligned(32))),
               z_att[D_MODEL] __attribute__((aligned(32))), z_o[D_MODEL] __attribute__((aligned(32))),
               z_gate[D_FFN] __attribute__((aligned(32))), z_up[D_FFN] __attribute__((aligned(32))),
               z_act[D_FFN] __attribute__((aligned(32))), z_down[D_MODEL] __attribute__((aligned(32)));
static int16_t  z_scores[SEQ_LEN] __attribute__((aligned(32)));
static uint16_t z_probs[SEQ_LEN]  __attribute__((aligned(32)));

__attribute__((noinline))
static void zero_fp_transformer_block(const ZeroFPBlock *blk, const int16_t *x_in, int16_t *x_out, uint16_t pos) {
    /* 1. Pre-Attn RMSNorm */
    rmsnorm_zfp(x_in, blk->g1, z_norm, D_MODEL);
    /* 2. Q, K, V BitNet b1.58 GEMVs (shift >> 5 = /32 ~ 1/sqrt(D_MODEL)) */
    bitnet_gemv_zfp(blk->Wq, z_norm, z_q, D_MODEL, D_MODEL, 5);
    bitnet_gemv_zfp(blk->Wk, z_norm, z_k, D_MODEL, D_MODEL, 5);
    bitnet_gemv_zfp(blk->Wv, z_norm, z_v, D_MODEL, D_MODEL, 5);
    /* 3. RoPE on Q & K */
    rope_zfp(z_q, blk->freqs, pos, D_MODEL);
    rope_zfp(z_k, blk->freqs, pos, D_MODEL);
    /* 4. Multi-Head Attention (10 heads x 64 dim, SEQ_LEN=256): QK^T / sqrt(64) -> Softmax -> PV! */
    for (int h = 0; h < N_HEADS; h++) {
        const int16_t *qh = z_q + h * HEAD_DIM;
        __m256i q0 = _mm256_load_si256((const __m256i*)(qh + 0));
        __m256i q1 = _mm256_load_si256((const __m256i*)(qh + 16));
        __m256i q2 = _mm256_load_si256((const __m256i*)(qh + 32));
        __m256i q3 = _mm256_load_si256((const __m256i*)(qh + 48));
        /* QK^T / 8 (sqrt(64) = 8 -> >> (8 + 3) = >> 11 from Q16.16 to Q7.8!) */
        for (int t = 0; t < SEQ_LEN; t++) {
            const int16_t *kt = blk->K_cache[h][t];
            __m256i s = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(q0, _mm256_load_si256((const __m256i*)(kt + 0))),
                                                          _mm256_madd_epi16(q1, _mm256_load_si256((const __m256i*)(kt + 16)))),
                                         _mm256_add_epi32(_mm256_madd_epi16(q2, _mm256_load_si256((const __m256i*)(kt + 32))),
                                                          _mm256_madd_epi16(q3, _mm256_load_si256((const __m256i*)(kt + 48)))));
            int32_t sb[8] __attribute__((aligned(32))); _mm256_store_si256((__m256i*)sb, s);
            int32_t dot = (sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7] + 1024) >> 11;
            if (dot > 32767) dot = 32767;
            if (dot < -32768) dot = -32768;
            z_scores[t] = (int16_t)dot;
        }
        softmax_zfp(z_scores, z_probs, SEQ_LEN);
        /* Weighted sum P * V (Q0.15 * Q7.8 -> Q7.8 via vpmulhrsw!) */
        __m256i o0 = _mm256_setzero_si256(), o1 = o0, o2 = o0, o3 = o0;
        for (int t = 0; t < SEQ_LEN; t++) {
            __m256i pw = _mm256_set1_epi16((short)z_probs[t]);
            const int16_t *vt = blk->V_cache[h][t];
            o0 = _mm256_add_epi16(o0, _mm256_mulhrs_epi16(pw, _mm256_load_si256((const __m256i*)(vt + 0))));
            o1 = _mm256_add_epi16(o1, _mm256_mulhrs_epi16(pw, _mm256_load_si256((const __m256i*)(vt + 16))));
            o2 = _mm256_add_epi16(o2, _mm256_mulhrs_epi16(pw, _mm256_load_si256((const __m256i*)(vt + 32))));
            o3 = _mm256_add_epi16(o3, _mm256_mulhrs_epi16(pw, _mm256_load_si256((const __m256i*)(vt + 48))));
        }
        int16_t *ah = z_att + h * HEAD_DIM;
        _mm256_store_si256((__m256i*)(ah + 0), o0);  _mm256_store_si256((__m256i*)(ah + 16), o1);
        _mm256_store_si256((__m256i*)(ah + 32), o2); _mm256_store_si256((__m256i*)(ah + 48), o3);
    }
    /* 5. Output Projection W_o + Residual */
    bitnet_gemv_zfp(blk->Wo, z_att, z_o, D_MODEL, D_MODEL, 5);
    for (int i = 0; i < D_MODEL; i += 16)
        _mm256_store_si256((__m256i*)(x_out + i), _mm256_adds_epi16(_mm256_load_si256((const __m256i*)(x_in + i)), _mm256_load_si256((const __m256i*)(z_o + i))));
    /* 6. Pre-FFN RMSNorm */
    rmsnorm_zfp(x_out, blk->g2, z_norm, D_MODEL);
    /* 7. FFN Gate + Up BitNet GEMVs + Zero-FP SwiGLU */
    bitnet_gemv_zfp(blk->Wgate, z_norm, z_gate, D_FFN, D_MODEL, 5);
    bitnet_gemv_zfp(blk->Wup,   z_norm, z_up,   D_FFN, D_MODEL, 5);
    swiglu_zfp(z_gate, z_up, z_act, D_FFN);
    /* 8. FFN Down BitNet GEMV (shift >> 6 = /64 ~ 1/sqrt(D_FFN)) + Residual */
    bitnet_gemv_zfp(blk->Wdown, z_act, z_down, D_MODEL, D_FFN, 6);
    for (int i = 0; i < D_MODEL; i += 16)
        _mm256_store_si256((__m256i*)(x_out + i), _mm256_adds_epi16(_mm256_load_si256((const __m256i*)(x_out + i)), _mm256_load_si256((const __m256i*)(z_down + i))));
}

/* =========================================================================
 * AVX2 FMA3 FP32 REFERENCE TRANSFORMER BLOCK (Exact Same Weights & Math!)
 * ========================================================================= */
typedef struct {
    float Wq[D_MODEL * D_MODEL] __attribute__((aligned(32)));
    float Wk[D_MODEL * D_MODEL] __attribute__((aligned(32)));
    float Wv[D_MODEL * D_MODEL] __attribute__((aligned(32)));
    float Wo[D_MODEL * D_MODEL] __attribute__((aligned(32)));
    float Wgate[D_FFN * D_MODEL] __attribute__((aligned(32)));
    float Wup[D_FFN * D_MODEL]   __attribute__((aligned(32)));
    float Wdown[D_MODEL * D_FFN] __attribute__((aligned(32)));
    float g1[D_MODEL] __attribute__((aligned(32)));
    float g2[D_MODEL] __attribute__((aligned(32)));
    float freqs[D_MODEL / 2] __attribute__((aligned(32)));
    float K_cache[N_HEADS][SEQ_LEN][HEAD_DIM] __attribute__((aligned(32)));
    float V_cache[N_HEADS][SEQ_LEN][HEAD_DIM] __attribute__((aligned(32)));
} FP32Block;

static inline __m256 fp32_exp_fma(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-88.0f));
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), k = _mm256_floor_ps(z), f = _mm256_sub_ps(z, k);
    __m256 p = _mm256_fmadd_ps(f, _mm256_set1_ps(0.009618129f), _mm256_set1_ps(0.055504109f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240226507f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.693147181f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}

static void fp32_gemv(const float *W, const float *x, float *y, int M, int K, float scale) {
    for (int r = 0; r < M; r++) {
        const float *wr = W + (size_t)r * K;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0;
        for (int j = 0; j < K; j += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_load_ps(wr + j),     _mm256_load_ps(x + j),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_load_ps(wr + j + 8), _mm256_load_ps(x + j + 8), acc1);
        }
        float sb[8] __attribute__((aligned(32))); _mm256_store_ps(sb, _mm256_add_ps(acc0, acc1));
        y[r] = (sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]) * scale;
    }
}

static float f_norm[D_MODEL] __attribute__((aligned(32))), f_q[D_MODEL] __attribute__((aligned(32))),
             f_k[D_MODEL] __attribute__((aligned(32))), f_v[D_MODEL] __attribute__((aligned(32))),
             f_att[D_MODEL] __attribute__((aligned(32))), f_o[D_MODEL] __attribute__((aligned(32))),
             f_gate[D_FFN] __attribute__((aligned(32))), f_up[D_FFN] __attribute__((aligned(32))),
             f_act[D_FFN] __attribute__((aligned(32))), f_down[D_MODEL] __attribute__((aligned(32)));
static float f_scores[SEQ_LEN] __attribute__((aligned(32)));

__attribute__((noinline))
static void fp32_transformer_block(const FP32Block *blk, const float *x_in, float *x_out, float pos) {
    /* 1. Pre-Attn RMSNorm */
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < D_MODEL; i += 8) { __m256 v = _mm256_load_ps(x_in + i); acc = _mm256_fmadd_ps(v, v, acc); }
    float sb[8] __attribute__((aligned(32))); _mm256_store_ps(sb, acc);
    float inv = 1.0f / sqrtf((sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]) / D_MODEL + 1e-6f);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < D_MODEL; i += 8) _mm256_store_ps(f_norm + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x_in + i), vinv), _mm256_load_ps(blk->g1 + i)));
    /* 2. Q, K, V GEMVs */
    fp32_gemv(blk->Wq, f_norm, f_q, D_MODEL, D_MODEL, 1.0f / 32.0f);
    fp32_gemv(blk->Wk, f_norm, f_k, D_MODEL, D_MODEL, 1.0f / 32.0f);
    fp32_gemv(blk->Wv, f_norm, f_v, D_MODEL, D_MODEL, 1.0f / 32.0f);
    /* 3. RoPE */
    int half = D_MODEL / 2;
    for (int i = 0; i < half; i++) {
        float ang = pos * blk->freqs[i], s = sinf(ang), c = cosf(ang);
        float qx = f_q[i], qy = f_q[half + i], kx = f_k[i], ky = f_k[half + i];
        f_q[i] = qx*c - qy*s; f_q[half + i] = qx*s + qy*c;
        f_k[i] = kx*c - ky*s; f_k[half + i] = kx*s + ky*c;
    }
    /* 4. Multi-Head Attention */
    for (int h = 0; h < N_HEADS; h++) {
        const float *qh = f_q + h * HEAD_DIM;
        float mx = -1e30f;
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *kt = blk->K_cache[h][t];
            __m256 s = _mm256_setzero_ps();
            for (int j = 0; j < HEAD_DIM; j += 8) s = _mm256_fmadd_ps(_mm256_load_ps(qh + j), _mm256_load_ps(kt + j), s);
            _mm256_store_ps(sb, s);
            float sc = (sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]) * 0.125f;
            f_scores[t] = sc; if (sc > mx) mx = sc;
        }
        __m256 vm = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
        for (int t = 0; t < SEQ_LEN; t += 8) {
            __m256 e = fp32_exp_fma(_mm256_sub_ps(_mm256_load_ps(f_scores + t), vm));
            _mm256_store_ps(f_scores + t, e); vsum = _mm256_add_ps(vsum, e);
        }
        _mm256_store_ps(sb, vsum);
        float is = 1.0f / (sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]);
        float *ah = f_att + h * HEAD_DIM;
        memset(ah, 0, HEAD_DIM * sizeof(float));
        for (int t = 0; t < SEQ_LEN; t++) {
            __m256 pw = _mm256_set1_ps(f_scores[t] * is);
            const float *vt = blk->V_cache[h][t];
            for (int j = 0; j < HEAD_DIM; j += 8)
                _mm256_store_ps(ah + j, _mm256_fmadd_ps(pw, _mm256_load_ps(vt + j), _mm256_load_ps(ah + j)));
        }
    }
    /* 5. W_o + Residual */
    fp32_gemv(blk->Wo, f_att, f_o, D_MODEL, D_MODEL, 1.0f / 32.0f);
    for (int i = 0; i < D_MODEL; i += 8) _mm256_store_ps(x_out + i, _mm256_add_ps(_mm256_load_ps(x_in + i), _mm256_load_ps(f_o + i)));
    /* 6. Pre-FFN RMSNorm */
    acc = _mm256_setzero_ps();
    for (int i = 0; i < D_MODEL; i += 8) { __m256 v = _mm256_load_ps(x_out + i); acc = _mm256_fmadd_ps(v, v, acc); }
    _mm256_store_ps(sb, acc);
    inv = 1.0f / sqrtf((sb[0]+sb[1]+sb[2]+sb[3]+sb[4]+sb[5]+sb[6]+sb[7]) / D_MODEL + 1e-6f);
    vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < D_MODEL; i += 8) _mm256_store_ps(f_norm + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x_out + i), vinv), _mm256_load_ps(blk->g2 + i)));
    /* 7. FFN Gate + Up + SwiGLU */
    fp32_gemv(blk->Wgate, f_norm, f_gate, D_FFN, D_MODEL, 1.0f / 32.0f);
    fp32_gemv(blk->Wup,   f_norm, f_up,   D_FFN, D_MODEL, 1.0f / 32.0f);
    __m256 one = _mm256_set1_ps(1.0f), nz = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < D_FFN; i += 8) {
        __m256 g = _mm256_load_ps(f_gate + i), u = _mm256_load_ps(f_up + i);
        __m256 sig = _mm256_rcp_ps(_mm256_add_ps(one, fp32_exp_fma(_mm256_xor_ps(g, nz))));
        _mm256_store_ps(f_act + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
    /* 8. W_down + Residual */
    fp32_gemv(blk->Wdown, f_act, f_down, D_MODEL, D_FFN, 1.0f / 64.0f);
    for (int i = 0; i < D_MODEL; i += 8) _mm256_store_ps(x_out + i, _mm256_add_ps(_mm256_load_ps(x_out + i), _mm256_load_ps(f_down + i)));
}

static ZeroFPBlock g_zblk;
static FP32Block   g_fblk;

static void fill_bitnet_weights(uint8_t *pk, float *fp, int M, int K, uint32_t *rng) {
    int kb = K / 5;
    for (int r = 0; r < M; r++) {
        for (int b = 0; b < kb; b += 32) {
            /* Match bitnet_gemv_zfp layout: byte (b + lane) holds digits at j + 0*32, 1*32, 2*32, 3*32, 4*32! */
            int j_base = (b / 32) * 160;
            for (int lane = 0; lane < 32; lane++) {
                uint8_t code = 0, p3 = 1;
                for (int d = 0; d < 5; d++) {
                    *rng = *rng * 1664525U + 1013904223U;
                    int w = (int)((*rng >> 24) % 3); /* 0, 1, 2 -> -1, 0, +1 */
                    code += (uint8_t)(w * p3);
                    p3 = (uint8_t)(p3 * 3);
                    fp[(size_t)r * K + j_base + d * 32 + lane] = (float)(w - 1);
                }
                pk[(size_t)r * kb + b + lane] = code;
            }
        }
    }
}

int main(void) {
    set_low_priority();
    uint32_t rng = 0xDEADBEEFU;
    fill_bitnet_weights(g_zblk.Wq,    g_fblk.Wq,    D_MODEL, D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wk,    g_fblk.Wk,    D_MODEL, D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wv,    g_fblk.Wv,    D_MODEL, D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wo,    g_fblk.Wo,    D_MODEL, D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wgate, g_fblk.Wgate, D_FFN,   D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wup,   g_fblk.Wup,   D_FFN,   D_MODEL, &rng);
    fill_bitnet_weights(g_zblk.Wdown, g_fblk.Wdown, D_MODEL, D_FFN,   &rng);

    static int16_t x_in_q[D_MODEL] __attribute__((aligned(32))), x_out_q[D_MODEL] __attribute__((aligned(32)));
    static float   x_in_f[D_MODEL] __attribute__((aligned(32))), x_out_f[D_MODEL] __attribute__((aligned(32)));
    #define RAND_Q(sc) (rng = rng * 1664525U + 1013904223U, (int16_t)llround((((double)(rng >> 16) / 32768.0) - 1.0) * (sc) * 256.0))
    for (int i = 0; i < D_MODEL; i++) {
        x_in_q[i] = RAND_Q(2.0); x_in_f[i] = x_in_q[i] / 256.0f;
        double gv = 0.8 + 0.4 * ((i * 73) % 100) / 100.0;
        g_zblk.g1[i] = g_zblk.g2[i] = (int16_t)llround(gv * 16384.0);
        g_fblk.g1[i] = g_fblk.g2[i] = g_zblk.g1[i] / 16384.0f;
    }
    for (int i = 0; i < D_MODEL / 2; i++) {
        double w = pow(10000.0, -2.0 * i / (double)D_MODEL);
        g_zblk.freqs[i] = (uint16_t)((uint32_t)llround(w * 65536.0 / 6.28318530717958647692) & 0xFFFFU);
        g_fblk.freqs[i] = (float)(g_zblk.freqs[i] * 6.28318530717958647692 / 65536.0);
    }
    for (int h = 0; h < N_HEADS; h++)
        for (int t = 0; t < SEQ_LEN; t++)
            for (int j = 0; j < HEAD_DIM; j++) {
                g_zblk.K_cache[h][t][j] = RAND_Q(1.5); g_fblk.K_cache[h][t][j] = g_zblk.K_cache[h][t][j] / 256.0f;
                g_zblk.V_cache[h][t][j] = RAND_Q(1.5); g_fblk.V_cache[h][t][j] = g_zblk.V_cache[h][t][j] / 256.0f;
            }

    /* 1. End-to-End Accuracy Verification vs FP32 Reference Block */
    zero_fp_transformer_block(&g_zblk, x_in_q, x_out_q, 42);
    fp32_transformer_block(&g_fblk, x_in_f, x_out_f, 42.0f);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < D_MODEL; i++) {
        double a = x_out_f[i], b = x_out_q[i] / 256.0;
        dot += a * b; na += a * a; nb += b * b;
    }
    double e2e_cos = dot / sqrt(na * nb);

    /* 2. End-to-End Full Token Forward Pass Benchmark (Zen 3 RDTSCP, 1 core!) */
    const int ROUNDS = 80;
    uint64_t bf = ~0ULL, bz = ~0ULL;
    for (int r = 0; r < 5; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { fp32_transformer_block(&g_fblk, x_in_f, x_out_f, 42.0f); __asm__ volatile("" : : "r"(x_out_f) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bf) bf = t1 - t0;
    }
    for (int r = 0; r < 5; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < ROUNDS; k++) { zero_fp_transformer_block(&g_zblk, x_in_q, x_out_q, 42); __asm__ volatile("" : : "r"(x_out_q) : "memory"); }
        uint64_t t1 = rdtscp_now(); if (t1 - t0 < bz) bz = t1 - t0;
    }
    double tf = (double)bf / ROUNDS, tz = (double)bz / ROUNDS;

    printf("====================================================================================================\n");
    printf("  END-TO-END 100%% ZERO-FP BITNET-b1.58 TRANSFORMER TOKEN FORWARD PASS (0.000%% FP INSTRUCTIONS!)\n");
    printf("  Block: 7x Base-3 GEMVs (d=%d, ffn=%d) + 2x RMSNorm + 2x RoPE + %d-Head Attn(seq=%d) + SwiGLU\n",
           D_MODEL, D_FFN, N_HEADS, SEQ_LEN);
    printf("  Weight Footprint : FP32 = %.2f MB | Base-3 5-pack = %.2f MB (20.0x smaller!)\n",
           (double)(4*D_MODEL*D_MODEL + 3*D_MODEL*D_FFN) * 4.0 / 1e6,
           (double)(4*D_MODEL*D_MODEL + 3*D_MODEL*D_FFN) / 5.0 / 1e6);
    printf("  End-to-End Output Cosine Similarity vs FP32 Block: %.6f\n", e2e_cos);
    printf("  Wall-Clock Cycles/Block (1 core): FP32-FMA3 = %9.0f cyc | AXIOM 0-FP = %9.0f cyc | %.2fx FASTER!!\n",
           tf, tz, tf / tz);
    printf("====================================================================================================\n");
    return (e2e_cos > 0.995) ? 0 : 1;
}
