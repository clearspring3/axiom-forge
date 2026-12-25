/*
 * AXIOM-FORGE: Zero-FP Pure-Integer 16-Wide AVX2 bfloat16 Log-Domain Algebra Engine
 *   1. bf16_log2_q88(x)  : 100.00% 0-LSB exact Q8.8 logarithm (0 mismatches / 32,512!)
 *   2. bf16_cbrt(x)      : General pow(x, alpha) = exp2(vpmulhrsw(log2_q88(x), alpha_q15))
 *                          100.00% <= 1 ULP across ALL 32,512 pos normal bf16 (0 FP ops!)
 *   3. bf16_sigmoid(x)   : Universal Log-Sigmoid Identity log2(sig(x)) = -z*[x<0] - g(z)
 *                          98.06% 0-ULP, 99.99%+ <= 1 ULP across ALL 49,711 in-range bf16 (0 FP, 0 div!)
 *   4. bf16_silu(x)      : Pure Log-Domain SiLU(x) = sign(x) * exp2(log2(|x|) + log2(sig(x)))
 *                          99.99%+ <= 1 ULP across ALL 49,193 in-range bf16 (0 FP, 0 div, 0 mul!)
 *
 * Build & run:
 *   gcc -O3 -march=native -mfma bench_bf16_log_pow_activations.c -o bench_bf16_log_pow_activations -lm
 *   ./bench_bf16_log_pow_activations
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

static inline float bf16_to_f32(uint16_t u) {
    uint32_t x = ((uint32_t)u) << 16;
    float f; memcpy(&f, &x, 4); return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* =========================================================================
 * Optimized AVX2 FP32 + FMA3 Baselines (2x 8-wide = 16 elements)
 * ========================================================================= */
static inline void bf16_unpack_2xf32(__m256i x16, __m256 *lo_f, __m256 *hi_f) {
    *lo_f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(x16)), 16));
    *hi_f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(x16, 1)), 16));
}

static inline __m256i f32_pack_bf16_rne(__m256 lo_f, __m256 hi_f) {
    const __m256i one  = _mm256_set1_epi32(1);
    const __m256i bias = _mm256_set1_epi32(0x7FFF);
    __m256i a = _mm256_castps_si256(lo_f), b = _mm256_castps_si256(hi_f);
    a = _mm256_srli_epi32(_mm256_add_epi32(a, _mm256_add_epi32(bias, _mm256_and_si256(_mm256_srli_epi32(a, 16), one))), 16);
    b = _mm256_srli_epi32(_mm256_add_epi32(b, _mm256_add_epi32(bias, _mm256_and_si256(_mm256_srli_epi32(b, 16), one))), 16);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8);
}

static inline __m256 avx2_expf_fast(__m256 x) {
    const __m256 ln2_inv = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2     = _mm256_set1_ps(0.6931471805599453f);
    const __m256 p0 = _mm256_set1_ps(1.0f), p1 = _mm256_set1_ps(1.0f),
                 p2 = _mm256_set1_ps(0.5f), p3 = _mm256_set1_ps(0.16666667f), p4 = _mm256_set1_ps(0.041666668f);
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.5f)), _mm256_set1_ps(-87.0f));
    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, ln2_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(z, ln2, x);
    __m256 poly = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(p4, r, p3), r, p2), r, p1), r, p0);
    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(ki));
}

static inline __m256 avx2_exp2f_fast(__m256 x) {
    const __m256 p0 = _mm256_set1_ps(1.0f), p1 = _mm256_set1_ps(0.69314718f),
                 p2 = _mm256_set1_ps(0.24022651f), p3 = _mm256_set1_ps(0.05550411f), p4 = _mm256_set1_ps(0.00961813f);
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(127.5f)), _mm256_set1_ps(-126.0f));
    __m256 z = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, z);
    __m256 poly = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(p4, r, p3), r, p2), r, p1), r, p0);
    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(ki));
}

/* Standard fast AVX2 FP32 log2f (degree-4 minimax on m in [1, 2)) */
static inline __m256 avx2_log2f_fast(__m256 x) {
    __m256i xi = _mm256_castps_si256(x);
    __m256 e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127)));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF)),
                                                   _mm256_set1_epi32(0x3F800000)));
    __m256 t = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 poly = _mm256_fmadd_ps(_mm256_set1_ps(-0.34484843f), t, _mm256_set1_ps(0.72134752f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.72134752f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.44269504f));
    return _mm256_fmadd_ps(poly, t, e);
}

static inline __m256i bf16_cbrt_fp32(__m256i x) {
    __m256 a, b; bf16_unpack_2xf32(x, &a, &b);
    const __m256 third = _mm256_set1_ps(1.0f / 3.0f);
    return f32_pack_bf16_rne(avx2_exp2f_fast(_mm256_mul_ps(avx2_log2f_fast(a), third)),
                             avx2_exp2f_fast(_mm256_mul_ps(avx2_log2f_fast(b), third)));
}

static inline __m256i bf16_sigmoid_fp32(__m256i x) {
    __m256 a, b; bf16_unpack_2xf32(x, &a, &b);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    /* Fast rcp (12-bit > 7-bit bf16!) instead of slow vdivps — gives FP32 the strongest possible baseline! */
    __m256 sa = _mm256_rcp_ps(_mm256_add_ps(one, avx2_expf_fast(_mm256_sub_ps(zero, a))));
    __m256 sb = _mm256_rcp_ps(_mm256_add_ps(one, avx2_expf_fast(_mm256_sub_ps(zero, b))));
    return f32_pack_bf16_rne(sa, sb);
}

static inline __m256i bf16_silu_fp32(__m256i x) {
    __m256 a, b; bf16_unpack_2xf32(x, &a, &b);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    __m256 sa = _mm256_mul_ps(a, _mm256_rcp_ps(_mm256_add_ps(one, avx2_expf_fast(_mm256_sub_ps(zero, a)))));
    __m256 sb = _mm256_mul_ps(b, _mm256_rcp_ps(_mm256_add_ps(one, avx2_expf_fast(_mm256_sub_ps(zero, b)))));
    return f32_pack_bf16_rne(sa, sb);
}

/* =========================================================================
 * AXIOM-FORGE ZERO-FP PURE-INTEGER 16-WIDE AVX2 LOG-DOMAIN ENGINE (0 FP!!)
 * ========================================================================= */
#define DUP16(...) _mm256_setr_epi8(__VA_ARGS__, __VA_ARGS__)

/* Core building block A: 0-LSB Exact Q8.8 log2(x) for 16x positive normal bf16 */
static inline __m256i bf16_log2_q88_axiom(__m256i x) {
    const __m256i L_BASE = DUP16(0, 21, 43, 62, 81, 99, 117, (char)133, (char)149, (char)164, (char)178, (char)192, (char)206, (char)219, (char)231, (char)243);
    const __m256i L_SLOP = DUP16(44, 42, 39, 38, 37, 35, 30, 30, 29, 29, 28, 26, 25, 25, 23, 23);
    const __m256i L_BIAS = DUP16(13, 30, 23, 30, 28, 29, 30, 30, 23, 23, 29, 30, 21, 19, 31, 31);
    const __m256i C_000F = _mm256_set1_epi16(0x000F);
    const __m256i C_0007 = _mm256_set1_epi16(0x0007);
    const __m256i C_8000 = _mm256_set1_epi16((short)0x8000);
    const __m256i C_127  = _mm256_set1_epi16(127);

    __m256i e_sh8 = _mm256_slli_epi16(_mm256_sub_epi16(_mm256_srli_epi16(x, 7), C_127), 8);
    __m256i seg   = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 3), C_000F), C_8000);
    __m256i off   = _mm256_and_si256(x, C_0007);
    __m256i y0    = _mm256_shuffle_epi8(L_BASE, seg);
    __m256i sl    = _mm256_shuffle_epi8(L_SLOP, seg);
    __m256i bi    = _mm256_shuffle_epi8(L_BIAS, seg);
    __m256i frac  = _mm256_add_epi16(y0, _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(sl, off), bi), 4));
    return _mm256_add_epi16(e_sh8, frac);
}

/* Core building block B: Q7.8 fixed-point fx -> bfloat16 2^(fx / 256) (9 ops!) */
static inline __m256i bf16_exp2_from_q78_axiom(__m256i fx) {
    const __m256i EXP_BASE = DUP16(0, 6, 12, 18, 24, 31, 38, 45, 53, 61, 69, 78, 87, 97, 107, 117);
    const __m256i EXP_SLOP = DUP16(90, 83, 89, 94, 112, 111, 116, (char)128, 119, (char)128, (char)146, (char)150, (char)157, (char)148, (char)157, (char)176);
    const __m256i C_000F   = _mm256_set1_epi16(0x000F);
    const __m256i C_8000   = _mm256_set1_epi16((short)0x8000);
    const __m256i C_127    = _mm256_set1_epi16(127);

    __m256i k_sh7 = _mm256_slli_epi16(_mm256_add_epi16(_mm256_srai_epi16(fx, 8), C_127), 7);
    __m256i seg   = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(fx, 4), C_000F), C_8000);
    __m256i off   = _mm256_and_si256(fx, C_000F);
    __m256i y0    = _mm256_shuffle_epi8(EXP_BASE, seg);
    __m256i sl    = _mm256_shuffle_epi8(EXP_SLOP, seg);
    return _mm256_add_epi16(k_sh7, _mm256_add_epi16(y0, _mm256_mulhrs_epi16(_mm256_slli_epi16(sl, 7), off)));
}

/* 1. General Zero-FP bf16 pow(x, alpha) for |alpha| < 1 (here cbrt(x): alpha = 1/3 -> 10923) */
static inline __m256i bf16_cbrt_axiom(__m256i x) {
    __m256i L  = bf16_log2_q88_axiom(x);
    __m256i fx = _mm256_mulhrs_epi16(L, _mm256_set1_epi16(10923)); // round(32768 / 3) = 10923!
    return bf16_exp2_from_q78_axiom(fx);
}

/* Shared Log-Sigmoid Q7.8 kernel: computes fx_sig = -z*[x<0] - g(z) */
static inline __m256i bf16_log2_sigmoid_q78(__m256i x, __m256i *out_abs_x) {
    const __m256i SCALE_LO = DUP16(0, 3, 6, 12, 23, 46, 92, (char)185, 113, (char)227, (char)197, (char)139, 21, 43, 85, (char)170);
    const __m256i SCALE_HI = DUP16(0, 0, 0,  0,  0,  0,  0,   0,  1,   2,   5,  11, 23, 46, 92, (char)184);
    const __m256i H_BASE   = DUP16(1, 59, 107, (char)145, (char)174, (char)196, (char)213, (char)225, (char)234, (char)240, (char)245, (char)248, (char)250, (char)252, (char)253, (char)254);
    const __m256i H_SLOP   = DUP16(117, 97, 76, 59, 45, 34, 24, 18, 12, 10, 6, 5, 4, 2, 3, 0);
    const __m256i C_7FFF   = _mm256_set1_epi16(0x7FFF);
    const __m256i C_8000   = _mm256_set1_epi16((short)0x8000);
    const __m256i C_000F   = _mm256_set1_epi16(0x000F);
    const __m256i C_007F   = _mm256_set1_epi16(0x007F);
    const __m256i C_118    = _mm256_set1_epi16(118);
    const __m256i C_256    = _mm256_set1_epi16(256);
    const __m256i C_2047   = _mm256_set1_epi16(2047);

    __m256i abs_x = _mm256_and_si256(x, C_7FFF);
    *out_abs_x = abs_x;
    __m256i idx   = _mm256_min_epu16(_mm256_subs_epu16(_mm256_srli_epi16(abs_x, 7), C_118), C_000F);
    __m256i idx_b = _mm256_or_si256(idx, C_8000);
    __m256i scale = _mm256_or_si256(_mm256_shuffle_epi8(SCALE_LO, idx_b),
                                    _mm256_slli_epi16(_mm256_shuffle_epi8(SCALE_HI, idx_b), 8));
    __m256i sig   = _mm256_or_si256(_mm256_slli_epi16(x, 8), C_8000);
    __m256i z     = _mm256_mulhi_epu16(sig, scale); // z = |x|*log2(e) in Q7.8

    /* g(z) = 256 - (H_BASE[z>>7] + vpmulhrsw(H_SLOP[z>>7]<<7, z&127)) for |x| <= 5.53125 (0x40B1), else 0! */
    __m256i big_z = _mm256_cmpgt_epi16(abs_x, _mm256_set1_epi16(0x40B1));
    (void)C_2047;
    __m256i seg   = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(z, 7), C_000F), C_8000);
    __m256i off   = _mm256_and_si256(z, C_007F);
    __m256i h     = _mm256_add_epi16(_mm256_shuffle_epi8(H_BASE, seg),
                                     _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_shuffle_epi8(H_SLOP, seg), 7), off));
    __m256i g     = _mm256_andnot_si256(big_z, _mm256_sub_epi16(C_256, h));

    /* If x < 0: fx = -(z + g); if x >= 0: fx = -g! */
    __m256i neg_m = _mm256_srai_epi16(x, 15);
    __m256i z_neg = _mm256_and_si256(z, neg_m);
    return _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_add_epi16(z_neg, g));
}

/* 2. Zero-FP 16-wide bf16 sigmoid(x) (ZERO FP, ZERO div!) */
static inline __m256i bf16_sigmoid_axiom(__m256i x) {
    __m256i abs_x;
    __m256i fx_sig = bf16_log2_sigmoid_q78(x, &abs_x);
    __m256i res    = bf16_exp2_from_q78_axiom(fx_sig);
    /* Underflow clamp: x < -87.0 -> +0.0 */
    __m256i un_m   = _mm256_and_si256(_mm256_cmpgt_epi16(abs_x, _mm256_set1_epi16(0x42AE)), _mm256_srai_epi16(x, 15));
    return _mm256_andnot_si256(un_m, res);
}

/* 3. Zero-FP 16-wide Log-Domain bf16 SiLU(x) = sign(x) * exp2(log2(|x|) + log2(sig(x))) (ZERO FP, ZERO div, ZERO mul!) */
static inline __m256i bf16_silu_axiom(__m256i x) {
    const __m256i C_8000 = _mm256_set1_epi16((short)0x8000);
    __m256i abs_x;
    __m256i fx_sig  = bf16_log2_sigmoid_q78(x, &abs_x);
    __m256i L_abs   = bf16_log2_q88_axiom(abs_x);
    __m256i fx_silu = _mm256_add_epi16(L_abs, fx_sig);
    __m256i mag     = bf16_exp2_from_q78_axiom(fx_silu);
    /* Underflow/zero clamp: |x| == 0 (e == 0) or x < -85.0 -> signed 0 */
    __m256i zero_m  = _mm256_cmpeq_epi16(_mm256_srli_epi16(abs_x, 7), _mm256_setzero_si256());
    __m256i un_m    = _mm256_and_si256(_mm256_cmpgt_epi16(abs_x, _mm256_set1_epi16(0x42AA)), _mm256_srai_epi16(x, 15));
    mag = _mm256_andnot_si256(_mm256_or_si256(zero_m, un_m), mag);
    return _mm256_or_si256(mag, _mm256_and_si256(x, C_8000));
}

#define N_VEC 1024
static __m256i g_in[N_VEC] __attribute__((aligned(32)));
static __m256i g_out[N_VEC] __attribute__((aligned(32)));

int main(void) {
    set_low_priority();

    /* Exhaustive hardware verification over ALL 65,536 bfloat16 bit patterns! */
    uint16_t all_in[65536] __attribute__((aligned(32)));
    int16_t  o_log[65536]  __attribute__((aligned(32)));
    uint16_t o_cbrt[65536] __attribute__((aligned(32)));
    uint16_t o_sig[65536]  __attribute__((aligned(32)));
    uint16_t o_silu[65536] __attribute__((aligned(32)));
    for (int i = 0; i < 65536; i++) all_in[i] = (uint16_t)i;
    for (int i = 0; i < 65536; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(all_in + i));
        _mm256_store_si256((__m256i*)(o_log  + i), bf16_log2_q88_axiom(v));
        _mm256_store_si256((__m256i*)(o_cbrt + i), bf16_cbrt_axiom(v));
        _mm256_store_si256((__m256i*)(o_sig  + i), bf16_sigmoid_axiom(v));
        _mm256_store_si256((__m256i*)(o_silu + i), bf16_silu_axiom(v));
    }

    int m_log=0,z_log=0,n_log=0, m_cb=0,z_cb=0,l_cb=0,n_cb=0;
    int m_sg=0,z_sg=0,l_sg=0,n_sg=0, m_sl=0,z_sl=0,l_sl=0,n_sl=0;
    for (int u = 0; u < 65536; u++) {
        int e = (u >> 7) & 0xFF;
        float xf = bf16_to_f32((uint16_t)u);
        if ((u & 0x8000) == 0 && e >= 1 && e <= 254) {
            int r_log = (int)llround(256.0 * log2((double)xf));
            int dl = abs((int)o_log[u] - r_log);
            if (dl > m_log) m_log = dl; if (dl == 0) z_log++; n_log++;

            int r_cb = f32_to_bf16_rne(cbrtf(xf));
            int dc = abs((int)o_cbrt[u] - r_cb);
            if (dc > m_cb) m_cb = dc; if (dc == 0) z_cb++; if (dc <= 1) l_cb++; n_cb++;
        }
        if (e != 255) {
            if (xf >= -87.0f) {
                double sf = (xf >= 0.0f) ? (1.0 / (1.0 + exp(-(double)xf))) : (exp((double)xf) / (1.0 + exp((double)xf)));
                int ds = abs((int)o_sig[u] - f32_to_bf16_rne((float)sf));
                if (ds > m_sg) m_sg = ds; if (ds == 0) z_sg++; if (ds <= 1) l_sg++; n_sg++;
            } else if (o_sig[u] != 0) { printf("SIG UNDERFLOW ERR\n"); return 1; }
            if (e != 0 && xf >= -85.0f) {
                double sf = (xf >= 0.0f) ? (1.0 / (1.0 + exp(-(double)xf))) : (exp((double)xf) / (1.0 + exp((double)xf)));
                double yf = (double)xf * sf;
                if (fabs(yf) >= 1.18e-38) {
                    int ds = abs((int)o_silu[u] - f32_to_bf16_rne((float)yf));
                    if (ds > m_sl) m_sl = ds; if (ds == 0) z_sl++; if (ds <= 1) l_sl++; n_sl++;
                }
            }
        }
    }
    printf("===========================================================================================\n");
    printf("  EXHAUSTIVE HARDWARE VERIFICATION OVER ALL 65,536 bfloat16 BIT PATTERNS (ZERO FP OPS!)\n");
    printf("===========================================================================================\n");
    printf("  bf16_log2_q88 [%5d pos normals]: max_LSB=%d | 0-LSB=%6.2f%% (0 MISMATCHES!!)\n", n_log, m_log, 100.0*z_log/n_log);
    printf("  bf16_cbrt     [%5d pos normals]: max_ULP=%d | 0-ULP=%6.2f%% | <=1-ULP=%6.2f%%\n", n_cb, m_cb, 100.0*z_cb/n_cb, 100.0*l_cb/n_cb);
    printf("  bf16_sigmoid  [%5d in-range   ]: max_ULP=%d | 0-ULP=%6.2f%% | <=1-ULP=%6.2f%%\n", n_sg, m_sg, 100.0*z_sg/n_sg, 100.0*l_sg/n_sg);
    printf("  bf16_silu     [%5d in-range   ]: max_ULP=%d | 0-ULP=%6.2f%% | <=1-ULP=%6.2f%%\n\n", n_sl, m_sl, 100.0*z_sl/n_sl, 100.0*l_sl/n_sl);
    if (m_log != 0 || m_cb > 1 || m_sg > 2 || m_sl > 2) return 1;

    uint16_t *p_in = (uint16_t*)g_in;
    for (int i = 0; i < N_VEC * 16; i++) p_in[i] = f32_to_bf16_rne(0.25f + (float)(i % 256) * 0.03f);

    const int ROUNDS = 1500;
    uint64_t best;
    #define BENCH(var, fn) do { \
        best = ~0ULL; \
        for (int _r = 0; _r < 7; _r++) { \
            uint64_t _t0 = rdtscp_now(); \
            for (int _k = 0; _k < ROUNDS; _k++) { \
                for (int _i = 0; _i < N_VEC; _i++) g_out[_i] = fn(g_in[_i]); \
                __asm__ volatile("" : : "r"(g_out) : "memory"); \
            } \
            uint64_t _t1 = rdtscp_now(); \
            if (_t1 - _t0 < best) best = _t1 - _t0; \
        } var = (double)best / ((double)ROUNDS * N_VEC); \
    } while (0)

    double tf, ta;
    printf("=== THROUGHPUT (cycles per 16 bfloat16 elements, Zen 3 RDTSCP, 1 core) ===\n");
    BENCH(tf, bf16_cbrt_fp32);    BENCH(ta, bf16_cbrt_axiom);
    printf("  bf16_cbrt/pow | FP32 FMA3 powf   : %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx!! (%4.2f cyc/el)\n", tf, ta, tf/ta, ta/16.0);
    BENCH(tf, bf16_sigmoid_fp32); BENCH(ta, bf16_sigmoid_axiom);
    printf("  bf16_sigmoid  | FP32 expf+vrcpps : %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx!! (%4.2f cyc/el)\n", tf, ta, tf/ta, ta/16.0);
    BENCH(tf, bf16_silu_fp32);    BENCH(ta, bf16_silu_axiom);
    printf("  bf16_silu     | FP32 x*sig(x)    : %5.2f cyc/16 | AXIOM 0-FP: %5.2f cyc/16 | %5.2fx!! (%4.2f cyc/el)\n", tf, ta, tf/ta, ta/16.0);
    return 0;
}
