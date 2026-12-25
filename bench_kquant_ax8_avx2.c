/*
 * AXIOM-FORGE K-Quant AX8 (8x4) Standalone Cross-Platform AVX2 Benchmark & Exactness Verifier
 *
 * Compares llama.cpp-style 8x8 repacked Q4_K (block_q4_Kx8 with 8-byte interleave + scalar scales)
 * against AX8 8x4 zero-shuffle Q4_K (exact same 1152 bytes = 4.50 bpw, 0 extra bytes,
 * 256-bit SIMD 6-bit scale bijection, zero weight shuffles, zero-spill M=1 & M=4/8 GEMM).
 *
 * Build (Linux/Windows GCC/Clang):
 *   gcc -O3 -march=native -mfma -mf16c bench_kquant_ax8_avx2.c -o bench_kquant_ax8_avx2 -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#ifdef _WIN32
#include <windows.h>
static void set_low_prio(void) { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS); }
static double now_sec(void) {
    static LARGE_INTEGER f = {0};
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static void * alloc_aligned(size_t n) { return _aligned_malloc(n, 64); }
static void   free_aligned(void * p)  { _aligned_free(p); }
#else
#include <time.h>
static void set_low_prio(void) {}
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void * alloc_aligned(size_t n) { void * p = NULL; if (posix_memalign(&p, 64, n) != 0) return NULL; return p; }
static void   free_aligned(void * p)  { free(p); }
#endif

#define QK_K 256
#define K_SCALE_SIZE 12
typedef uint16_t ggml_half;

static inline ggml_half fp32_to_fp16(float f) {
    return (ggml_half)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}

typedef struct { ggml_half d, dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K / 2]; } block_q4_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } block_q8_K;
typedef struct { ggml_half d[8], dmin[8]; uint8_t scales[96]; uint8_t qs[1024]; } block_q4_Kx8;
typedef struct { float d[4]; int8_t qs[QK_K * 4]; int16_t bsums[QK_K / 4]; } block_q8_Kx4;

_Static_assert(sizeof(block_q4_Kx8) == 8 * sizeof(block_q4_K), "AX8 must add 0 bytes");

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void pack_llama8x8(const block_q4_K *src, int nb, int N, block_q4_Kx8 *dst) {
    for (int x = 0; x < N / 8; x++)
        for (int b = 0; b < nb; b++) {
            block_q4_Kx8 *o = &dst[x * nb + b];
            const block_q4_K *r[8];
            for (int c = 0; c < 8; c++) { r[c] = &src[(x * 8 + c) * nb + b]; o->d[c] = r[c]->d; o->dmin[c] = r[c]->dmin; }
            for (int sb = 0; sb < 4; sb++) {
                for (int sub = 0; sub < 2; sub++) {
                    uint8_t sc[8], mn[8];
                    for (int c = 0; c < 8; c++) get_scale_min_k4(2 * sb + sub, r[c]->scales, &sc[c], &mn[c]);
                    uint8_t *sp = o->scales + sb * 24 + sub * 12;
                    for (int i = 0; i < 4; i++) {
                        sp[i]     = (uint8_t)((sc[i] & 0x3F) | ((sc[i + 4] >> 4) << 6));
                        sp[i + 4] = (uint8_t)((mn[i] & 0x3F) | ((mn[i + 4] >> 4) << 6));
                        sp[i + 8] = (uint8_t)((sc[i + 4] & 0x0F) | ((mn[i + 4] & 0x0F) << 4));
                    }
                }
                for (int ch = 0; ch < 4; ch++)
                    for (int c = 0; c < 4; c++) {
                        memcpy(o->qs + sb * 256 + ch * 64 + c * 8,      r[c]->qs     + sb * 32 + ch * 8, 8);
                        memcpy(o->qs + sb * 256 + ch * 64 + 32 + c * 8, r[c + 4]->qs + sb * 32 + ch * 8, 8);
                    }
            }
        }
}

static void pack_ax8(const block_q4_K *src, int nb, int N, block_q4_Kx8 *dst) {
    for (int x = 0; x < N / 8; x++)
        for (int b = 0; b < nb; b++) {
            block_q4_Kx8 *o = &dst[x * nb + b];
            const block_q4_K *r[8];
            for (int c = 0; c < 8; c++) { r[c] = &src[(x * 8 + c) * nb + b]; o->d[c] = r[c]->d; o->dmin[c] = r[c]->dmin; }
            uint8_t s0[4][8], s1[4][8], m0[4][8], m1[4][8];
            for (int sb = 0; sb < 4; sb++) {
                for (int c = 0; c < 8; c++) {
                    get_scale_min_k4(2 * sb + 0, r[c]->scales, &s0[sb][c], &m0[sb][c]);
                    get_scale_min_k4(2 * sb + 1, r[c]->scales, &s1[sb][c], &m1[sb][c]);
                    o->scales[sb * 8 + c]      = (uint8_t)((s0[sb][c] & 0x0F) | ((s1[sb][c] & 0x0F) << 4));
                    o->scales[32 + sb * 8 + c] = (uint8_t)((m0[sb][c] & 0x0F) | ((m1[sb][c] & 0x0F) << 4));
                }
                for (int g = 0; g < 8; g++)
                    for (int c = 0; c < 8; c++)
                        memcpy(o->qs + sb * 256 + g * 32 + c * 4, r[c]->qs + sb * 32 + g * 4, 4);
            }
            for (int p = 0; p < 2; p++)
                for (int c = 0; c < 8; c++) {
                    o->scales[64 + p * 8 + c] = (uint8_t)(
                        ((s0[p * 2 + 0][c] >> 4) << 0) | ((s0[p * 2 + 1][c] >> 4) << 2) |
                        ((s1[p * 2 + 0][c] >> 4) << 4) | ((s1[p * 2 + 1][c] >> 4) << 6));
                    o->scales[80 + p * 8 + c] = (uint8_t)(
                        ((m0[p * 2 + 0][c] >> 4) << 0) | ((m0[p * 2 + 1][c] >> 4) << 2) |
                        ((m1[p * 2 + 0][c] >> 4) << 4) | ((m1[p * 2 + 1][c] >> 4) << 6));
                }
        }
}

static void pack_q8_4x4(const block_q8_K * const *Y, block_q8_Kx4 *dst, int nb) {
    for (int b = 0; b < nb; b++) {
        for (int m = 0; m < 4; m++) dst[b].d[m] = Y[m][b].d;
        for (int g = 0; g < 64; g++)
            for (int m = 0; m < 4; m++)
                memcpy(dst[b].qs + g * 16 + m * 4, Y[m][b].qs + g * 4, 4);
        for (int sb64 = 0; sb64 < 4; sb64++)
            for (int m = 0; m < 4; m++)
                memcpy(dst[b].bsums + sb64 * 16 + m * 4, Y[m][b].bsums + sb64 * 4, 8);
    }
}

static inline void unpack_64x6_avx2(const uint8_t *lo4, const uint8_t *hi2, __m256i *out_lo, __m256i *out_hi) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m128i m30 = _mm_set1_epi8(0x30);
    __m256i raw = _mm256_loadu_si256((const __m256i *)lo4);
    __m128i h   = _mm_loadu_si128((const __m128i *)hi2);
    __m128i h_l0 = _mm_and_si128(_mm_slli_epi16(h, 4), m30);
    __m128i h_l1 = _mm_and_si128(_mm_slli_epi16(h, 2), m30);
    __m128i h_h0 = _mm_and_si128(h, m30);
    __m128i h_h1 = _mm_and_si128(_mm_srli_epi16(h, 2), m30);
    __m128i hl_p0 = _mm_unpacklo_epi64(h_l0, h_l1), hl_p1 = _mm_unpackhi_epi64(h_l0, h_l1);
    __m128i hh_p0 = _mm_unpacklo_epi64(h_h0, h_h1), hh_p1 = _mm_unpackhi_epi64(h_h0, h_h1);
    *out_lo = _mm256_or_si256(_mm256_and_si256(raw, m4), _mm256_inserti128_si256(_mm256_castsi128_si256(hl_p0), hl_p1, 1));
    *out_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), _mm256_inserti128_si256(_mm256_castsi128_si256(hh_p0), hh_p1, 1));
}

static void __attribute__((noinline))
llama_style_gemv8x8(int nb, int N, const block_q4_Kx8 * __restrict B, const block_q8_K * __restrict Y, float * __restrict S) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    for (int x = 0; x < N / 8; x++) {
        const block_q4_Kx8 *b_ptr = B + x * nb;
        __m256 acc = _mm256_setzero_ps(), acc_m = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const __m256 yd = _mm256_set1_ps(Y[b].d);
            const __m256 cs = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b_ptr[b].d)), yd);
            const __m256 cm = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b_ptr[b].dmin)), yd);
            __m128i q8s0 = _mm_loadu_si128((const __m128i *)(Y[b].bsums));
            __m128i q8s1 = _mm_loadu_si128((const __m128i *)(Y[b].bsums + 8));
            __m256i q8sum = _mm256_broadcastsi128_si256(_mm_hadd_epi16(q8s0, q8s1));
            __m256i iacc = _mm256_setzero_si256(), imin = _mm256_setzero_si256();
            for (int sb = 0; sb < 4; sb++) {
                const uint8_t *qp = b_ptr[b].qs + sb * 256;
                __m256i a0123 = _mm256_setzero_si256(), a4567 = _mm256_setzero_si256();
                __m256i b0123 = _mm256_setzero_si256(), b4567 = _mm256_setzero_si256();
                for (int ch = 0; ch < 4; ch++) {
                    __m256i r0123 = _mm256_loadu_si256((const __m256i *)(qp + ch * 64));
                    __m256i r4567 = _mm256_loadu_si256((const __m256i *)(qp + ch * 64 + 32));
                    __m256i l0123 = _mm256_and_si256(r0123, m4b), l4567 = _mm256_and_si256(r4567, m4b);
                    __m256i h0123 = _mm256_and_si256(_mm256_srli_epi16(r0123, 4), m4b), h4567 = _mm256_and_si256(_mm256_srli_epi16(r4567, 4), m4b);
                    __m256i yl = _mm256_set1_epi64x(*(const int64_t *)(Y[b].qs + sb * 64 + ch * 8));
                    __m256i yh = _mm256_set1_epi64x(*(const int64_t *)(Y[b].qs + sb * 64 + 32 + ch * 8));
                    __m256i ylp0 = _mm256_shuffle_epi32(yl, 0x00), ylp1 = _mm256_shuffle_epi32(yl, 0x55);
                    __m256i yhp0 = _mm256_shuffle_epi32(yh, 0x00), yhp1 = _mm256_shuffle_epi32(yh, 0x55);
                    a0123 = _mm256_add_epi16(a0123, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(l0123, 0x88), _mm256_shuffle_epi32(l4567, 0x88), 0xCC), ylp0));
                    a4567 = _mm256_add_epi16(a4567, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(l0123, 0xDD), _mm256_shuffle_epi32(l4567, 0xDD), 0xCC), ylp1));
                    b0123 = _mm256_add_epi16(b0123, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(h0123, 0x88), _mm256_shuffle_epi32(h4567, 0x88), 0xCC), yhp0));
                    b4567 = _mm256_add_epi16(b4567, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(h0123, 0xDD), _mm256_shuffle_epi32(h4567, 0xDD), 0xCC), yhp1));
                }
                uint32_t u0[4], u1[4];
                memcpy(u0, b_ptr[b].scales + 24 * sb, 12);
                u0[3] = ((u0[2] >> 4) & kmask2) | (((u0[1] >> 6) & kmask3) << 4);
                uint32_t ax0 = u0[1] & kmask1; u0[1] = (u0[2] & kmask2) | (((u0[0] >> 6) & kmask3) << 4); u0[2] = ax0; u0[0] &= kmask1;
                memcpy(u1, b_ptr[b].scales + 24 * sb + 12, 12);
                u1[3] = ((u1[2] >> 4) & kmask2) | (((u1[1] >> 6) & kmask3) << 4);
                uint32_t ax1 = u1[1] & kmask1; u1[1] = (u1[2] & kmask2) | (((u1[0] >> 6) & kmask3) << 4); u1[2] = ax1; u1[0] &= kmask1;
                __m128i ms0 = _mm_set_epi32(u0[3], u0[2], u0[1], u0[0]), ms1 = _mm_set_epi32(u1[3], u1[2], u1[1], u1[0]);
                __m256i sc0 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(ms0, ms0));
                __m256i sc1 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(ms1, ms1));
                __m256i mn01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(ms0, 78), _mm_shuffle_epi32(ms1, 78)));
                __m256i t0 = _mm256_madd_epi16(_mm256_add_epi16(a0123, a4567), _mm256_permute4x64_epi64(sc0, 0xD8));
                __m256i t1 = _mm256_madd_epi16(_mm256_add_epi16(b0123, b4567), _mm256_permute4x64_epi64(sc1, 0xD8));
                iacc = _mm256_add_epi32(iacc, _mm256_permute4x64_epi64(_mm256_add_epi32(t0, t1), 0xD8));
                __m256i qs_sb = (sb == 0) ? _mm256_shuffle_epi32(q8sum, 0x00) :
                                (sb == 1) ? _mm256_shuffle_epi32(q8sum, 0x55) :
                                (sb == 2) ? _mm256_shuffle_epi32(q8sum, 0xAA) : _mm256_shuffle_epi32(q8sum, 0xFF);
                imin = _mm256_add_epi32(imin, _mm256_madd_epi16(qs_sb, mn01));
            }
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), cs, acc);
            acc_m = _mm256_fmadd_ps(_mm256_cvtepi32_ps(imin), cm, acc_m);
        }
        _mm256_storeu_ps(S + x * 8, _mm256_sub_ps(acc, acc_m));
    }
}

static void __attribute__((noinline))
ax8_gemv_m1(int nb, int N, const block_q4_Kx8 * __restrict B, const block_q8_K * __restrict Y, float * __restrict S) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m128i dup_lo = _mm_set_epi8(7,7,6,6,5,5,4,4,3,3,2,2,1,1,0,0);
    const __m128i dup_hi = _mm_set_epi8(15,15,14,14,13,13,12,12,11,11,10,10,9,9,8,8);
    for (int x = 0; x < N / 8; x++) {
        const block_q4_Kx8 *bp = B + x * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const __m256 yd = _mm256_set1_ps(Y[b].d);
            {
                __m256i ml, mh; unpack_64x6_avx2(bp[b].scales + 32, bp[b].scales + 80, &ml, &mh);
                __m128i q8s0 = _mm_loadu_si128((const __m128i *)(Y[b].bsums));
                __m128i q8s1 = _mm_loadu_si128((const __m128i *)(Y[b].bsums + 8));
                __m256i q8s  = _mm256_broadcastsi128_si256(_mm_hadd_epi16(q8s0, q8s1));
                __m128i l0 = _mm256_castsi256_si128(ml), h0 = _mm256_castsi256_si128(mh);
                __m128i l1 = _mm256_extracti128_si256(ml, 1), h1 = _mm256_extracti128_si256(mh, 1);
                __m256i im = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(q8s, 0x00), _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(l0, h0))),
                                     _mm256_madd_epi16(_mm256_shuffle_epi32(q8s, 0x55), _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(l0, h0)))),
                    _mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(q8s, 0xAA), _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(l1, h1))),
                                     _mm256_madd_epi16(_mm256_shuffle_epi32(q8s, 0xFF), _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(l1, h1)))));
                acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(im), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[b].dmin)), yd), acc);
            }
            __m256i sc_lo, sc_hi; unpack_64x6_avx2(bp[b].scales, bp[b].scales + 64, &sc_lo, &sc_hi);
            __m128i sl01 = _mm256_castsi256_si128(sc_lo), sh01 = _mm256_castsi256_si128(sc_hi);
            __m128i sl23 = _mm256_extracti128_si256(sc_lo, 1), sh23 = _mm256_extracti128_si256(sc_hi, 1);
            __m256i iacc = _mm256_setzero_si256();
            const int32_t *y32 = (const int32_t *)Y[b].qs;
            const uint8_t *qs  = bp[b].qs;
            #define DO_SB(SB, SL, SH, DM) do { \
                const uint8_t *qp = qs + (SB)*256; const int32_t *yl = y32 + (SB)*16, *yh = yl + 8; \
                __m256i w = _mm256_loadu_si256((const __m256i *)(qp + 0)); \
                __m256i a0 = _mm256_maddubs_epi16(_mm256_and_si256(w, m4b), _mm256_set1_epi32(yl[0])); \
                __m256i b0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4b), _mm256_set1_epi32(yh[0])); \
                w = _mm256_loadu_si256((const __m256i *)(qp + 32)); \
                __m256i a1 = _mm256_maddubs_epi16(_mm256_and_si256(w, m4b), _mm256_set1_epi32(yl[1])); \
                __m256i b1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4b), _mm256_set1_epi32(yh[1])); \
                for (int g = 2; g < 8; g += 2) { \
                    w = _mm256_loadu_si256((const __m256i *)(qp + g*32)); \
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_and_si256(w, m4b), _mm256_set1_epi32(yl[g]))); \
                    b0 = _mm256_add_epi16(b0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4b), _mm256_set1_epi32(yh[g]))); \
                    w = _mm256_loadu_si256((const __m256i *)(qp + (g+1)*32)); \
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_and_si256(w, m4b), _mm256_set1_epi32(yl[g+1]))); \
                    b1 = _mm256_add_epi16(b1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4b), _mm256_set1_epi32(yh[g+1]))); \
                } \
                iacc = _mm256_add_epi32(iacc, _mm256_add_epi32( \
                    _mm256_madd_epi16(_mm256_add_epi16(a0, a1), _mm256_cvtepu8_epi16(_mm_shuffle_epi8(SL, DM))), \
                    _mm256_madd_epi16(_mm256_add_epi16(b0, b1), _mm256_cvtepu8_epi16(_mm_shuffle_epi8(SH, DM))))); \
            } while (0)
            DO_SB(0, sl01, sh01, dup_lo); DO_SB(1, sl01, sh01, dup_hi);
            DO_SB(2, sl23, sh23, dup_lo); DO_SB(3, sl23, sh23, dup_hi);
            #undef DO_SB
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[b].d)), yd), acc);
        }
        _mm256_storeu_ps(S + x * 8, acc);
    }
}

static void __attribute__((noinline))
ax8_gemm_m4(int nb, int N, const block_q4_Kx8 * __restrict B, const block_q8_Kx4 * __restrict AP, float * const *S) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m128i dup_lo = _mm_set_epi8(7,7,6,6,5,5,4,4,3,3,2,2,1,1,0,0);
    const __m128i dup_hi = _mm_set_epi8(15,15,14,14,13,13,12,12,11,11,10,10,9,9,8,8);
    for (int x = 0; x < N / 8; x++) {
        const block_q4_Kx8 *bp = B + x * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        for (int b = 0; b < nb; b++) {
            __m256i sc_lo, sc_hi; unpack_64x6_avx2(bp[b].scales, bp[b].scales + 64, &sc_lo, &sc_hi);
            __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
            for (int sb = 0; sb < 4; sb++) {
                const uint8_t *qp = bp[b].qs + sb * 256;
                const int8_t  *yl = AP[b].qs + sb * 256, *yh = yl + 128;
                __m256i w = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)qp), m4b);
                __m256i yv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)yl));
                __m256i l0=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x00)), l1=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x55));
                __m256i l2=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xAA)), l3=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xFF));
                for (int g = 1; g < 8; g++) {
                    w = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(qp + g*32)), m4b);
                    yv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(yl + g*16)));
                    l0=_mm256_add_epi16(l0,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x00)));
                    l1=_mm256_add_epi16(l1,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x55)));
                    l2=_mm256_add_epi16(l2,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xAA)));
                    l3=_mm256_add_epi16(l3,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xFF)));
                }
                __m128i dm = (sb & 1) ? dup_hi : dup_lo;
                __m256i scl = _mm256_cvtepu8_epi16(_mm_shuffle_epi8((sb<2)?_mm256_castsi256_si128(sc_lo):_mm256_extracti128_si256(sc_lo,1), dm));
                i0=_mm256_add_epi32(i0,_mm256_madd_epi16(l0,scl)); i1=_mm256_add_epi32(i1,_mm256_madd_epi16(l1,scl));
                i2=_mm256_add_epi32(i2,_mm256_madd_epi16(l2,scl)); i3=_mm256_add_epi32(i3,_mm256_madd_epi16(l3,scl));

                w = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)qp), 4), m4b);
                yv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)yh));
                l0=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x00)); l1=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x55));
                l2=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xAA)); l3=_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xFF));
                for (int g = 1; g < 8; g++) {
                    w = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(qp + g*32)), 4), m4b);
                    yv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(yh + g*16)));
                    l0=_mm256_add_epi16(l0,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x00)));
                    l1=_mm256_add_epi16(l1,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0x55)));
                    l2=_mm256_add_epi16(l2,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xAA)));
                    l3=_mm256_add_epi16(l3,_mm256_maddubs_epi16(w,_mm256_shuffle_epi32(yv,0xFF)));
                }
                __m256i sch = _mm256_cvtepu8_epi16(_mm_shuffle_epi8((sb<2)?_mm256_castsi256_si128(sc_hi):_mm256_extracti128_si256(sc_hi,1), dm));
                i0=_mm256_add_epi32(i0,_mm256_madd_epi16(l0,sch)); i1=_mm256_add_epi32(i1,_mm256_madd_epi16(l1,sch));
                i2=_mm256_add_epi32(i2,_mm256_madd_epi16(l2,sch)); i3=_mm256_add_epi32(i3,_mm256_madd_epi16(l3,sch));
            }
            const __m256 cd = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[b].d));
            const __m256 cm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bp[b].dmin));
            __m256i ml, mh; unpack_64x6_avx2(bp[b].scales + 32, bp[b].scales + 80, &ml, &mh);
            __m128i l0=_mm256_castsi256_si128(ml), h0=_mm256_castsi256_si128(mh), l1=_mm256_extracti128_si256(ml,1), h1=_mm256_extracti128_si256(mh,1);
            __m256i m01=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(l0,h0)), m23=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(l0,h0));
            __m256i m45=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(l1,h1)), m67=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(l1,h1));
            const int16_t *bsp = AP[b].bsums;
            #define FIN(M, ACC, IA) do { \
                __m256 yd = _mm256_set1_ps(AP[b].d[M]); \
                ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(IA), _mm256_mul_ps(cd, yd), ACC); \
                __m128i blo = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bsp + 0*16 + (M)*4)), _mm_loadl_epi64((const __m128i *)(bsp + 1*16 + (M)*4))); \
                __m128i bhi = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bsp + 2*16 + (M)*4)), _mm_loadl_epi64((const __m128i *)(bsp + 3*16 + (M)*4))); \
                __m256i q8s = _mm256_broadcastsi128_si256(_mm_hadd_epi16(blo, bhi)); \
                __m256i im = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(q8s,0x00),m01), _mm256_madd_epi16(_mm256_shuffle_epi32(q8s,0x55),m23)), \
                                              _mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(q8s,0xAA),m45), _mm256_madd_epi16(_mm256_shuffle_epi32(q8s,0xFF),m67))); \
                ACC = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(im), _mm256_mul_ps(cm, yd), ACC); \
            } while (0)
            FIN(0, acc0, i0); FIN(1, acc1, i1); FIN(2, acc2, i2); FIN(3, acc3, i3);
            #undef FIN
        }
        _mm256_storeu_ps(S[0] + x * 8, acc0); _mm256_storeu_ps(S[1] + x * 8, acc1);
        _mm256_storeu_ps(S[2] + x * 8, acc2); _mm256_storeu_ps(S[3] + x * 8, acc3);
    }
}

int main(void) {
    set_low_prio();
    const int N = 4096, K = 4096, nb = K / QK_K;
    const size_t bytes = (size_t)N * (size_t)nb * sizeof(block_q4_K);
    block_q4_K   *W0  = (block_q4_K   *)alloc_aligned(bytes);
    block_q4_Kx8 *Wl  = (block_q4_Kx8 *)alloc_aligned(bytes);
    block_q4_Kx8 *Wax = (block_q4_Kx8 *)alloc_aligned(bytes);
    block_q8_K   *Y[4];
    float *Sref[4], *S1 = (float *)malloc(N * sizeof(float)), *S4[4];
    uint64_t rng = 0x55aa12345678ULL;
    for (int b = 0; b < N * nb; b++) {
        W0[b].d = fp32_to_fp16(0.0125f); W0[b].dmin = fp32_to_fp16(0.0085f);
        for (int i = 0; i < 12; i++)  { rng = rng * 6364136223846793005ULL + 1; W0[b].scales[i] = (uint8_t)(rng >> 56); }
        for (int i = 0; i < 128; i++) { rng = rng * 6364136223846793005ULL + 1; W0[b].qs[i] = (uint8_t)(rng >> 56); }
    }
    for (int m = 0; m < 4; m++) {
        Y[m] = (block_q8_K *)alloc_aligned((size_t)nb * sizeof(block_q8_K));
        Sref[m] = (float *)malloc(N * sizeof(float));
        S4[m]   = (float *)malloc(N * sizeof(float));
        for (int b = 0; b < nb; b++) {
            Y[m][b].d = 0.015625f; memset(Y[m][b].bsums, 0, sizeof(Y[m][b].bsums));
            for (int i = 0; i < 256; i++) {
                rng = rng * 6364136223846793005ULL + 1;
                int8_t v = (int8_t)((int)((rng >> 40) % 255ULL) - 127);
                Y[m][b].qs[i] = v; Y[m][b].bsums[i / 16] = (int16_t)(Y[m][b].bsums[i / 16] + v);
            }
        }
    }
    pack_llama8x8(W0, nb, N, Wl);
    pack_ax8(W0, nb, N, Wax);
    block_q8_Kx4 *Y4 = (block_q8_Kx4 *)alloc_aligned((size_t)nb * sizeof(block_q8_Kx4));
    pack_q8_4x4((const block_q8_K * const *)Y, Y4, nb);

    for (int m = 0; m < 4; m++) llama_style_gemv8x8(nb, N, Wl, Y[m], Sref[m]);
    ax8_gemv_m1(nb, N, Wax, Y[0], S1);
    ax8_gemm_m4(nb, N, Wax, Y4, S4);

    float maxe1 = 0.0f, maxe4 = 0.0f;
    for (int i = 0; i < N; i++) {
        float e1 = fabsf(S1[i] - Sref[0][i]); if (e1 > maxe1) maxe1 = e1;
        for (int m = 0; m < 4; m++) { float e4 = fabsf(S4[m][i] - Sref[m][i]); if (e4 > maxe4) maxe4 = e4; }
    }
    if (maxe1 > 1e-3f || maxe4 > 1e-3f) { printf("FAIL maxe1=%g maxe4=%g\n", maxe1, maxe4); return 1; }

    double best_l = 1e9, best_m1 = 1e9, best_m4 = 1e9;
    for (int it = 0; it < 10; it++) {
        double t0 = now_sec(); llama_style_gemv8x8(nb, N, Wl, Y[0], Sref[0]); double dt = now_sec() - t0; if (dt < best_l) best_l = dt;
        t0 = now_sec(); ax8_gemv_m1(nb, N, Wax, Y[0], S1); dt = now_sec() - t0; if (dt < best_m1) best_m1 = dt;
        t0 = now_sec(); ax8_gemm_m4(nb, N, Wax, Y4, S4); dt = now_sec() - t0; if (dt < best_m4) best_m4 = dt;
    }
    double gf = 2.0 * (double)N * (double)K / 1e9;
    printf("=========================================================================================\n");
    printf("AXIOM-FORGE K-QUANT AX8 (8x4) STANDALONE AVX2 BENCHMARK (4096x4096, 1T, 4.50 bpw = 0 extra B)\n");
    printf("=========================================================================================\n");
    printf("  Exactness vs llama.cpp-style 8x8: M=1 max_err=%.2e | M=4 max_err=%.2e | PASS\n", maxe1, maxe4);
    printf("  llama.cpp-style 8x8 GEMV (M=1)  : %6.2f GFLOPS (%6.1f us)\n", gf / best_l, best_l * 1e6);
    printf("  AX8 8x4 Zero-Shuffle GEMV (M=1) : %6.2f GFLOPS (%6.1f us) | Speedup: %.2fx\n", gf / best_m1, best_m1 * 1e6, best_l / best_m1);
    printf("  AX8 8x4 Zero-Spill GEMM   (M=4) : %6.2f GFLOPS (%6.1f us/tok) | Per-tok vs 8x8: %.2fx\n", 4.0 * gf / best_m4, best_m4 * 1e6 / 4.0, (4.0 * best_l) / best_m4);
    printf("=========================================================================================\n");

    free_aligned(W0); free_aligned(Wl); free_aligned(Wax); free_aligned(Y4); free(S1);
    for (int m = 0; m < 4; m++) { free_aligned(Y[m]); free(Sref[m]); free(S4[m]); }
    return 0;
}
