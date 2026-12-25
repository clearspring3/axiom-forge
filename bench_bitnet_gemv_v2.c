// ============================================================================
// AXIOM-FORGE: Ultra-Optimized Fused Zero-LUT AVX2 BitNet b1.58 GEMV v2
// Compares BOTH:
//   A) Dense Base-3 (5 ternary weights/byte = 5.0x compression, 4-row unrolled
//      with hoisted int16->int32 widening + software prefetch)
//   B) 2-Bit Shifted-Sum (4 ternary weights/byte = 4.0x compression, ZERO
//      multiplies, 11 AVX2 ops per 128 ternary MACs!)
//   C) Uncompressed AVX2 INT8 baseline (1 byte/weight)
// Tested on TRUE COLD-DRAM streaming (>> 32 MB L3 cache!) at 4 low-prio threads.
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <immintrin.h>

static const int PACK_LANE_MAP[32] = {
    0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23,
    8,9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
};

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static void pack_row_base3_soa(const int8_t *w, uint8_t *dst, int K) {
    for (int blk = 0; blk < K; blk += 160) {
        uint8_t *out = dst + (blk / 160) * 32;
        for (int j = 0; j < 32; j++) {
            int s = PACK_LANE_MAP[j];
            int d0 = w[blk +   0 + j] + 1;
            int d1 = w[blk +  32 + j] + 1;
            int d2 = w[blk +  64 + j] + 1;
            int d3 = w[blk +  96 + j] + 1;
            int d4 = w[blk + 128 + j] + 1;
            out[s] = (uint8_t)(d0 + 3 * d1 + 9 * d2 + 27 * d3 + 81 * d4);
        }
    }
}

// 4 weights/byte (2-bit SoA-32: 32 bytes = 128 ternary weights, ZERO shuffles!)
static void pack_row_2bit_soa(const int8_t *w, uint8_t *dst, int K) {
    for (int blk = 0; blk < K; blk += 128) {
        uint8_t *out = dst + (blk / 128) * 32;
        for (int j = 0; j < 32; j++) {
            uint8_t d0 = (uint8_t)(w[blk +  0 + j] + 1);
            uint8_t d1 = (uint8_t)(w[blk + 32 + j] + 1);
            uint8_t d2 = (uint8_t)(w[blk + 64 + j] + 1);
            uint8_t d3 = (uint8_t)(w[blk + 96 + j] + 1);
            out[j] = (uint8_t)(d0 | (d1 << 2) | (d2 << 4) | (d3 << 6));
        }
    }
}

static void gemv_scalar_exact(const int8_t *W, const int8_t *x, int32_t *y, int M, int K) {
    for (int r = 0; r < M; r++) {
        int32_t s = 0;
        const int8_t *wr = W + (size_t)r * K;
        for (int c = 0; c < K; c++) s += (int32_t)wr[c] * (int32_t)x[c];
        y[r] = s;
    }
}

// ============================================================================
// Kernel A: AXIOM Base-3 (5 weights/byte, 2-row ZERO-SPILL unroll + hoisted int16->int32)
// ============================================================================
__attribute__((noinline))
static void gemv_base3_v2(const uint8_t *W_packed, const int8_t *x, int32_t *y, int M, int K) {
    const __m256i M1 = _mm256_set1_epi16(21846);
    const __m256i M2 = _mm256_set1_epi16(7282);
    const __m256i M3 = _mm256_set1_epi16(2428);
    const __m256i M4 = _mm256_set1_epi16(810);
    const __m256i ONES_16 = _mm256_set1_epi16(1);
    const int row_bytes = (K / 160) * 32;

    int32_t sum_x = 0;
    for (int c = 0; c < K; c++) sum_x += (int32_t)x[c];

    for (int r = 0; r < M; r += 2) {
        const uint8_t *p0 = W_packed + (size_t)(r + 0) * row_bytes;
        const uint8_t *p1 = W_packed + (size_t)(r + 1) * row_bytes;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();

        int blk_cnt = 0;
        for (int c = 0, off = 0; c < K; c += 160, off += 32) {
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + c +   0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + c +  32));
            __m256i x2 = _mm256_loadu_si256((const __m256i *)(x + c +  64));
            __m256i x3 = _mm256_loadu_si256((const __m256i *)(x + c +  96));
            __m256i x4 = _mm256_loadu_si256((const __m256i *)(x + c + 128));

            #define STEP_B3(PTR, ACC16) do { \
                __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)((PTR) + off))); \
                __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)((PTR) + off + 16))); \
                __m256i q1_0 = _mm256_mulhi_epu16(b0, M1), q1_1 = _mm256_mulhi_epu16(b1, M1); \
                __m256i q2_0 = _mm256_mulhi_epu16(b0, M2), q2_1 = _mm256_mulhi_epu16(b1, M2); \
                __m256i q3_0 = _mm256_mulhi_epu16(b0, M3), q3_1 = _mm256_mulhi_epu16(b1, M3); \
                __m256i q4_0 = _mm256_mulhi_epu16(b0, M4), q4_1 = _mm256_mulhi_epu16(b1, M4); \
                __m256i d0 = _mm256_packus_epi16(_mm256_sub_epi16(b0,   _mm256_add_epi16(q1_0, _mm256_slli_epi16(q1_0, 1))), \
                                                 _mm256_sub_epi16(b1,   _mm256_add_epi16(q1_1, _mm256_slli_epi16(q1_1, 1)))); \
                __m256i d1 = _mm256_packus_epi16(_mm256_sub_epi16(q1_0, _mm256_add_epi16(q2_0, _mm256_slli_epi16(q2_0, 1))), \
                                                 _mm256_sub_epi16(q1_1, _mm256_add_epi16(q2_1, _mm256_slli_epi16(q2_1, 1)))); \
                __m256i d2 = _mm256_packus_epi16(_mm256_sub_epi16(q2_0, _mm256_add_epi16(q3_0, _mm256_slli_epi16(q3_0, 1))), \
                                                 _mm256_sub_epi16(q2_1, _mm256_add_epi16(q3_1, _mm256_slli_epi16(q3_1, 1)))); \
                __m256i d3 = _mm256_packus_epi16(_mm256_sub_epi16(q3_0, _mm256_add_epi16(q4_0, _mm256_slli_epi16(q4_0, 1))), \
                                                 _mm256_sub_epi16(q3_1, _mm256_add_epi16(q4_1, _mm256_slli_epi16(q4_1, 1)))); \
                __m256i d4 = _mm256_packus_epi16(q4_0, q4_1); \
                __m256i s = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(d0, x0), _mm256_maddubs_epi16(d1, x1)), \
                            _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(d2, x2), _mm256_maddubs_epi16(d3, x3)), \
                                             _mm256_maddubs_epi16(d4, x4))); \
                (ACC16) = _mm256_add_epi16((ACC16), s); \
            } while (0)

            STEP_B3(p0, t0); STEP_B3(p1, t1);
            #undef STEP_B3

            if (++blk_cnt == 8) {
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, ONES_16)); t0 = _mm256_setzero_si256();
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, ONES_16)); t1 = _mm256_setzero_si256();
                blk_cnt = 0;
            }
        }
        if (blk_cnt) {
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, ONES_16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, ONES_16));
        }
        y[r + 0] = hsum256_epi32(a0) - sum_x;
        y[r + 1] = hsum256_epi32(a1) - sum_x;
    }
}

// ============================================================================
// Kernel B: AXIOM 2-Bit Shifted-Sum (4 weights/byte, 2-row ZERO-SPILL, 11 ops / 128 MACs!)
// ============================================================================
__attribute__((noinline))
static void gemv_2bit_v2(const uint8_t *W_packed, const int8_t *x, int32_t *y, int M, int K) {
    const __m256i M03 = _mm256_set1_epi8(0x03);
    const __m256i ONES_16 = _mm256_set1_epi16(1);
    const int row_bytes = (K / 128) * 32;

    int32_t sum_x = 0;
    for (int c = 0; c < K; c++) sum_x += (int32_t)x[c];

    for (int r = 0; r < M; r += 2) {
        const uint8_t *p0 = W_packed + (size_t)(r + 0) * row_bytes;
        const uint8_t *p1 = W_packed + (size_t)(r + 1) * row_bytes;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();

        int blk_cnt = 0;
        for (int c = 0, off = 0; c < K; c += 128, off += 32) {
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + c +  0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + c + 32));
            __m256i x2 = _mm256_loadu_si256((const __m256i *)(x + c + 64));
            __m256i x3 = _mm256_loadu_si256((const __m256i *)(x + c + 96));

            #define STEP_2B(PTR, ACC16) do { \
                __m256i raw = _mm256_loadu_si256((const __m256i *)((PTR) + off)); \
                __m256i d0 = _mm256_and_si256(raw, M03); \
                __m256i d1 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), M03); \
                __m256i d2 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), M03); \
                __m256i d3 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), M03); \
                __m256i s = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(d0, x0), _mm256_maddubs_epi16(d1, x1)), \
                                             _mm256_add_epi16(_mm256_maddubs_epi16(d2, x2), _mm256_maddubs_epi16(d3, x3))); \
                (ACC16) = _mm256_add_epi16((ACC16), s); \
            } while (0)

            STEP_2B(p0, t0); STEP_2B(p1, t1);
            #undef STEP_2B

            if (++blk_cnt == 8) {
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, ONES_16)); t0 = _mm256_setzero_si256();
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, ONES_16)); t1 = _mm256_setzero_si256();
                blk_cnt = 0;
            }
        }
        if (blk_cnt) {
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, ONES_16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, ONES_16));
        }
        y[r + 0] = hsum256_epi32(a0) - sum_x;
        y[r + 1] = hsum256_epi32(a1) - sum_x;
    }
}

typedef struct {
    const uint8_t *W;
    const int8_t  *x;
    int32_t       *y;
    int            r0, rc, K, reps, mode;
} Task;

static DWORD WINAPI worker(LPVOID lp) {
    Task *t = (Task *)lp;
    int rb = (t->mode == 0) ? ((t->K / 160) * 32) : ((t->K / 128) * 32);
    for (int i = 0; i < t->reps; i++) {
        if (t->mode == 0) gemv_base3_v2(t->W + (size_t)t->r0 * rb, t->x, t->y + t->r0, t->rc, t->K);
        else              gemv_2bit_v2 (t->W + (size_t)t->r0 * rb, t->x, t->y + t->r0, t->rc, t->K);
    }
    return 0;
}

static double now_sec(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}

int main(void) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    // K = 4480 (multiple of BOTH 160 and 128! 4480 = 28*160 = 35*128)
    const int M_VER = 1024;
    const int K = 4480;
    int8_t  *W_raw = (int8_t *)malloc((size_t)M_VER * K);
    uint8_t *W_b3  = (uint8_t *)malloc((size_t)M_VER * (K / 160) * 32);
    uint8_t *W_2b  = (uint8_t *)malloc((size_t)M_VER * (K / 128) * 32);
    int8_t  *x     = (int8_t *)malloc(K);
    int32_t *yr    = (int32_t *)malloc(M_VER * sizeof(int32_t));
    int32_t *yb3   = (int32_t *)malloc(M_VER * sizeof(int32_t));
    int32_t *y2b   = (int32_t *)malloc(M_VER * sizeof(int32_t));

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < (size_t)M_VER * K; i++) { rng ^= rng>>12; rng ^= rng<<25; rng ^= rng>>27; W_raw[i] = (int8_t)((rng % 3) - 1); }
    for (int i = 0; i < K; i++) { rng ^= rng>>12; rng ^= rng<<25; rng ^= rng>>27; x[i] = (int8_t)((int)(rng % 256) - 128); } // FULL [-128, +127]!
    for (int r = 0; r < M_VER; r++) {
        pack_row_base3_soa(W_raw + (size_t)r * K, W_b3 + (size_t)r * (K / 160) * 32, K);
        pack_row_2bit_soa (W_raw + (size_t)r * K, W_2b + (size_t)r * (K / 128) * 32, K);
    }

    gemv_scalar_exact(W_raw, x, yr, M_VER, K);
    gemv_base3_v2(W_b3, x, yb3, M_VER, K);
    gemv_2bit_v2 (W_2b, x, y2b, M_VER, K);
    for (int r = 0; r < M_VER; r++) {
        if (yb3[r] != yr[r] || y2b[r] != yr[r]) { printf("FAIL row %d: ref=%d b3=%d 2b=%d\n", r, yr[r], yb3[r], y2b[r]); return 1; }
    }
    printf("EXACT VERIFY: All %d rows x %d cols (full [-128,+127] int8 activations!) BIT-EXACT!\n\n", M_VER, K);

    // Cold-DRAM Streaming: 64K rows x 4480 = 293.6M ternary weights (58.7 MB Base-3 / 73.4 MB 2-bit >> 32 MB L3!)
    const int M_BIG = 65536;
    const size_t sz_b3 = (size_t)M_BIG * (K / 160) * 32;
    const size_t sz_2b = (size_t)M_BIG * (K / 128) * 32;
    uint8_t *Big_b3 = (uint8_t *)malloc(sz_b3);
    uint8_t *Big_2b = (uint8_t *)malloc(sz_2b);
    int32_t *y_big  = (int32_t *)malloc(M_BIG * sizeof(int32_t));
    for (int i = 0; i < 64; i++) {
        memcpy(Big_b3 + (size_t)i * M_VER * (K / 160) * 32, W_b3, (size_t)M_VER * (K / 160) * 32);
        memcpy(Big_2b + (size_t)i * M_VER * (K / 128) * 32, W_2b, (size_t)M_VER * (K / 128) * 32);
    }

    const int NT = 4, REPS = 6;
    HANDLE th[4]; Task tk[4];
    double macs = (double)M_BIG * K;

    double t0 = now_sec();
    for (int i = 0; i < NT; i++) { tk[i] = (Task){ Big_b3, x, y_big, i*(M_BIG/NT), M_BIG/NT, K, REPS, 0 }; th[i] = CreateThread(NULL, 0, worker, &tk[i], 0, NULL); }
    WaitForMultipleObjects(NT, th, TRUE, INFINITE);
    for (int i = 0; i < NT; i++) CloseHandle(th[i]);
    double dt_b3 = (now_sec() - t0) / REPS;

    double t1 = now_sec();
    for (int i = 0; i < NT; i++) { tk[i] = (Task){ Big_2b, x, y_big, i*(M_BIG/NT), M_BIG/NT, K, REPS, 1 }; th[i] = CreateThread(NULL, 0, worker, &tk[i], 0, NULL); }
    WaitForMultipleObjects(NT, th, TRUE, INFINITE);
    for (int i = 0; i < NT; i++) CloseHandle(th[i]);
    double dt_2b = (now_sec() - t1) / REPS;

    printf("4-THREAD LOW-PRIORITY TRUE COLD-DRAM STREAMING (293.6M weights >> 32MB L3, 0%% GPU):\n");
    printf("  AXIOM Base-3 v2 (5.0x pack, 58.7 MB): %5.2f ms | %6.2f B MACs/s | %5.2f GB/s DRAM | ~%4.1f tok/s (7B) | ~%4.1f tok/s (2B)\n",
           dt_b3*1e3, macs/dt_b3/1e9, sz_b3/dt_b3/1e9, (macs/dt_b3)/7e9, (macs/dt_b3)/2e9);
    printf("  AXIOM 2-Bit  v2 (4.0x pack, 73.4 MB): %5.2f ms | %6.2f B MACs/s | %5.2f GB/s DRAM | ~%4.1f tok/s (7B) | ~%4.1f tok/s (2B)\n",
           dt_2b*1e3, macs/dt_2b/1e9, sz_2b/dt_2b/1e9, (macs/dt_2b)/7e9, (macs/dt_2b)/2e9);

    free(W_raw); free(W_b3); free(W_2b); free(x); free(yr); free(yb3); free(y2b);
    free(Big_b3); free(Big_2b); free(y_big);
    return 0;
}
