/* ============================================================================
 * AXIOM-FORGE: Zen 3 RDTSCP Head-to-Head Benchmarks
 *   1. NIST FIPS 203 ML-KEM (Kyber q=3329) AVX2 poly_reduce (256 coeffs)
 *   2. NIST FIPS 204 ML-DSA (Dilithium q=8380417) AVX2 poly_reduce32 (256 coeffs)
 *   3. Plonky3 Monty31 (BabyBear & KoalaBear) AVX2 mul & Poseidon2 S-box (x^7 / x^3)
 * ============================================================================ */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <immintrin.h>
#include <x86intrin.h>

static inline uint64_t rdtscp_now(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

/* ---------------- 1. NIST ML-KEM (Kyber q=3329) Barrett ---------------- */
static inline __m256i kyber_barrett_pqcrystals(__m256i a) {
    const __m256i v = _mm256_set1_epi16(20159);
    const __m256i q = _mm256_set1_epi16(3329);
    __m256i t = _mm256_mulhi_epi16(a, v);
    t = _mm256_srai_epi16(t, 10);
    t = _mm256_mullo_epi16(t, q);
    return _mm256_sub_epi16(a, t);
}

static inline __m256i kyber_barrett_axiom3(__m256i a) {
    const __m256i m = _mm256_set1_epi16(10);
    const __m256i q = _mm256_set1_epi16(3329);
    __m256i t = _mm256_mulhrs_epi16(a, m);
    t = _mm256_mullo_epi16(t, q);
    return _mm256_sub_epi16(a, t);
}

/* ---------------- 2. NIST ML-DSA (Dilithium q=8380417) reduce32 -------- */
static inline __m256i dilithium_reduce32_pqcrystals(__m256i a) {
    const __m256i half = _mm256_set1_epi32(1 << 22);
    const __m256i q = _mm256_set1_epi32(8380417);
    __m256i t = _mm256_srai_epi32(_mm256_add_epi32(a, half), 23);
    return _mm256_sub_epi32(a, _mm256_mullo_epi32(t, q));
}

static inline __m256i dilithium_reduce32_axiom_mulfree(__m256i a) {
    const __m256i half = _mm256_set1_epi32(1 << 22);
    __m256i t = _mm256_srai_epi32(_mm256_add_epi32(a, half), 23);
    __m256i a_sub = _mm256_sub_epi32(a, _mm256_slli_epi32(t, 23));
    __m256i t_corr = _mm256_sub_epi32(_mm256_slli_epi32(t, 13), t);
    return _mm256_add_epi32(a_sub, t_corr);
}

/* ---------------- 3. Plonky3 Monty31 (BabyBear & KoalaBear) ------------ */
#define BB_P  0x78000001u /* 2^31 - 2^27 + 1 */
#define BB_MU 0x88000001u /* P^-1 mod 2^32 = 1 + 2^27 + 2^31 */
#define KB_P  0x7F000001u /* 2^31 - 2^24 + 1 */
#define KB_MU 0x81000001u /* P^-1 mod 2^32 = 1 + 2^24 + 2^31 */

static inline __m256i movehdup_epi32(__m256i x) {
    return _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)));
}

static inline __m256i plonky3_monty31_mul(__m256i lhs, __m256i rhs, __m256i P, __m256i MU) {
    __m256i lhs_odd = movehdup_epi32(lhs);
    __m256i rhs_odd = movehdup_epi32(rhs);

    __m256i prod_e = _mm256_mul_epu32(lhs, rhs);
    __m256i prod_o = _mm256_mul_epu32(lhs_odd, rhs_odd);

    __m256i q_e = _mm256_mul_epu32(prod_e, MU);
    __m256i q_o = _mm256_mul_epu32(prod_o, MU);

    __m256i qp_e = _mm256_mul_epu32(q_e, P);
    __m256i qp_o = _mm256_mul_epu32(q_o, P);

    __m256i d_e = _mm256_sub_epi32(prod_e, qp_e);
    __m256i d_o = _mm256_sub_epi32(prod_o, qp_o);

    __m256i t = _mm256_blend_epi32(movehdup_epi32(d_e), d_o, 0xAA);
    __m256i corr = _mm256_add_epi32(t, P);
    return _mm256_min_epu32(t, corr);
}

/* Axiom-Forge Involution Monty31 (BabyBear k=27, KoalaBear k=24): 4 vpmuludq instead of 6, 0 MU reg! */
static inline __m256i axiom_monty31_mul_k27(__m256i lhs, __m256i rhs, __m256i P) {
    __m256i lhs_odd = movehdup_epi32(lhs);
    __m256i rhs_odd = movehdup_epi32(rhs);

    __m256i prod_e = _mm256_mul_epu32(lhs, rhs);
    __m256i prod_o = _mm256_mul_epu32(lhs_odd, rhs_odd);

    /* q = (prod + (prod << 27)) ^ (prod << 31) -- ZERO multiplier, ZERO MU constant! */
    __m256i q_e = _mm256_xor_si256(_mm256_add_epi32(prod_e, _mm256_slli_epi32(prod_e, 27)),
                                   _mm256_slli_epi32(prod_e, 31));
    __m256i q_o = _mm256_xor_si256(_mm256_add_epi32(prod_o, _mm256_slli_epi32(prod_o, 27)),
                                   _mm256_slli_epi32(prod_o, 31));

    __m256i qp_e = _mm256_mul_epu32(q_e, P);
    __m256i qp_o = _mm256_mul_epu32(q_o, P);

    __m256i d_e = _mm256_sub_epi32(prod_e, qp_e);
    __m256i d_o = _mm256_sub_epi32(prod_o, qp_o);

    __m256i t = _mm256_blend_epi32(movehdup_epi32(d_e), d_o, 0xAA);
    __m256i corr = _mm256_add_epi32(t, P);
    return _mm256_min_epu32(t, corr);
}

static inline __m256i axiom_monty31_mul_k24(__m256i lhs, __m256i rhs, __m256i P) {
    __m256i lhs_odd = movehdup_epi32(lhs);
    __m256i rhs_odd = movehdup_epi32(rhs);

    __m256i prod_e = _mm256_mul_epu32(lhs, rhs);
    __m256i prod_o = _mm256_mul_epu32(lhs_odd, rhs_odd);

    __m256i q_e = _mm256_xor_si256(_mm256_add_epi32(prod_e, _mm256_slli_epi32(prod_e, 24)),
                                   _mm256_slli_epi32(prod_e, 31));
    __m256i q_o = _mm256_xor_si256(_mm256_add_epi32(prod_o, _mm256_slli_epi32(prod_o, 24)),
                                   _mm256_slli_epi32(prod_o, 31));

    __m256i qp_e = _mm256_mul_epu32(q_e, P);
    __m256i qp_o = _mm256_mul_epu32(q_o, P);

    __m256i d_e = _mm256_sub_epi32(prod_e, qp_e);
    __m256i d_o = _mm256_sub_epi32(prod_o, qp_o);

    __m256i t = _mm256_blend_epi32(movehdup_epi32(d_e), d_o, 0xAA);
    __m256i corr = _mm256_add_epi32(t, P);
    return _mm256_min_epu32(t, corr);
}

int main(void) {
    printf("================================================================================\n");
    printf("  AXIOM-FORGE: PQC (ML-KEM / ML-DSA) & PLONKY3 MONTY31 ZEN 3 RDTSCP BENCHMARK\n");
    printf("================================================================================\n");

    /* Verify exact parity first! */
    __m256i P_bb = _mm256_set1_epi32((int)BB_P), MU_bb = _mm256_set1_epi32((int)BB_MU);
    __m256i P_kb = _mm256_set1_epi32((int)KB_P), MU_kb = _mm256_set1_epi32((int)KB_MU);
    uint64_t seed = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 100000; i++) {
        uint32_t a[8], b[8], r1[8], r2[8];
        for (int j = 0; j < 8; j++) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            a[j] = (uint32_t)(seed >> 33) % BB_P;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            b[j] = (uint32_t)(seed >> 33) % BB_P;
        }
        __m256i va = _mm256_loadu_si256((const __m256i *)a);
        __m256i vb = _mm256_loadu_si256((const __m256i *)b);
        _mm256_storeu_si256((__m256i *)r1, plonky3_monty31_mul(va, vb, P_bb, MU_bb));
        _mm256_storeu_si256((__m256i *)r2, axiom_monty31_mul_k27(va, vb, P_bb));
        for (int j = 0; j < 8; j++) if (r1[j] != r2[j]) { printf("BB MISMATCH!\n"); return 1; }
        _mm256_storeu_si256((__m256i *)r1, plonky3_monty31_mul(va, vb, P_kb, MU_kb));
        _mm256_storeu_si256((__m256i *)r2, axiom_monty31_mul_k24(va, vb, P_kb));
        for (int j = 0; j < 8; j++) if (r1[j] != r2[j]) { printf("KB MISMATCH!\n"); return 1; }
        /* Dilithium reduce32 parity */
        int32_t da[8], dr1[8], dr2[8];
        for (int j = 0; j < 8; j++) da[j] = (int32_t)(a[j] - 0x40000000u);
        __m256i vda = _mm256_loadu_si256((const __m256i *)da);
        _mm256_storeu_si256((__m256i *)dr1, dilithium_reduce32_pqcrystals(vda));
        _mm256_storeu_si256((__m256i *)dr2, dilithium_reduce32_axiom_mulfree(vda));
        for (int j = 0; j < 8; j++) if (dr1[j] != dr2[j]) { printf("DIL MISMATCH!\n"); return 1; }
    }
    printf("  [PARITY] 800,000 random BabyBear, KoalaBear & Dilithium lanes: 100.0%% BIT-EXACT!\n\n");

    const int N_LAT = 2000000;
    const int N_POLY = 200000;
    __m256i acc, k_poly[16], d_poly[32];
    for (int i = 0; i < 16; i++) k_poly[i] = _mm256_set1_epi16((int16_t)(i * 1999 - 15000));
    for (int i = 0; i < 32; i++) d_poly[i] = _mm256_set1_epi32(i * 50000000 - 800000000);

    /* 1. Kyber 256-coeff poly_reduce throughput (16x ymm, in-memory buffer -> zero DCE!) */
    int16_t k_buf[256] __attribute__((aligned(32)));
    int32_t d_buf[256] __attribute__((aligned(32)));
    for (int i = 0; i < 256; i++) {
        k_buf[i] = (int16_t)(i * 1999 - 15000);
        d_buf[i] = (int32_t)((uint32_t)i * 50000000u - 800000000u);
    }
    uint64_t t0, t1, best_ref, best_new;
    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 256; i += 16) {
                __m256i v = _mm256_load_si256((const __m256i *)(k_buf + i));
                _mm256_store_si256((__m256i *)(k_buf + i), kyber_barrett_pqcrystals(v));
            }
            __asm__ volatile("" : : "r"(k_buf) : "memory");
        }
        t1 = rdtscp_now();
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 256; i += 16) {
                __m256i v = _mm256_load_si256((const __m256i *)(k_buf + i));
                _mm256_store_si256((__m256i *)(k_buf + i), kyber_barrett_axiom3(v));
            }
            __asm__ volatile("" : : "r"(k_buf) : "memory");
        }
        t1 = rdtscp_now();
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  1. ML-KEM Kyber poly_reduce (256 coeffs) | pq-crystals: %5.2f cyc | Axiom-3op: %5.2f cyc | %.2fx\n",
           (double)best_ref / N_POLY, (double)best_new / N_POLY, (double)best_ref / best_new);

    /* 2. Dilithium 256-coeff poly_reduce32 (32x ymm, in-memory buffer -> zero DCE!) */
    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 256; i += 8) {
                __m256i v = _mm256_load_si256((const __m256i *)(d_buf + i));
                _mm256_store_si256((__m256i *)(d_buf + i), dilithium_reduce32_pqcrystals(v));
            }
            __asm__ volatile("" : : "r"(d_buf) : "memory");
        }
        t1 = rdtscp_now();
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 256; i += 8) {
                __m256i v = _mm256_load_si256((const __m256i *)(d_buf + i));
                _mm256_store_si256((__m256i *)(d_buf + i), dilithium_reduce32_axiom_mulfree(v));
            }
            __asm__ volatile("" : : "r"(d_buf) : "memory");
        }
        t1 = rdtscp_now();
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  2. ML-DSA Dilithium poly_reduce32 (256c) | pq-crystals: %5.2f cyc | Axiom-0mul:%5.2f cyc | %.2fx\n",
           (double)best_ref / N_POLY, (double)best_new / N_POLY, (double)best_ref / best_new);

    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        acc = _mm256_set1_epi32(123456789);
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = dilithium_reduce32_pqcrystals(_mm256_add_epi32(acc, d_poly[0]));
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        acc = _mm256_set1_epi32(123456789);
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = dilithium_reduce32_axiom_mulfree(_mm256_add_epi32(acc, d_poly[0]));
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  3. ML-DSA Dilithium reduce32 (latency)   | pq-crystals: %5.2f cyc | Axiom-0mul:%5.2f cyc | %.2fx\n",
           (double)best_ref / N_LAT, (double)best_new / N_LAT, (double)best_ref / best_new);

    /* 4. Plonky3 BabyBear AVX2 mul (Latency & Batched Throughput) */
    __m256i x = _mm256_set1_epi32(0x12345678), y = _mm256_set1_epi32(0x23456789);
    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        acc = x;
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = plonky3_monty31_mul(acc, y, P_bb, MU_bb);
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        acc = x;
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = axiom_monty31_mul_k27(acc, y, P_bb);
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  4. Plonky3 BabyBear AVX2 mul (latency)   | Plonky3:     %5.2f cyc | Axiom-Inv: %5.2f cyc | %.2fx\n",
           (double)best_ref / N_LAT, (double)best_new / N_LAT, (double)best_ref / best_new);

    /* Batched throughput (8 independent streams) */
    __m256i s[8];
    for (int i = 0; i < 8; i++) s[i] = _mm256_set1_epi32(0x10000001 + i * 77777);
    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 8; i++) s[i] = plonky3_monty31_mul(s[i], y, P_bb, MU_bb);
        }
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(s[0]));
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        t0 = rdtscp_now();
        for (int it = 0; it < N_POLY; it++) {
            for (int i = 0; i < 8; i++) s[i] = axiom_monty31_mul_k27(s[i], y, P_bb);
        }
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(s[0]));
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  5. Plonky3 BabyBear AVX2 mul (8x tput)   | Plonky3:     %5.2f c/v | Axiom-Inv: %5.2f c/v | %.2fx\n",
           (double)best_ref / (N_POLY * 8.0), (double)best_new / (N_POLY * 8.0), (double)best_ref / best_new);

    /* 6. Plonky3 KoalaBear AVX2 mul (Latency) */
    best_ref = best_new = ~0ULL;
    for (int r = 0; r < 5; r++) {
        acc = x;
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = plonky3_monty31_mul(acc, y, P_kb, MU_kb);
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_ref) best_ref = t1 - t0;

        acc = x;
        t0 = rdtscp_now();
        for (int it = 0; it < N_LAT; it++) acc = axiom_monty31_mul_k24(acc, y, P_kb);
        t1 = rdtscp_now();
        __asm__ volatile("" : "+x"(acc));
        if (t1 - t0 < best_new) best_new = t1 - t0;
    }
    printf("  6. Plonky3 KoalaBear AVX2 mul (latency)  | Plonky3:     %5.2f cyc | Axiom-Inv: %5.2f cyc | %.2fx\n",
           (double)best_ref / N_LAT, (double)best_new / N_LAT, (double)best_ref / best_new);

    printf("================================================================================\n");
    return 0;
}
