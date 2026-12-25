/*
 * AXIOM-FORGE FRONTIER B: Real AVX2 Hardware Verification & Benchmark of Flip-Graph
 * Discovered Bilinear Matrix Multiplication Algorithms (<2,2,2>=7, <2,3,3>=15,
 * <3,3,3>=23, <2,4,4>=26, <3,3,4>=29, <3,4,4>=40) over GF(2) Block Matrices (512x512-bit blocks)!
 *
 * Every discovered algorithm (auto-evolved from schoolbook with ZERO human hints by forge_tensor.c
 * and formally Z3-proven UNSAT in exp_bilinear_tensor_proof.py) is executed on real 512x512-bit
 * AVX2 binary block matrices (e.g., 1536x1536 * 1536x2048 for <3,3,4>) and verified 100% bit-exact!
 *
 * Build & run:
 *   gcc -O3 -march=native bench_bilinear_tensor_avx2.c -o bench_bilinear_tensor_avx2
 *   ./bench_bilinear_tensor_avx2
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

/* 512x512 binary block matrix over GF(2): 512 rows x 512 bits = 32 KB (512 x 2 __m256i YMM rows!) */
typedef struct __attribute__((aligned(32))) {
    __m256i r[512][2];
} Mat512;

static inline void mat512_zero(Mat512 *c) { memset(c, 0, sizeof(*c)); }

static inline void mat512_xor_into(Mat512 *dst, const Mat512 *src) {
    for (int i = 0; i < 512; i++) {
        dst->r[i][0] = _mm256_xor_si256(dst->r[i][0], src->r[i][0]);
        dst->r[i][1] = _mm256_xor_si256(dst->r[i][1], src->r[i][1]);
    }
}

/* Fast AVX2 512x512 GF(2) block multiply (M4RI 8-bit Gray-code LUTs with 512-bit 2xYMM vpxor!) */
static void mat512_mul_xor(Mat512 *C, const Mat512 *A, const Mat512 *B) {
    static __m256i tbl0[256] __attribute__((aligned(32)));
    static __m256i tbl1[256] __attribute__((aligned(32)));
    const uint8_t *a_bytes = (const uint8_t *)A->r;
    for (int grp = 0; grp < 64; grp++) {
        tbl0[0] = _mm256_setzero_si256();
        tbl1[0] = _mm256_setzero_si256();
        for (int b = 0; b < 8; b++) {
            __m256i row0 = B->r[grp * 8 + b][0];
            __m256i row1 = B->r[grp * 8 + b][1];
            int step = 1 << b;
            for (int k = 0; k < step; k++) {
                tbl0[step + k] = _mm256_xor_si256(tbl0[k], row0);
                tbl1[step + k] = _mm256_xor_si256(tbl1[k], row1);
            }
        }
        for (int i = 0; i < 512; i++) {
            uint8_t idx = a_bytes[i * 64 + grp];
            C->r[i][0] = _mm256_xor_si256(C->r[i][0], tbl0[idx]);
            C->r[i][1] = _mm256_xor_si256(C->r[i][1], tbl1[idx]);
        }
    }
}

static const uint32_t T_MM222[7][3] = {
    {15U, 12U, 1U},
    {13U, 13U, 9U},
    {5U, 15U, 8U},
    {8U, 5U, 12U},
    {2U, 8U, 3U},
    {1U, 2U, 10U},
    {12U, 1U, 5U}
};
static const uint32_t T_MM233[15][3] = {
    {9U, 365U, 4U},
    {35U, 75U, 42U},
    {38U, 27U, 26U},
    {11U, 360U, 44U},
    {14U, 329U, 28U},
    {36U, 219U, 2U},
    {27U, 363U, 40U},
    {6U, 9U, 27U},
    {8U, 332U, 36U},
    {7U, 73U, 7U},
    {56U, 331U, 56U},
    {16U, 371U, 8U},
    {32U, 139U, 18U},
    {3U, 72U, 45U},
    {54U, 347U, 24U}
};
static const uint32_t T_MM333[23][3] = {
    {2U, 144U, 63U},
    {360U, 360U, 9U},
    {72U, 365U, 48U},
    {18U, 72U, 56U},
    {304U, 168U, 201U},
    {16U, 432U, 45U},
    {64U, 260U, 507U},
    {119U, 2U, 6U},
    {48U, 390U, 219U},
    {18U, 439U, 61U},
    {128U, 56U, 128U},
    {310U, 448U, 73U},
    {54U, 65U, 72U},
    {91U, 7U, 4U},
    {118U, 259U, 77U},
    {320U, 288U, 320U},
    {112U, 262U, 246U},
    {56U, 6U, 45U},
    {54U, 130U, 75U},
    {63U, 1U, 5U},
    {90U, 367U, 57U},
    {432U, 40U, 192U},
    {448U, 32U, 320U}
};
static const uint32_t T_MM244[26][3] = {
    {136U, 41130U, 48U},
    {99U, 28855U, 244U},
    {51U, 29110U, 240U},
    {48U, 29106U, 224U},
    {9U, 28672U, 2U},
    {102U, 28791U, 4U},
    {144U, 2570U, 32U},
    {216U, 45499U, 56U},
    {1U, 28930U, 14U},
    {100U, 29815U, 164U},
    {2U, 32U, 14U},
    {32U, 17476U, 224U},
    {160U, 16817U, 221U},
    {3U, 176U, 241U},
    {163U, 433U, 253U},
    {5U, 256U, 11U},
    {168U, 16657U, 61U},
    {80U, 49164U, 176U},
    {212U, 31675U, 168U},
    {170U, 273U, 13U},
    {221U, 29115U, 8U},
    {96U, 29879U, 68U},
    {68U, 3276U, 160U},
    {208U, 48059U, 136U},
    {4U, 768U, 170U},
    {8U, 20480U, 51U}
};
static const uint32_t T_MM334[29][3] = {
    {195U, 2176U, 3584U},
    {48U, 3669U, 130U},
    {167U, 3264U, 1280U},
    {55U, 3839U, 114U},
    {8U, 3822U, 80U},
    {54U, 3615U, 2U},
    {390U, 136U, 10U},
    {36U, 272U, 3595U},
    {391U, 2440U, 3850U},
    {5U, 85U, 228U},
    {511U, 3717U, 672U},
    {64U, 2185U, 1280U},
    {53U, 3765U, 226U},
    {1U, 17U, 5U},
    {45U, 3808U, 224U},
    {63U, 3823U, 624U},
    {387U, 3461U, 3594U},
    {216U, 2720U, 512U},
    {167U, 3536U, 256U},
    {384U, 1157U, 2058U},
    {463U, 3720U, 160U},
    {455U, 2184U, 4000U},
    {32U, 1365U, 3867U},
    {7U, 1109U, 3965U},
    {3U, 1045U, 3596U},
    {127U, 1071U, 512U},
    {487U, 2181U, 1184U},
    {39U, 1093U, 2427U},
    {24U, 3813U, 704U}
};
static const uint32_t T_MM344[40][3] = {
    {1282U, 11040U, 1367U},
    {2050U, 19776U, 1360U},
    {256U, 11046U, 768U},
    {800U, 8751U, 288U},
    {1294U, 2304U, 7U},
    {3U, 80U, 2457U},
    {1U, 21843U, 1U},
    {35U, 21848U, 2456U},
    {170U, 32768U, 13U},
    {1285U, 8U, 2448U},
    {166U, 23808U, 2461U},
    {10U, 47872U, 85U},
    {5U, 21760U, 2457U},
    {3264U, 10500U, 1536U},
    {2U, 26208U, 1365U},
    {1U, 6U, 3U},
    {544U, 8767U, 256U},
    {192U, 3328U, 1632U},
    {32U, 56784U, 2184U},
    {160U, 56576U, 2525U},
    {16U, 13U, 48U},
    {2080U, 56640U, 336U},
    {3520U, 2308U, 1616U},
    {1371U, 4U, 7U},
    {2176U, 32768U, 2304U},
    {1360U, 2048U, 144U},
    {1280U, 8736U, 1911U},
    {544U, 128U, 2048U},
    {1360U, 8704U, 119U},
    {34U, 34952U, 8U},
    {816U, 8719U, 32U},
    {1370U, 8708U, 87U},
    {1536U, 11552U, 544U},
    {1062U, 2056U, 2304U},
    {1728U, 11520U, 1568U},
    {12U, 20480U, 4U},
    {1334U, 2056U, 144U},
    {2186U, 39172U, 80U},
    {12U, 2816U, 2U},
    {2560U, 11584U, 1024U}
};

static void block_matmul_schoolbook(int n, int m, int p, const Mat512 *A, const Mat512 *B, Mat512 *C) {
    for (int i = 0; i < n * p; i++) mat512_zero(&C[i]);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < m; k++)
            for (int j = 0; j < p; j++)
                mat512_mul_xor(&C[i * p + j], &A[i * m + k], &B[k * p + j]);
}

static void block_matmul_axiom(int n, int m, int p, int R, const uint32_t T[][3],
                               const Mat512 *A, const Mat512 *B, Mat512 *C) {
    for (int i = 0; i < n * p; i++) mat512_zero(&C[i]);
    static Mat512 lhs, rhs, prod;
    int da = n * m, db = m * p, dc = n * p;
    for (int r = 0; r < R; r++) {
        uint32_t u = T[r][0], v = T[r][1], w = T[r][2];
        mat512_zero(&lhs);
        for (int i = 0; i < da; i++) if ((u >> i) & 1U) mat512_xor_into(&lhs, &A[i]);
        mat512_zero(&rhs);
        for (int j = 0; j < db; j++) if ((v >> j) & 1U) mat512_xor_into(&rhs, &B[j]);
        mat512_zero(&prod);
        mat512_mul_xor(&prod, &lhs, &rhs);
        for (int k = 0; k < dc; k++) if ((w >> k) & 1U) mat512_xor_into(&C[k], &prod);
    }
}

static Mat512 g_A[16], g_B[16], g_Cref[16], g_Cax[16];

static void run_case(const char *label, int n, int m, int p, int R, const uint32_t T[][3], int reps) {
    block_matmul_schoolbook(n, m, p, g_A, g_B, g_Cref);
    block_matmul_axiom(n, m, p, R, T, g_A, g_B, g_Cax);
    int errs = (memcmp(g_Cref, g_Cax, (size_t)(n * p) * sizeof(Mat512)) != 0);
    if (errs) { printf("  [FAIL] %s bit mismatch!\n", label); exit(1); }

    uint64_t b_ref = ~0ULL, b_ax = ~0ULL;
    for (int r = 0; r < 3; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < reps; k++) { block_matmul_schoolbook(n, m, p, g_A, g_B, g_Cref); __asm__ volatile("" : : "r"(g_Cref) : "memory"); }
        uint64_t dt = rdtscp_now() - t0; if (dt < b_ref) b_ref = dt;
    }
    for (int r = 0; r < 3; r++) {
        uint64_t t0 = rdtscp_now();
        for (int k = 0; k < reps; k++) { block_matmul_axiom(n, m, p, R, T, g_A, g_B, g_Cax); __asm__ volatile("" : : "r"(g_Cax) : "memory"); }
        uint64_t dt = rdtscp_now() - t0; if (dt < b_ax) b_ax = dt;
    }
    double cr = (double)b_ref / reps, ca = (double)b_ax / reps;
    int R0 = n * m * p;
    printf("  %-18s (%4dx%4dx%4d b) | Schoolbook (%2d muls): %9.0f cyc | AXIOM (%2d muls): %9.0f cyc | %.2fx (theo %.2fx)\n",
           label, n*512, m*512, p*512, R0, cr, R, ca, cr / ca, (double)R0 / (double)R);
}

int main(void) {
    set_low_priority();
    uint64_t rng = 0xA1FA7E0507123456ULL;
    for (int b = 0; b < 16; b++) {
        uint64_t *pA = (uint64_t *)g_A[b].r, *pB = (uint64_t *)g_B[b].r;
        for (int i = 0; i < 512 * 8; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; pA[i] = rng;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; pB[i] = rng;
        }
    }
    printf("=================================================================================================================\n");
    printf("  AXIOM-FORGE FRONTIER B: FLIP-GRAPH DISCOVERED BILINEAR MATMUL ON 512x512-BIT AVX2 BLOCKS (100%% BIT-EXACT!)\n");
    printf("=================================================================================================================\n");
    run_case("1. MatMul <2,2,2>", 2, 2, 2,  7, T_MM222, 10);
    run_case("2. MatMul <2,3,3>", 2, 3, 3, 15, T_MM233,  6);
    run_case("3. MatMul <3,3,3>", 3, 3, 3, 23, T_MM333,  5);
    run_case("4. MatMul <2,4,4>", 2, 4, 4, 26, T_MM244,  4);
    run_case("5. MatMul <3,3,4>", 3, 3, 4, 29, T_MM334,  4);
    run_case("6. MatMul <3,4,4>", 3, 4, 4, 40, T_MM344,  3);
    printf("=================================================================================================================\n");
    return 0;
}
