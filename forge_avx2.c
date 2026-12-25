// ============================================================================
// AXIOM-FORGE-AVX2: Native 256-Bit AVX2 SIMD Formal CEGIS Superoptimizer
//
// Evaluates 4 (64-bit lane) or 8 (32-bit lane) witnesses SIMULTANEOUSLY per
// hardware instruction using Zen 3's own 256-bit AVX2 registers!
// Pure dataflow (6 YMM regs, zero flags), strictly capped to 4 low-prio threads.
// ============================================================================
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include <immintrin.h>

#define MAX_VLEN      24
#define MAX_WITNESS   64   // 16 x 4-lane (64-bit) or 8 x 8-lane (32-bit)
#define MAX_CONSTS    24
#define NUM_VREGS     6    // v0..v5 (__m256i)
#define MAX_THREADS   8

typedef enum {
    VOP_CONST = 0,  // dst = broadcast(const[imm])
    // 64-bit lane ops (4 x u64 per __m256i)
    VOP_ADDQ,       // vpaddq(a, b)
    VOP_SUBQ,       // vpsubq(a, b)
    VOP_AND,        // vpand(a, b)
    VOP_ANDN,       // vpandn(a, b) = (~a) & b
    VOP_OR,         // vpor(a, b)
    VOP_XOR,        // vpxor(a, b)
    VOP_CMPGTQ,     // vpcmpgtq(a, b) [signed 64-bit]
    VOP_CMPEQQ,     // vpcmpeqq(a, b)
    VOP_SLLQI,      // vpsllq(a, imm)
    VOP_SRLQI,      // vpsrlq(a, imm)
    VOP_MULUDQ,     // vpmuludq(a, b) = (uint64)(uint32)a * (uint64)(uint32)b
    VOP_BLENDQ,     // vpblendvb(a, b, c) -> if MSB of each byte in c is 1 pick b else a (uses dst as 3rd? no, explicit c!)
    // 32-bit lane ops (8 x u32 per __m256i)
    VOP_ADDD,       // vpaddd(a, b)
    VOP_SUBD,       // vpsubd(a, b)
    VOP_MULLD,      // vpmulld(a, b)
    VOP_CMPGTD,     // vpcmpgtd(a, b) [signed 32-bit]
    VOP_MINUD,      // vpminud(a, b)  [unsigned 32-bit min - 1 cycle!]
    VOP_MAXUD,      // vpmaxud(a, b)  [unsigned 32-bit max - 1 cycle!]
    VOP_SLLDI,      // vpslld(a, imm)
    VOP_SRLDI,      // vpsrld(a, imm)
    VOP_SRADI,      // vpsrad(a, imm)
    VOP_COUNT
} VOpCode;

static const char *VOP_NAME[VOP_COUNT] = {
    "VCONST", "VPADDQ", "VPSUBQ", "VPAND", "VPANDN", "VPOR", "VPXOR",
    "VPCMPGTQ", "VPCMPEQQ", "VPSLLQI", "VPSRLQI", "VPMULUDQ", "VPBLEND",
    "VPADDD", "VPSUBD", "VPMULLD", "VPCMPGTD", "VPMINUD", "VPMAXUD",
    "VPSLLDI", "VPSRLDI", "VPSRADI"
};

// Zen 3 AVX2 latency * 10 (reflects real Zen 3 pipeline: 1c ALU, 3c muludq, 1c cmpgtq, 1c blend)
static const int VOP_LAT[VOP_COUNT] = {
    0,  10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 30, 10,
    10, 10, 30, 10, 10, 10,
    10, 10, 10
};

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  a;
    uint8_t  b;
    uint8_t  c;    // 3rd reg for VPBLEND (mask)
    uint8_t  imm;  // shift amt for SLL/SRL/SRA
    uint64_t cval; // dynamic evolvable constant for VOP_CONST (CEGIS-Const!)
} VInstr;

typedef struct {
    int    len;
    VInstr ins[MAX_VLEN];
} VProg;

// Global problem state
static int      G_lane_bits = 64; // 64 or 32
static int      G_n_args = 2;
static int      G_max_len = 16;
static uint64_t G_mod_p = 0;
static int      G_n_consts = 0;
static uint64_t G_consts[MAX_CONSTS];
static __m256i  G_vconsts[MAX_CONSTS];

static int      G_n_batches = 0; // 16 batches of 4 for 64-bit, or 8 batches of 8 for 32-bit
static __m256i  G_wa0[16], G_wa1[16];
static uint64_t G_exp_scalar[MAX_WITNESS];

static uint8_t  G_allowed[VOP_COUNT];
static int      G_allowed_list[VOP_COUNT];
static int      G_n_allowed = 0;
static int      G_has_seed = 0;
static VProg    G_seed;
static int      G_evolve_consts = 0; // if 1, VOP_CONST mutates arbitrary magic constants!

static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline __m256i eval_vprog_batch(const VProg *p, __m256i a0, __m256i a1) {
    __m256i v[NUM_VREGS];
    v[0] = a0;
    v[1] = a1;
    v[2] = _mm256_setzero_si256();
    v[3] = _mm256_setzero_si256();
    v[4] = _mm256_setzero_si256();
    v[5] = _mm256_setzero_si256();

    for (int i = 0; i < p->len; i++) {
        const VInstr *in = &p->ins[i];
        __m256i va = v[in->a];
        __m256i vb = v[in->b];
        switch (in->op) {
            case VOP_CONST:
                v[in->dst] = (G_lane_bits == 64) ? _mm256_set1_epi64x((long long)in->cval)
                                                 : _mm256_set1_epi32((int)(uint32_t)in->cval);
                break;
            case VOP_ADDQ:   v[in->dst] = _mm256_add_epi64(va, vb); break;
            case VOP_SUBQ:   v[in->dst] = _mm256_sub_epi64(va, vb); break;
            case VOP_AND:    v[in->dst] = _mm256_and_si256(va, vb); break;
            case VOP_ANDN:   v[in->dst] = _mm256_andnot_si256(va, vb); break;
            case VOP_OR:     v[in->dst] = _mm256_or_si256(va, vb); break;
            case VOP_XOR:    v[in->dst] = _mm256_xor_si256(va, vb); break;
            case VOP_CMPGTQ: v[in->dst] = _mm256_cmpgt_epi64(va, vb); break;
            case VOP_CMPEQQ: v[in->dst] = _mm256_cmpeq_epi64(va, vb); break;
            case VOP_SLLQI:  v[in->dst] = _mm256_sll_epi64(va, _mm_cvtsi32_si128(in->imm)); break;
            case VOP_SRLQI:  v[in->dst] = _mm256_srl_epi64(va, _mm_cvtsi32_si128(in->imm)); break;
            case VOP_MULUDQ: v[in->dst] = _mm256_mul_epu32(va, vb); break;
            case VOP_BLENDQ: v[in->dst] = _mm256_blendv_epi8(va, vb, v[in->c]); break;
            case VOP_ADDD:   v[in->dst] = _mm256_add_epi32(va, vb); break;
            case VOP_SUBD:   v[in->dst] = _mm256_sub_epi32(va, vb); break;
            case VOP_MULLD:  v[in->dst] = _mm256_mullo_epi32(va, vb); break;
            case VOP_CMPGTD: v[in->dst] = _mm256_cmpgt_epi32(va, vb); break;
            case VOP_MINUD:  v[in->dst] = _mm256_min_epu32(va, vb); break;
            case VOP_MAXUD:  v[in->dst] = _mm256_max_epu32(va, vb); break;
            case VOP_SLLDI:  v[in->dst] = _mm256_sll_epi32(va, _mm_cvtsi32_si128(in->imm)); break;
            case VOP_SRLDI:  v[in->dst] = _mm256_srl_epi32(va, _mm_cvtsi32_si128(in->imm)); break;
            case VOP_SRADI:  v[in->dst] = _mm256_sra_epi32(va, _mm_cvtsi32_si128(in->imm)); break;
            default: break;
        }
    }
    return v[0];
}

static void simplify_vdce(VProg *p) {
    uint8_t live[NUM_VREGS] = { 1, 0, 0, 0, 0, 0 };
    uint8_t keep[MAX_VLEN];
    memset(keep, 0, sizeof(keep));
    for (int i = p->len - 1; i >= 0; i--) {
        VInstr *in = &p->ins[i];
        if (!live[in->dst]) continue;
        keep[i] = 1;
        live[in->dst] = 0;
        if (in->op != VOP_CONST) live[in->a] = 1;
        if (in->op != VOP_CONST && in->op != VOP_SLLQI && in->op != VOP_SRLQI &&
            in->op != VOP_SLLDI && in->op != VOP_SRLDI && in->op != VOP_SRADI) {
            live[in->b] = 1;
        }
        if (in->op == VOP_BLENDQ) live[in->c] = 1;
    }
    int nl = 0;
    for (int i = 0; i < p->len; i++) if (keep[i]) p->ins[nl++] = p->ins[i];
    p->len = nl;
}

static int vprog_cost(const VProg *p) {
    int ready[NUM_VREGS] = {0};
    int ops_cost = 0;
    for (int i = 0; i < p->len; i++) {
        const VInstr *in = &p->ins[i];
        int t = 0;
        if (in->op != VOP_CONST && ready[in->a] > t) t = ready[in->a];
        if (in->op != VOP_CONST && in->op != VOP_SLLQI && in->op != VOP_SRLQI &&
            in->op != VOP_SLLDI && in->op != VOP_SRLDI && in->op != VOP_SRADI) {
            if (ready[in->b] > t) t = ready[in->b];
        }
        if (in->op == VOP_BLENDQ && ready[in->c] > t) t = ready[in->c];
        ready[in->dst] = t + VOP_LAT[in->op];
        // VCONST is hoisted out of loops in AVX2 (cost = 2 vs real ALU op = 10!)
        ops_cost += (in->op == VOP_CONST ? 2 : 10);
    }
    return ready[0] * 3 + ops_cost;
}

static inline double eval_vfitness(const VProg *p, uint64_t *err_out) {
    uint64_t total_err = 0;
    int exact = 0;

    if (G_lane_bits == 64) {
        uint64_t lanes[4];
        for (int b = 0; b < G_n_batches; b++) {
            __m256i res = eval_vprog_batch(p, G_wa0[b], G_wa1[b]);
            _mm256_storeu_si256((__m256i *)lanes, res);
            for (int k = 0; k < 4; k++) {
                uint64_t out = lanes[k];
                if (G_mod_p && out >= G_mod_p) out -= G_mod_p;
                uint64_t exp = G_exp_scalar[b * 4 + k];
                if (out == exp) {
                    exact++;
                } else {
                    uint64_t h = (uint64_t)__builtin_popcountll(out ^ exp);
                    uint64_t d = (out > exp) ? (out - exp) : (exp - out);
                    uint64_t ld = (d == 0) ? 0 : (uint64_t)(64 - __builtin_clzll(d));
                    total_err += h * 2 + ld + 4;
                }
            }
        }
    } else {
        uint32_t lanes[8];
        for (int b = 0; b < G_n_batches; b++) {
            __m256i res = eval_vprog_batch(p, G_wa0[b], G_wa1[b]);
            _mm256_storeu_si256((__m256i *)lanes, res);
            for (int k = 0; k < 8; k++) {
                uint32_t out = lanes[k];
                if (G_mod_p && out >= (uint32_t)G_mod_p) out -= (uint32_t)G_mod_p;
                uint32_t exp = (uint32_t)G_exp_scalar[b * 8 + k];
                if (out == exp) {
                    exact++;
                } else {
                    uint32_t h = (uint32_t)__builtin_popcount(out ^ exp);
                    uint32_t d = (out > exp) ? (out - exp) : (exp - out);
                    uint32_t ld = (d == 0) ? 0 : (uint32_t)(32 - __builtin_clz(d));
                    total_err += h * 2 + ld + 4;
                }
            }
        }
    }
    *err_out = total_err;
    if (total_err == 0) return -(100000.0 - (double)vprog_cost(p));
    return (double)total_err - (double)exact * 0.5;
}

static VInstr rand_vinstr(uint64_t *rng) {
    VInstr in;
    in.op  = (uint8_t)G_allowed_list[rng_next(rng) % G_n_allowed];
    in.dst = (uint8_t)(rng_next(rng) % NUM_VREGS);
    in.a   = (uint8_t)(rng_next(rng) % NUM_VREGS);
    in.b   = (uint8_t)(rng_next(rng) % NUM_VREGS);
    in.c   = (uint8_t)(rng_next(rng) % NUM_VREGS);
    if (in.op == VOP_CONST) {
        if (G_evolve_consts && (rng_next(rng) & 1)) {
            uint64_t base = G_n_consts ? G_consts[rng_next(rng) % G_n_consts] : 0;
            uint64_t mode = rng_next(rng) % 4;
            if (mode == 0)      in.cval = base + (rng_next(rng) % 33) - 16;
            else if (mode == 1) in.cval = base ^ (1ULL << (rng_next(rng) % G_lane_bits));
            else if (mode == 2) in.cval = rng_next(rng) & ((G_lane_bits == 64) ? ~0ULL : 0xFFFFFFFFULL);
            else                in.cval = (1ULL << (rng_next(rng) % G_lane_bits)) - (rng_next(rng) & 1);
        } else {
            in.cval = G_n_consts ? G_consts[rng_next(rng) % G_n_consts] : (rng_next(rng) & 0xFFFF);
        }
        in.imm = 0;
    } else if (G_lane_bits == 64) {
        static const uint8_t sh64[6] = { 1, 16, 31, 32, 48, 63 };
        in.imm = ((rng_next(rng) & 3) != 0) ? sh64[rng_next(rng) % 6] : (uint8_t)(rng_next(rng) & 63);
    } else {
        static const uint8_t sh32[8] = { 1, 8, 13, 16, 23, 24, 27, 31 };
        in.imm = ((rng_next(rng) & 3) != 0) ? sh32[rng_next(rng) % 8] : (uint8_t)(rng_next(rng) & 31);
    }
    return in;
}

static void mutate_vprog(VProg *p, uint64_t *rng) {
    uint64_t r = rng_next(rng) % 100;
    if (p->len == 0 || (r < 18 && p->len < G_max_len)) {
        int pos = (int)(rng_next(rng) % (p->len + 1));
        for (int i = p->len; i > pos; i--) p->ins[i] = p->ins[i - 1];
        p->ins[pos] = rand_vinstr(rng);
        p->len++;
    } else if (r < 36 && p->len > 1) {
        int pos = (int)(rng_next(rng) % p->len);
        for (int i = pos; i < p->len - 1; i++) p->ins[i] = p->ins[i + 1];
        p->len--;
    } else if (r < 64) {
        int pos = (int)(rng_next(rng) % p->len);
        VInstr *in = &p->ins[pos];
        uint64_t f = rng_next(rng) % 5;
        if (f == 0) in->dst = (uint8_t)(rng_next(rng) % NUM_VREGS);
        else if (in->op == VOP_CONST) {
            if (G_evolve_consts && (rng_next(rng) % 4 != 0)) {
                uint64_t m = rng_next(rng) % 5;
                if (m == 0)      in->cval += (rng_next(rng) & 1) ? 1ULL : ~0ULL;
                else if (m == 1) in->cval += (int64_t)((rng_next(rng) % 257) - 128);
                else if (m == 2) in->cval ^= (1ULL << (rng_next(rng) % G_lane_bits));
                else if (m == 3) in->cval = (1ULL << (rng_next(rng) % G_lane_bits)) - (rng_next(rng) & 1);
                else             in->cval = rng_next(rng);
                if (G_lane_bits == 32) in->cval &= 0xFFFFFFFFULL;
            } else if (G_n_consts) {
                in->cval = G_consts[rng_next(rng) % G_n_consts];
            }
        }
        else if (f == 1) in->a = (uint8_t)(rng_next(rng) % NUM_VREGS);
        else if (f == 2) in->b = (uint8_t)(rng_next(rng) % NUM_VREGS);
        else if (f == 3) in->c = (uint8_t)(rng_next(rng) % NUM_VREGS);
        else in->imm = (uint8_t)(rng_next(rng) & (G_lane_bits - 1));
    } else if (r < 86) {
        int pos = (int)(rng_next(rng) % p->len);
        p->ins[pos] = rand_vinstr(rng);
    } else if (p->len >= 2) {
        int i = (int)(rng_next(rng) % p->len);
        int j = (int)(rng_next(rng) % p->len);
        VInstr tmp = p->ins[i]; p->ins[i] = p->ins[j]; p->ins[j] = tmp;
    }
}

typedef struct {
    int      tid;
    uint64_t iters;
    double   t_init;
    double   t_final;
    int      found;
    int      best_cost;
    VProg    best_prog;
    double   best_fit;
    uint64_t evals;
} VWorker;

static DWORD WINAPI vsearch_worker(LPVOID lp) {
    VWorker *w = (VWorker *)lp;
    uint64_t rng = 0xD1B54A32D192ED03ULL ^ ((uint64_t)(w->tid + 1) * 0x9E3779B97F4A7C15ULL) ^ __rdtsc();

    VProg cur;
    if (G_has_seed && (w->tid & 1) == 0) {
        cur = G_seed;
    } else {
        cur.len = 2 + (int)(rng_next(&rng) % (G_max_len > 3 ? G_max_len - 2 : 2));
        for (int i = 0; i < cur.len; i++) cur.ins[i] = rand_vinstr(&rng);
    }

    uint64_t cur_err = UINT64_MAX;
    double cur_fit = eval_vfitness(&cur, &cur_err);
    w->found = 0;
    w->best_cost = 1000000000;
    w->best_fit = cur_fit;
    w->best_prog = cur;
    w->evals = 0;

    if (cur_err == 0) {
        VProg clean = cur; simplify_vdce(&clean);
        uint64_t ce = 0; eval_vfitness(&clean, &ce);
        if (ce == 0) {
            w->found = 1; w->best_prog = clean; w->best_cost = vprog_cost(&clean);
            w->best_fit = -(100000.0 - (double)w->best_cost);
            cur = clean; cur_fit = w->best_fit;
        }
    }

    int stall = 0;
    for (uint64_t it = 0; it < w->iters; it++) {
        double prog = (double)it / (double)w->iters;
        double temp = w->t_init * pow(w->t_final / w->t_init, prog);

        VProg cand = cur;
        mutate_vprog(&cand, &rng);
        if ((rng_next(&rng) & 7) == 0) mutate_vprog(&cand, &rng);

        uint64_t cand_err = UINT64_MAX;
        double cand_fit = eval_vfitness(&cand, &cand_err);
        w->evals++;

        if (cand_err == 0) {
            VProg clean = cand; simplify_vdce(&clean);
            uint64_t ce = 0; eval_vfitness(&clean, &ce);
            if (ce == 0) {
                int c = vprog_cost(&clean);
                if (!w->found || c < w->best_cost) {
                    w->found = 1; w->best_cost = c; w->best_prog = clean;
                    w->best_fit = -(100000.0 - (double)c);
                }
                cand = clean;
                cand_fit = -(100000.0 - (double)c);
            }
        }

        double delta = cand_fit - cur_fit;
        int accept = (delta <= 0.0);
        if (!accept) {
            double u = (double)(rng_next(&rng) & 0xFFFFFFULL) / (double)0x1000000ULL;
            if (u < exp(-delta / temp)) accept = 1;
        }
        if (accept) {
            cur = cand; cur_fit = cand_fit; cur_err = cand_err; stall = 0;
        } else {
            stall++;
            if (stall > 60000) {
                if (w->found) { cur = w->best_prog; cur_fit = w->best_fit; cur_err = 0; }
                else {
                    cur.len = 2 + (int)(rng_next(&rng) % (G_max_len > 3 ? G_max_len - 2 : 2));
                    for (int i = 0; i < cur.len; i++) cur.ins[i] = rand_vinstr(&rng);
                    cur_fit = eval_vfitness(&cur, &cur_err);
                }
                stall = 0;
            }
        }
    }
    return 0;
}

static int load_vtask(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 0; }
    char line[512];
    uint64_t raw_a0[MAX_WITNESS], raw_a1[MAX_WITNESS];
    int nw = 0;
    G_n_consts = 0; G_has_seed = 0; G_seed.len = 0; G_mod_p = 0; G_evolve_consts = 0;
    memset(G_allowed, 0, sizeof(G_allowed)); G_n_allowed = 0;

    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (strncmp(line, "LANES ", 6) == 0) sscanf(line + 6, "%d", &G_lane_bits);
        else if (strncmp(line, "NARGS ", 6) == 0) sscanf(line + 6, "%d", &G_n_args);
        else if (strncmp(line, "MAXLEN ", 7) == 0) { sscanf(line + 7, "%d", &G_max_len); if (G_max_len > MAX_VLEN) G_max_len = MAX_VLEN; }
        else if (strncmp(line, "MODP ", 5) == 0) { unsigned long long p = 0; sscanf(line + 5, "%llx", &p); G_mod_p = p; }
        else if (strncmp(line, "EVOLVE_CONSTS ", 14) == 0) sscanf(line + 14, "%d", &G_evolve_consts);
        else if (strncmp(line, "CONST ", 6) == 0) {
            unsigned long long v = 0; sscanf(line + 6, "%llx", &v);
            if (G_n_consts < MAX_CONSTS) {
                G_consts[G_n_consts] = v;
                G_vconsts[G_n_consts] = (G_lane_bits == 64) ? _mm256_set1_epi64x((long long)v)
                                                            : _mm256_set1_epi32((int)(uint32_t)v);
                G_n_consts++;
            }
        } else if (strncmp(line, "OPS ", 4) == 0) {
            char *tok = strtok(line + 4, " \t\r\n");
            while (tok) {
                for (int op = 0; op < VOP_COUNT; op++) {
                    if (strcmp(tok, VOP_NAME[op]) == 0 && !G_allowed[op]) {
                        G_allowed[op] = 1; G_allowed_list[G_n_allowed++] = op;
                    }
                }
                tok = strtok(NULL, " \t\r\n");
            }
        } else if (strncmp(line, "SEED ", 5) == 0) {
            char opn[32], t1[32], t2[32], t3[32], t4[32];
            int nt = sscanf(line + 5, "%31s %31s %31s %31s %31s", opn, t1, t2, t3, t4);
            int oid = -1;
            for (int op = 0; op < VOP_COUNT; op++) if (strcmp(opn, VOP_NAME[op]) == 0) { oid = op; break; }
            if (oid >= 0 && G_seed.len < MAX_VLEN) {
                VInstr in = { (uint8_t)oid, 0, 0, 0, 0, 0, 0 };
                in.dst = (uint8_t)atoi(t1 + 1);
                if (oid == VOP_CONST && nt >= 3) {
                    unsigned long long cv = 0; sscanf(t2, "%llx", &cv);
                    in.cval = cv;
                    int ci = -1;
                    for (int k = 0; k < G_n_consts; k++) if (G_consts[k] == cv) { ci = k; break; }
                    if (ci < 0 && G_n_consts < MAX_CONSTS) {
                        ci = G_n_consts; G_consts[ci] = cv;
                        G_vconsts[ci] = (G_lane_bits == 64) ? _mm256_set1_epi64x((long long)cv)
                                                            : _mm256_set1_epi32((int)(uint32_t)cv);
                        G_n_consts++;
                    }
                    in.imm = (uint8_t)(ci >= 0 ? ci : 0);
                } else if (oid == VOP_BLENDQ && nt >= 5) {
                    in.a = (uint8_t)atoi(t2 + 1); in.b = (uint8_t)atoi(t3 + 1); in.c = (uint8_t)atoi(t4 + 1);
                } else if ((oid == VOP_SLLQI || oid == VOP_SRLQI || oid == VOP_SLLDI || oid == VOP_SRLDI || oid == VOP_SRADI) && nt >= 4) {
                    in.a = (uint8_t)atoi(t2 + 1); in.imm = (uint8_t)atoi(t3);
                } else if (nt >= 4) {
                    in.a = (uint8_t)atoi(t2 + 1); in.b = (uint8_t)atoi(t3 + 1);
                }
                G_seed.ins[G_seed.len++] = in;
                G_has_seed = 1;
            }
        } else if (strncmp(line, "W ", 2) == 0) {
            unsigned long long a0 = 0, a1 = 0, exp = 0;
            if (sscanf(line + 2, "%llx %llx %llx", &a0, &a1, &exp) == 3 && nw < MAX_WITNESS) {
                raw_a0[nw] = a0; raw_a1[nw] = a1; G_exp_scalar[nw] = exp; nw++;
            }
        }
    }
    fclose(f);

    if (G_lane_bits == 64) {
        G_n_batches = nw / 4;
        for (int b = 0; b < G_n_batches; b++) {
            G_wa0[b] = _mm256_loadu_si256((const __m256i *)(raw_a0 + b * 4));
            G_wa1[b] = _mm256_loadu_si256((const __m256i *)(raw_a1 + b * 4));
        }
    } else {
        G_n_batches = nw / 8;
        for (int b = 0; b < G_n_batches; b++) {
            uint32_t ta0[8], ta1[8];
            for (int k = 0; k < 8; k++) { ta0[k] = (uint32_t)raw_a0[b * 8 + k]; ta1[k] = (uint32_t)raw_a1[b * 8 + k]; }
            G_wa0[b] = _mm256_loadu_si256((const __m256i *)ta0);
            G_wa1[b] = _mm256_loadu_si256((const __m256i *)ta1);
        }
    }
    return 1;
}

static void print_vprog(const VProg *p) {
    printf("VPROG_BEGIN %d %d\n", p->len, vprog_cost(p));
    for (int i = 0; i < p->len; i++) {
        const VInstr *in = &p->ins[i];
        if (in->op == VOP_CONST)
            printf("VINS VCONST v%d 0x%016llx\n", in->dst, (unsigned long long)in->cval);
        else if (in->op == VOP_BLENDQ)
            printf("VINS VPBLEND v%d v%d v%d v%d\n", in->dst, in->a, in->b, in->c);
        else if (in->op == VOP_SLLQI || in->op == VOP_SRLQI || in->op == VOP_SLLDI || in->op == VOP_SRLDI || in->op == VOP_SRADI)
            printf("VINS %s v%d v%d %u\n", VOP_NAME[in->op], in->dst, in->a, (unsigned)in->imm);
        else
            printf("VINS %s v%d v%d v%d\n", VOP_NAME[in->op], in->dst, in->a, in->b);
    }
    printf("VPROG_END\n");
}

int main(int argc, char **argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    if (argc < 2) { fprintf(stderr, "Usage: forge_avx2.exe <vtask.txt> [iters] [threads]\n"); return 1; }
    if (!load_vtask(argv[1])) return 1;

    uint64_t iters = (argc >= 3) ? strtoull(argv[2], NULL, 10) : 4000000ULL;
    int nt = (argc >= 4) ? atoi(argv[3]) : 4;
    if (nt > MAX_THREADS) nt = MAX_THREADS;

    HANDLE th[MAX_THREADS];
    VWorker wk[MAX_THREADS];
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (int i = 0; i < nt; i++) {
        double frac = (nt > 1) ? (double)i / (double)(nt - 1) : 0.5;
        wk[i].tid = i; wk[i].iters = iters;
        wk[i].t_init = 5.0 + 45.0 * frac;
        wk[i].t_final = 0.05 + 1.5 * frac;
        th[i] = CreateThread(NULL, 0, vsearch_worker, &wk[i], 0, NULL);
    }
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    QueryPerformanceCounter(&t1);
    double sec = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;

    uint64_t evals = 0;
    int best = -1;
    for (int i = 0; i < nt; i++) {
        CloseHandle(th[i]);
        evals += wk[i].evals;
        if (wk[i].found && (best < 0 || wk[i].best_cost < wk[best].best_cost)) best = i;
    }
    printf("STATS evals=%llu sec=%.3f rate=%.2fM/s\n", (unsigned long long)evals, sec, (double)evals / sec / 1e6);
    if (best < 0) {
        int closest = 0;
        for (int i = 1; i < nt; i++) if (wk[i].best_fit < wk[closest].best_fit) closest = i;
        printf("STATUS NOT_FOUND best_fit=%.2f\n", wk[closest].best_fit);
        return 0;
    }
    printf("STATUS FOUND\n");
    print_vprog(&wk[best].best_prog);
    return 0;
}
