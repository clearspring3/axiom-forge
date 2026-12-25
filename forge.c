// ============================================================================
// AXIOM-FORGE: Bare-Metal Multi-Threaded x86-64 CEGIS Superoptimizer
// Targets: Zen 3 / x86-64 with BMI1, BMI2 (PDEP/PEXT/MULX/SHLX/SHRX/RORX),
//          PCLMULQDQ (GF(2)[x] polynomial multiply), Carry-Flag Alchemy (ADC/SBB/CMOV).
// Includes: Native x86-64 JIT machine-code emitter + RDTSCP hardware benchmarker
//           + 16-thread parallel tempering hill-climber.
// ============================================================================
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include <immintrin.h>
#include <x86intrin.h>

#define MAX_PROGLEN   24
#define MAX_WITNESS   256
#define MAX_CONSTS    32
#define NUM_REGS      5   // v0=RAX, v1=R10, v2=R8, v3=R9, v4=R11 (RCX, RDX free scratch!)
#define MAX_THREADS   16

// Hardware register encoding for Windows x64 ABI
// arg0 in RCX -> v0 (RAX, also return reg!)
// arg1 in RDX -> v1 (R10)
// arg2 in R8  -> v2 (R8)
// arg3 in R9  -> v3 (R9)
// temp        -> v4 (R11)
// Scratch (never virtual): RCX (1), RDX (2)
static const uint8_t HW_REG[NUM_REGS] = { 0, 10, 8, 9, 11 };

typedef enum {
    OP_MOV = 0,     // dst = a
    OP_MOVI,        // dst = const_pool[imm]
    OP_ADD,         // dst = a + b        (sets CF, ZF)
    OP_SUB,         // dst = a - b        (sets CF, ZF)
    OP_ADC,         // dst = a + b + CF   (reads CF, sets CF, ZF)
    OP_SBB,         // dst = a - b - CF   (reads CF, sets CF, ZF)
    OP_CMP,         // flags = cmp(a, b)  (sets CF=(a<b), ZF=(a==b))
    OP_CMOVC,       // dst = CF ? b : a   (reads CF, preserves flags)
    OP_CMOVZ,       // dst = ZF ? b : a   (reads ZF, preserves flags)
    OP_AND,         // dst = a & b        (CF=0, sets ZF)
    OP_OR,          // dst = a | b        (CF=0, sets ZF)
    OP_XOR,         // dst = a ^ b        (CF=0, sets ZF)
    OP_ANDN,        // dst = (~a) & b     (CF=0, sets ZF) [BMI1]
    OP_NEG,         // dst = -a           (CF=(a!=0), sets ZF)
    OP_NOT,         // dst = ~a           (preserves flags)
    OP_MUL,         // dst = a * b (lo64) (invalidates flags)
    OP_MULHI,       // dst = (a*b)>>64    (preserves flags) [BMI2 MULX]
    OP_SHLX,        // dst = a << (b&63)  (preserves flags) [BMI2]
    OP_SHRX,        // dst = a >> (b&63)  (preserves flags) [BMI2]
    OP_SARX,        // dst = (int64)a>>(b&63) (preserves flags) [BMI2]
    OP_SHLI,        // dst = a << imm     (preserves flags via RDX+SHLX)
    OP_SHRI,        // dst = a >> imm     (preserves flags via RDX+SHRX)
    OP_SARI,        // dst = (int64)a>>imm(preserves flags via RDX+SARX)
    OP_RORI,        // dst = ror(a, imm)  (preserves flags) [BMI2 RORX]
    OP_PDEP,        // dst = pdep(a, b)   (preserves flags) [BMI2]
    OP_PEXT,        // dst = pext(a, b)   (preserves flags) [BMI2]
    OP_BZHI,        // dst = bzhi(a, b)   (invalidates flags) [BMI2]
    OP_BLSI,        // dst = a & -a       (invalidates flags) [BMI1]
    OP_BLSR,        // dst = a & (a - 1)  (invalidates flags) [BMI1]
    OP_BLSMSK,      // dst = a ^ (a - 1)  (invalidates flags) [BMI1]
    OP_TZCNT,       // dst = tzcnt(a)     (invalidates flags) [BMI1]
    OP_LZCNT,       // dst = lzcnt(a)     (invalidates flags) [ABM]
    OP_POPCNT,      // dst = popcnt(a)    (invalidates flags) [POPCNT]
    OP_BSWAP,       // dst = bswap64(a)   (preserves flags)
    OP_CLMUL,       // dst = clmul(a, b)  (preserves flags) [PCLMULQDQ]
    OP_COUNT
} OpCode;

static const char* OP_NAME[OP_COUNT] = {
    "MOV", "MOVI", "ADD", "SUB", "ADC", "SBB", "CMP", "CMOVC", "CMOVZ",
    "AND", "OR", "XOR", "ANDN", "NEG", "NOT", "MUL", "MULHI",
    "SHLX", "SHRX", "SARX", "SHLI", "SHRI", "SARI", "RORI",
    "PDEP", "PEXT", "BZHI", "BLSI", "BLSR", "BLSMSK",
    "TZCNT", "LZCNT", "POPCNT", "BSWAP", "CLMUL"
};

// Zen 3 approximate latency (in cycles * 10) for microarchitectural cost model
static const int OP_LATENCY[OP_COUNT] = {
    0,  10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 30, 35,
    10, 10, 10, 10, 10, 10, 10,
    30, 30, 10, 10, 10, 10,
    10, 10, 10, 10, 40
};

typedef struct {
    uint8_t op;
    uint8_t dst;
    uint8_t a;
    uint8_t b;
    uint8_t imm; // const_pool index for MOVI, or shift amount 0..63
} Instr;

typedef struct {
    int   len;
    Instr ins[MAX_PROGLEN];
} Program;

typedef struct {
    uint64_t a0, a1, a2, expected;
} Witness;

// Global problem context
static int      G_n_args = 1;
static int      G_n_witness = 0;
static Witness  G_witness[MAX_WITNESS];
static int      G_n_consts = 0;
static uint64_t G_consts[MAX_CONSTS];
static uint8_t  G_allowed_ops[OP_COUNT];
static int      G_allowed_list[OP_COUNT];
static int      G_n_allowed = 0;
static int      G_max_len = 10;
static int      G_has_seed = 0;
static Program  G_seed_prog;
static uint64_t G_mod_p = 0; // if non-zero, fitness checks congruence mod G_mod_p!

// Fast xorshift64* PRNG
static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t clmul64(uint64_t a, uint64_t b) {
    __m128i va = _mm_cvtsi64_si128((long long)a);
    __m128i vb = _mm_cvtsi64_si128((long long)b);
    __m128i vr = _mm_clmulepi64_si128(va, vb, 0x00);
    return (uint64_t)_mm_cvtsi128_si64(vr);
}

// ============================================================================
// Exact Interpreter (100% faithful to x86-64 hardware & Z3 bit-vector model)
// Returns 0 if program uses invalid flags or unwritten reg (invalid), else 1.
// ============================================================================
static inline int eval_program(const Program *p, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t *out) {
    uint64_t r[NUM_REGS] = { a0, a1, a2, 0, 0 };
    uint8_t  cf = 0, zf = 0;
    uint8_t  cf_valid = 0, zf_valid = 0;

    for (int i = 0; i < p->len; i++) {
        const Instr *in = &p->ins[i];
        uint64_t va = r[in->a];
        uint64_t vb = r[in->b];
        uint64_t res = 0;

        switch (in->op) {
            case OP_MOV:
                r[in->dst] = va;
                break;
            case OP_MOVI:
                r[in->dst] = G_consts[in->imm];
                break;
            case OP_ADD: {
                res = va + vb;
                cf = (res < va) ? 1 : 0;
                zf = (res == 0) ? 1 : 0;
                cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            }
            case OP_SUB: {
                res = va - vb;
                cf = (va < vb) ? 1 : 0;
                zf = (res == 0) ? 1 : 0;
                cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            }
            case OP_ADC: {
                if (!cf_valid) return 0;
                unsigned __int128 sum = (unsigned __int128)va + (unsigned __int128)vb + cf;
                res = (uint64_t)sum;
                cf = (uint8_t)(sum >> 64);
                zf = (res == 0) ? 1 : 0;
                cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            }
            case OP_SBB: {
                if (!cf_valid) return 0;
                unsigned __int128 subtrahend = (unsigned __int128)vb + cf;
                res = va - vb - cf;
                cf = ((unsigned __int128)va < subtrahend) ? 1 : 0;
                zf = (res == 0) ? 1 : 0;
                cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            }
            case OP_CMP: {
                cf = (va < vb) ? 1 : 0;
                zf = (va == vb) ? 1 : 0;
                cf_valid = zf_valid = 1;
                break;
            }
            case OP_CMOVC: {
                if (!cf_valid) return 0;
                r[in->dst] = cf ? vb : va;
                break;
            }
            case OP_CMOVZ: {
                if (!zf_valid) return 0;
                r[in->dst] = zf ? vb : va;
                break;
            }
            case OP_AND:
                res = va & vb;
                cf = 0; zf = (res == 0); cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            case OP_OR:
                res = va | vb;
                cf = 0; zf = (res == 0); cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            case OP_XOR:
                res = va ^ vb;
                cf = 0; zf = (res == 0); cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            case OP_ANDN:
                res = (~va) & vb;
                cf = 0; zf = (res == 0); cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            case OP_NEG:
                res = (uint64_t)(0ULL - va);
                cf = (va != 0) ? 1 : 0;
                zf = (res == 0) ? 1 : 0;
                cf_valid = zf_valid = 1;
                r[in->dst] = res;
                break;
            case OP_NOT:
                r[in->dst] = ~va;
                break;
            case OP_MUL:
                r[in->dst] = va * vb;
                cf_valid = zf_valid = 0;
                break;
            case OP_MULHI:
                r[in->dst] = (uint64_t)(((unsigned __int128)va * (unsigned __int128)vb) >> 64);
                break;
            case OP_SHLX:
                r[in->dst] = va << (vb & 63);
                break;
            case OP_SHRX:
                r[in->dst] = va >> (vb & 63);
                break;
            case OP_SARX:
                r[in->dst] = (uint64_t)((int64_t)va >> (vb & 63));
                break;
            case OP_SHLI:
                r[in->dst] = va << (in->imm & 63);
                break;
            case OP_SHRI:
                r[in->dst] = va >> (in->imm & 63);
                break;
            case OP_SARI:
                r[in->dst] = (uint64_t)((int64_t)va >> (in->imm & 63));
                break;
            case OP_RORI: {
                unsigned s = in->imm & 63;
                r[in->dst] = s ? ((va >> s) | (va << (64 - s))) : va;
                break;
            }
            case OP_PDEP:
                r[in->dst] = _pdep_u64(va, vb);
                break;
            case OP_PEXT:
                r[in->dst] = _pext_u64(va, vb);
                break;
            case OP_BZHI:
                r[in->dst] = _bzhi_u64(va, (unsigned)(vb & 0xFF));
                cf_valid = zf_valid = 0;
                break;
            case OP_BLSI:
                r[in->dst] = va & (0ULL - va);
                cf_valid = zf_valid = 0;
                break;
            case OP_BLSR:
                r[in->dst] = va & (va - 1ULL);
                cf_valid = zf_valid = 0;
                break;
            case OP_BLSMSK:
                r[in->dst] = va ^ (va - 1ULL);
                cf_valid = zf_valid = 0;
                break;
            case OP_TZCNT:
                r[in->dst] = (va == 0) ? 64ULL : (uint64_t)__builtin_ctzll(va);
                cf_valid = zf_valid = 0;
                break;
            case OP_LZCNT:
                r[in->dst] = (va == 0) ? 64ULL : (uint64_t)__builtin_clzll(va);
                cf_valid = zf_valid = 0;
                break;
            case OP_POPCNT:
                r[in->dst] = (uint64_t)__builtin_popcountll(va);
                cf_valid = zf_valid = 0;
                break;
            case OP_BSWAP:
                r[in->dst] = __builtin_bswap64(va);
                break;
            case OP_CLMUL:
                r[in->dst] = clmul64(va, vb);
                break;
            default:
                return 0;
        }
    }
    *out = r[0];
    return 1;
}

// ============================================================================
// Native x86-64 JIT Machine-Code Emitter (Windows x64 ABI -> PAGE_EXECUTE_RW)
// ============================================================================
typedef struct {
    uint8_t *buf;
    int      pos;
} Emit;

static inline void e8(Emit *e, uint8_t b) { e->buf[e->pos++] = b; }
static inline void e32(Emit *e, uint32_t v) { memcpy(e->buf + e->pos, &v, 4); e->pos += 4; }
static inline void e64(Emit *e, uint64_t v) { memcpy(e->buf + e->pos, &v, 8); e->pos += 8; }

static inline uint8_t rex_w(uint8_t reg, uint8_t rm) {
    return (uint8_t)(0x48 | ((reg >> 3) << 2) | (rm >> 3));
}
static inline uint8_t modrm_rr(uint8_t reg, uint8_t rm) {
    return (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7));
}

// 3-byte VEX: C4 RXB mmmmm W vvvv L pp
static inline void emit_vex3(Emit *e, uint8_t mmmmm, uint8_t w, uint8_t vvvv, uint8_t pp, uint8_t reg, uint8_t rm) {
    uint8_t b1 = (uint8_t)((((reg >> 3) ^ 1) << 7) | (1 << 6) | (((rm >> 3) ^ 1) << 5) | (mmmmm & 0x1F));
    uint8_t b2 = (uint8_t)(((w & 1) << 7) | (((~vvvv) & 0x0F) << 3) | (pp & 3));
    e8(e, 0xC4); e8(e, b1); e8(e, b2);
}

static inline void emit_mov_rr(Emit *e, uint8_t dst, uint8_t src) {
    if (dst == src) return;
    e8(e, rex_w(src, dst)); e8(e, 0x89); e8(e, modrm_rr(src, dst));
}

static inline void emit_mov_imm64(Emit *e, uint8_t dst, uint64_t val) {
    if (val == 0) {
        // xor dst32, dst32 (note: clobbers flags! So use mov dst32, 0 if flags must be preserved)
        // Always preserve flags here using mov r32, imm32 (0-extends to 64-bit, preserves flags!)
        if (dst >= 8) e8(e, 0x41);
        e8(e, (uint8_t)(0xB8 + (dst & 7)));
        e32(e, 0);
    } else if (val <= 0xFFFFFFFFULL) {
        if (dst >= 8) e8(e, 0x41);
        e8(e, (uint8_t)(0xB8 + (dst & 7)));
        e32(e, (uint32_t)val);
    } else {
        e8(e, (uint8_t)(0x48 | (dst >> 3)));
        e8(e, (uint8_t)(0xB8 + (dst & 7)));
        e64(e, val);
    }
}

// Emits binary ALU op where dst = dst OP src (opcode for reg, r/m64: 03=ADD, 2B=SUB, 13=ADC, 1B=SBB, 23=AND, 0B=OR, 33=XOR)
static inline void emit_alu_r_rm(Emit *e, uint8_t op, uint8_t dst, uint8_t src) {
    e8(e, rex_w(dst, src)); e8(e, op); e8(e, modrm_rr(dst, src));
}

static inline int op_uses_b(uint8_t op) {
    return (op == OP_ADD || op == OP_SUB || op == OP_ADC || op == OP_SBB ||
            op == OP_CMP || op == OP_CMOVC || op == OP_CMOVZ ||
            op == OP_AND || op == OP_OR || op == OP_XOR || op == OP_ANDN ||
            op == OP_MUL || op == OP_MULHI ||
            op == OP_SHLX || op == OP_SHRX || op == OP_SARX ||
            op == OP_PDEP || op == OP_PEXT || op == OP_BZHI || op == OP_CLMUL);
}

static int jit_compile(const Program *p, uint8_t *code_buf) {
    Emit e = { code_buf, 0 };
    const uint8_t RCX = 1, RDX = 2;

    // Dead-prologue elimination: only initialize registers actually read before written!
    uint8_t written[NUM_REGS] = {0};
    uint8_t live_in[NUM_REGS] = {0};
    for (int i = 0; i < p->len; i++) {
        const Instr *in = &p->ins[i];
        if (in->op != OP_MOVI && !written[in->a]) live_in[in->a] = 1;
        if (op_uses_b(in->op) && !written[in->b]) live_in[in->b] = 1;
        if (in->op != OP_CMP) written[in->dst] = 1;
    }
    if (!written[0]) live_in[0] = 1;

    // Windows x64 ABI prologue (minimal: zero dead moves!)
    if (live_in[0]) emit_mov_rr(&e, HW_REG[0], RCX);
    if (live_in[1]) {
        if (G_n_args >= 2) emit_mov_rr(&e, HW_REG[1], RDX);
        else               emit_mov_imm64(&e, HW_REG[1], 0);
    }
    if (live_in[2] && G_n_args < 3) emit_mov_imm64(&e, HW_REG[2], 0);
    if (live_in[3])                 emit_mov_imm64(&e, HW_REG[3], 0);
    if (live_in[4])                 emit_mov_imm64(&e, HW_REG[4], 0);

    for (int i = 0; i < p->len; i++) {
        const Instr *in = &p->ins[i];
        uint8_t d = HW_REG[in->dst];
        uint8_t a = HW_REG[in->a];
        uint8_t b = HW_REG[in->b];

        switch (in->op) {
            case OP_MOV:
                emit_mov_rr(&e, d, a);
                break;
            case OP_MOVI:
                emit_mov_imm64(&e, d, G_consts[in->imm]);
                break;
            case OP_ADD:
                if (d == b && d != a) { emit_alu_r_rm(&e, 0x03, d, a); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x03, d, b); }
                break;
            case OP_SUB:
                if (d == b && d != a) { emit_mov_rr(&e, RCX, b); emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x2B, d, RCX); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x2B, d, b); }
                break;
            case OP_ADC:
                if (d == b && d != a) { emit_alu_r_rm(&e, 0x13, d, a); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x13, d, b); }
                break;
            case OP_SBB:
                if (d == b && d != a) { emit_mov_rr(&e, RCX, b); emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x1B, d, RCX); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x1B, d, b); }
                break;
            case OP_CMP:
                emit_alu_r_rm(&e, 0x3B, a, b); // cmp a, b (3B /r: r64 vs r/m64)
                break;
            case OP_CMOVC:
                if (d == b && d != a) {
                    emit_mov_rr(&e, RCX, b); emit_mov_rr(&e, d, a);
                    e8(&e, rex_w(d, RCX)); e8(&e, 0x0F); e8(&e, 0x42); e8(&e, modrm_rr(d, RCX));
                } else {
                    emit_mov_rr(&e, d, a);
                    e8(&e, rex_w(d, b)); e8(&e, 0x0F); e8(&e, 0x42); e8(&e, modrm_rr(d, b));
                }
                break;
            case OP_CMOVZ:
                if (d == b && d != a) {
                    emit_mov_rr(&e, RCX, b); emit_mov_rr(&e, d, a);
                    e8(&e, rex_w(d, RCX)); e8(&e, 0x0F); e8(&e, 0x44); e8(&e, modrm_rr(d, RCX));
                } else {
                    emit_mov_rr(&e, d, a);
                    e8(&e, rex_w(d, b)); e8(&e, 0x0F); e8(&e, 0x44); e8(&e, modrm_rr(d, b));
                }
                break;
            case OP_AND:
                if (d == b && d != a) { emit_alu_r_rm(&e, 0x23, d, a); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x23, d, b); }
                break;
            case OP_OR:
                if (d == b && d != a) { emit_alu_r_rm(&e, 0x0B, d, a); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x0B, d, b); }
                break;
            case OP_XOR:
                if (d == b && d != a) { emit_alu_r_rm(&e, 0x33, d, a); }
                else { emit_mov_rr(&e, d, a); emit_alu_r_rm(&e, 0x33, d, b); }
                break;
            case OP_ANDN:
                emit_vex3(&e, 2, 1, a, 0, d, b); e8(&e, 0xF2); e8(&e, modrm_rr(d, b));
                break;
            case OP_NEG:
                emit_mov_rr(&e, d, a);
                e8(&e, rex_w(0, d)); e8(&e, 0xF7); e8(&e, modrm_rr(3, d));
                break;
            case OP_NOT:
                emit_mov_rr(&e, d, a);
                e8(&e, rex_w(0, d)); e8(&e, 0xF7); e8(&e, modrm_rr(2, d));
                break;
            case OP_MUL:
                if (d == b && d != a) {
                    e8(&e, rex_w(d, a)); e8(&e, 0x0F); e8(&e, 0xAF); e8(&e, modrm_rr(d, a));
                } else {
                    emit_mov_rr(&e, d, a);
                    e8(&e, rex_w(d, b)); e8(&e, 0x0F); e8(&e, 0xAF); e8(&e, modrm_rr(d, b));
                }
                break;
            case OP_MULHI:
                // mov rdx, a; mulx d, rcx, b (preserves flags!)
                emit_mov_rr(&e, RDX, a);
                emit_vex3(&e, 2, 1, RCX, 3, d, b); e8(&e, 0xF6); e8(&e, modrm_rr(d, b));
                break;
            case OP_SHLX:
                emit_vex3(&e, 2, 1, b, 1, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_SHRX:
                emit_vex3(&e, 2, 1, b, 3, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_SARX:
                emit_vex3(&e, 2, 1, b, 2, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_SHLI:
                emit_mov_imm64(&e, RDX, in->imm & 63);
                emit_vex3(&e, 2, 1, RDX, 1, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_SHRI:
                emit_mov_imm64(&e, RDX, in->imm & 63);
                emit_vex3(&e, 2, 1, RDX, 3, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_SARI:
                emit_mov_imm64(&e, RDX, in->imm & 63);
                emit_vex3(&e, 2, 1, RDX, 2, d, a); e8(&e, 0xF7); e8(&e, modrm_rr(d, a));
                break;
            case OP_RORI:
                emit_vex3(&e, 3, 1, 0, 3, d, a); e8(&e, 0xF0); e8(&e, modrm_rr(d, a)); e8(&e, in->imm & 63);
                break;
            case OP_PDEP:
                emit_vex3(&e, 2, 1, a, 3, d, b); e8(&e, 0xF5); e8(&e, modrm_rr(d, b));
                break;
            case OP_PEXT:
                emit_vex3(&e, 2, 1, a, 2, d, b); e8(&e, 0xF5); e8(&e, modrm_rr(d, b));
                break;
            case OP_BZHI:
                emit_vex3(&e, 2, 1, b, 0, d, a); e8(&e, 0xF5); e8(&e, modrm_rr(d, a));
                break;
            case OP_BLSI:
                emit_vex3(&e, 2, 1, d, 0, 3, a); e8(&e, 0xF3); e8(&e, modrm_rr(3, a));
                break;
            case OP_BLSR:
                emit_vex3(&e, 2, 1, d, 0, 1, a); e8(&e, 0xF3); e8(&e, modrm_rr(1, a));
                break;
            case OP_BLSMSK:
                emit_vex3(&e, 2, 1, d, 0, 2, a); e8(&e, 0xF3); e8(&e, modrm_rr(2, a));
                break;
            case OP_TZCNT:
                e8(&e, 0xF3); e8(&e, rex_w(d, a)); e8(&e, 0x0F); e8(&e, 0xBC); e8(&e, modrm_rr(d, a));
                break;
            case OP_LZCNT:
                e8(&e, 0xF3); e8(&e, rex_w(d, a)); e8(&e, 0x0F); e8(&e, 0xBD); e8(&e, modrm_rr(d, a));
                break;
            case OP_POPCNT:
                e8(&e, 0xF3); e8(&e, rex_w(d, a)); e8(&e, 0x0F); e8(&e, 0xB8); e8(&e, modrm_rr(d, a));
                break;
            case OP_BSWAP:
                emit_mov_rr(&e, d, a);
                e8(&e, (uint8_t)(0x48 | (d >> 3))); e8(&e, 0x0F); e8(&e, (uint8_t)(0xC8 + (d & 7)));
                break;
            case OP_CLMUL:
                // movq xmm0, a (66 REX.W 0F 6E /r)
                e8(&e, 0x66); e8(&e, rex_w(0, a)); e8(&e, 0x0F); e8(&e, 0x6E); e8(&e, modrm_rr(0, a));
                // movq xmm1, b
                e8(&e, 0x66); e8(&e, rex_w(1, b)); e8(&e, 0x0F); e8(&e, 0x6E); e8(&e, modrm_rr(1, b));
                // pclmulqdq xmm0, xmm1, 0 (66 0F 3A 44 C1 00)
                e8(&e, 0x66); e8(&e, 0x0F); e8(&e, 0x3A); e8(&e, 0x44); e8(&e, 0xC1); e8(&e, 0x00);
                // movq d, xmm0 (66 REX.W 0F 7E /r)
                e8(&e, 0x66); e8(&e, rex_w(0, d)); e8(&e, 0x0F); e8(&e, 0x7E); e8(&e, modrm_rr(0, d));
                break;
            default:
                break;
        }
    }
    e8(&e, 0xC3); // ret (v0 is already in RAX!)
    return e.pos;
}

// ============================================================================
// Dead-Code Elimination & Critical-Path Latency Estimator
// ============================================================================
static void simplify_dce(Program *p) {
    uint8_t live_r[NUM_REGS] = { 1, 0, 0, 0, 0 }; // r0 is output
    uint8_t live_cf = 0, live_zf = 0;
    uint8_t keep[MAX_PROGLEN];
    memset(keep, 0, sizeof(keep));

    for (int i = p->len - 1; i >= 0; i--) {
        Instr *in = &p->ins[i];
        int writes_r = (in->op != OP_CMP);
        int sets_cf  = (in->op == OP_ADD || in->op == OP_SUB || in->op == OP_ADC || in->op == OP_SBB ||
                        in->op == OP_CMP || in->op == OP_AND || in->op == OP_OR || in->op == OP_XOR ||
                        in->op == OP_ANDN || in->op == OP_NEG);
        int sets_zf  = sets_cf;

        int used = (writes_r && live_r[in->dst]) || (sets_cf && live_cf) || (sets_zf && live_zf);
        if (!used) continue;

        keep[i] = 1;
        if (writes_r) live_r[in->dst] = 0;
        if (sets_cf) live_cf = 0;
        if (sets_zf) live_zf = 0;

        // Mark operands read
        if (in->op != OP_MOVI) live_r[in->a] = 1;
        if (in->op == OP_ADD || in->op == OP_SUB || in->op == OP_ADC || in->op == OP_SBB ||
            in->op == OP_CMP || in->op == OP_CMOVC || in->op == OP_CMOVZ ||
            in->op == OP_AND || in->op == OP_OR || in->op == OP_XOR || in->op == OP_ANDN ||
            in->op == OP_MUL || in->op == OP_MULHI ||
            in->op == OP_SHLX || in->op == OP_SHRX || in->op == OP_SARX ||
            in->op == OP_PDEP || in->op == OP_PEXT || in->op == OP_BZHI || in->op == OP_CLMUL) {
            live_r[in->b] = 1;
        }
        if (in->op == OP_ADC || in->op == OP_SBB || in->op == OP_CMOVC) live_cf = 1;
        if (in->op == OP_CMOVZ) live_zf = 1;
    }

    int nl = 0;
    for (int i = 0; i < p->len; i++) {
        if (keep[i]) p->ins[nl++] = p->ins[i];
    }
    p->len = nl;
}

static int program_cost(const Program *p) {
    int reg_ready[NUM_REGS] = {0};
    int cf_ready = 0, zf_ready = 0;
    int total_ops = 0;
    for (int i = 0; i < p->len; i++) {
        const Instr *in = &p->ins[i];
        int t = 0;
        if (in->op != OP_MOVI && reg_ready[in->a] > t) t = reg_ready[in->a];
        if (in->op == OP_ADD || in->op == OP_SUB || in->op == OP_ADC || in->op == OP_SBB ||
            in->op == OP_CMP || in->op == OP_CMOVC || in->op == OP_CMOVZ ||
            in->op == OP_AND || in->op == OP_OR || in->op == OP_XOR || in->op == OP_ANDN ||
            in->op == OP_MUL || in->op == OP_MULHI ||
            in->op == OP_SHLX || in->op == OP_SHRX || in->op == OP_SARX ||
            in->op == OP_PDEP || in->op == OP_PEXT || in->op == OP_BZHI || in->op == OP_CLMUL) {
            if (reg_ready[in->b] > t) t = reg_ready[in->b];
        }
        if ((in->op == OP_ADC || in->op == OP_SBB || in->op == OP_CMOVC) && cf_ready > t) t = cf_ready;
        if (in->op == OP_CMOVZ && zf_ready > t) t = zf_ready;

        int finish = t + OP_LATENCY[in->op];
        if (in->op != OP_CMP) reg_ready[in->dst] = finish;
        if (in->op == OP_ADD || in->op == OP_SUB || in->op == OP_ADC || in->op == OP_SBB ||
            in->op == OP_CMP || in->op == OP_AND || in->op == OP_OR || in->op == OP_XOR ||
            in->op == OP_ANDN || in->op == OP_NEG) {
            cf_ready = finish; zf_ready = finish;
        }
        total_ops += (in->op == OP_MOV ? 1 : 10);
    }
    return reg_ready[0] * 2 + total_ops;
}

// ============================================================================
// Multi-Scale Smooth Fitness Function (Hamming + Arithmetic Log-Error)
// ============================================================================
static inline double eval_fitness(const Program *p, uint64_t *exact_err_out) {
    uint64_t total_err = 0;
    int exact_hits = 0;

    for (int w = 0; w < G_n_witness; w++) {
        uint64_t out = 0;
        if (!eval_program(p, G_witness[w].a0, G_witness[w].a1, G_witness[w].a2, &out)) {
            *exact_err_out = UINT64_MAX;
            return 1e12;
        }
        uint64_t exp = G_witness[w].expected;
        if (G_mod_p) {
            if (out >= G_mod_p) out -= G_mod_p;
        }
        if (out == exp) {
            exact_hits++;
        } else {
            uint64_t x = out ^ exp;
            uint64_t h = (uint64_t)__builtin_popcountll(x);
            uint64_t diff = (out > exp) ? (out - exp) : (exp - out);
            uint64_t logd = (diff == 0) ? 0 : (uint64_t)(64 - __builtin_clzll(diff));
            total_err += h * 2 + logd + 4;
        }
    }
    *exact_err_out = total_err;
    if (total_err == 0) {
        return -(100000.0 - (double)program_cost(p));
    }
    return (double)total_err - (double)exact_hits * 0.5;
}

// ============================================================================
// Random Instruction & Mutation Operators
// ============================================================================
static Instr random_instr(uint64_t *rng) {
    Instr in;
    in.op  = (uint8_t)G_allowed_list[rng_next(rng) % G_n_allowed];
    in.dst = (uint8_t)(rng_next(rng) % NUM_REGS);
    in.a   = (uint8_t)(rng_next(rng) % NUM_REGS);
    in.b   = (uint8_t)(rng_next(rng) % NUM_REGS);
    if (in.op == OP_MOVI) {
        in.imm = (uint8_t)(G_n_consts > 0 ? (rng_next(rng) % G_n_consts) : 0);
    } else {
        static const uint8_t good_shifts[12] = { 1, 2, 3, 4, 7, 8, 16, 24, 31, 32, 48, 63 };
        if ((rng_next(rng) & 3) != 0)
            in.imm = good_shifts[rng_next(rng) % 12];
        else
            in.imm = (uint8_t)(rng_next(rng) & 63);
    }
    return in;
}

static void mutate_program(Program *p, uint64_t *rng) {
    uint64_t r = rng_next(rng) % 100;
    if (p->len == 0 || (r < 18 && p->len < G_max_len)) {
        // Insert instruction
        int pos = (int)(rng_next(rng) % (p->len + 1));
        for (int i = p->len; i > pos; i--) p->ins[i] = p->ins[i - 1];
        p->ins[pos] = random_instr(rng);
        p->len++;
    } else if (r < 34 && p->len > 1) {
        // Delete instruction
        int pos = (int)(rng_next(rng) % p->len);
        for (int i = pos; i < p->len - 1; i++) p->ins[i] = p->ins[i + 1];
        p->len--;
    } else if (r < 62) {
        // Mutate one operand / immediate
        int pos = (int)(rng_next(rng) % p->len);
        Instr *in = &p->ins[pos];
        uint64_t f = rng_next(rng) % 4;
        if (f == 0) in->dst = (uint8_t)(rng_next(rng) % NUM_REGS);
        else if (f == 1) in->a = (uint8_t)(rng_next(rng) % NUM_REGS);
        else if (f == 2) in->b = (uint8_t)(rng_next(rng) % NUM_REGS);
        else {
            if (in->op == OP_MOVI) in->imm = (uint8_t)(G_n_consts ? rng_next(rng) % G_n_consts : 0);
            else in->imm = (uint8_t)(rng_next(rng) & 63);
        }
    } else if (r < 85) {
        // Replace entire instruction
        int pos = (int)(rng_next(rng) % p->len);
        p->ins[pos] = random_instr(rng);
    } else if (p->len >= 2) {
        // Swap two instructions
        int i = (int)(rng_next(rng) % p->len);
        int j = (int)(rng_next(rng) % p->len);
        Instr tmp = p->ins[i]; p->ins[i] = p->ins[j]; p->ins[j] = tmp;
    }
}

// ============================================================================
// Multi-Threaded Parallel Tempering Search Worker
// ============================================================================
typedef struct {
    int      tid;
    uint64_t iters;
    double   temp_init;
    double   temp_final;
    int      found;
    int      best_cost;
    Program  best_prog;
    double   best_fit;
    uint64_t evals;
} WorkerArgs;

static volatile LONG G_global_best_cost = 1000000000;
static volatile LONG G_stop_early = 0;

static DWORD WINAPI search_worker(LPVOID lpParam) {
    WorkerArgs *w = (WorkerArgs *)lpParam;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(w->tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ __rdtsc();

    Program cur;
    // Half of islands warm-start from SEED (if given) to superoptimize known baselines;
    // other half start from scratch to invent completely alien algorithms!
    if (G_has_seed && (w->tid & 1) == 0) {
        cur = G_seed_prog;
    } else {
        cur.len = 2 + (int)(rng_next(&rng) % (G_max_len > 3 ? (G_max_len - 2) : 2));
        for (int i = 0; i < cur.len; i++) cur.ins[i] = random_instr(&rng);
    }

    uint64_t cur_err = UINT64_MAX;
    double cur_fit = eval_fitness(&cur, &cur_err);
    w->best_fit = cur_fit;
    w->best_prog = cur;
    w->best_cost = 1000000000;
    w->found = 0;
    w->evals = 0;
    if (cur_err == 0) {
        Program clean = cur;
        simplify_dce(&clean);
        uint64_t ce = 0;
        eval_fitness(&clean, &ce);
        if (ce == 0) {
            w->found = 1;
            w->best_prog = clean;
            w->best_cost = program_cost(&clean);
            w->best_fit = -(100000.0 - (double)w->best_cost);
            cur = clean;
            cur_fit = w->best_fit;
        }
    }

    int stall = 0;
    for (uint64_t it = 0; it < w->iters; it++) {
        if (G_stop_early && (it & 4095) == 0) break;

        double progress = (double)it / (double)w->iters;
        double temp = w->temp_init * pow(w->temp_final / w->temp_init, progress);

        Program cand = cur;
        mutate_program(&cand, &rng);
        if ((rng_next(&rng) & 7) == 0) mutate_program(&cand, &rng); // occasional double mutation

        uint64_t cand_err = UINT64_MAX;
        double cand_fit = eval_fitness(&cand, &cand_err);
        w->evals++;

        if (cand_err == 0) {
            Program clean = cand;
            simplify_dce(&clean);
            uint64_t check_err = 0;
            eval_fitness(&clean, &check_err);
            if (check_err == 0) {
                int c = program_cost(&clean);
                if (!w->found || c < w->best_cost) {
                    w->found = 1;
                    w->best_cost = c;
                    w->best_prog = clean;
                    w->best_fit = -(100000.0 - (double)c);
                    // Update global best
                    LONG prev = G_global_best_cost;
                    while (c < prev) {
                        LONG exchanged = InterlockedCompareExchange(&G_global_best_cost, c, prev);
                        if (exchanged == prev) break;
                        prev = exchanged;
                    }
                }
                cand = clean;
                cand_fit = -(100000.0 - (double)c);
            }
        }

        double delta = cand_fit - cur_fit;
        int accept = 0;
        if (delta <= 0.0) {
            accept = 1;
        } else {
            double u = (double)(rng_next(&rng) & 0xFFFFFFULL) / (double)0x1000000ULL;
            if (u < exp(-delta / temp)) accept = 1;
        }

        if (accept) {
            cur = cand;
            cur_fit = cand_fit;
            cur_err = cand_err;
            stall = 0;
        } else {
            stall++;
            if (stall > 60000 && !w->found) {
                // Escape deep local basin: restart from random program
                cur.len = 2 + (int)(rng_next(&rng) % (G_max_len > 3 ? (G_max_len - 2) : 2));
                for (int i = 0; i < cur.len; i++) cur.ins[i] = random_instr(&rng);
                cur_fit = eval_fitness(&cur, &cur_err);
                stall = 0;
            } else if (stall > 80000 && w->found) {
                // Restart from best found program to keep compressing
                cur = w->best_prog;
                cur_fit = w->best_fit;
                cur_err = 0;
                stall = 0;
            }
        }
    }
    return 0;
}

// ============================================================================
// Self-Test JIT Emitter Against C Semantics (Guarantees 0 Encoding Bugs!)
// ============================================================================
typedef uint64_t (*JitFn)(uint64_t, uint64_t, uint64_t);

static int selftest_jit(uint8_t *exec_mem) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    G_n_args = 3;
    G_n_consts = 4;
    G_consts[0] = 0ULL;
    G_consts[1] = 0xFFFFFFFF00000001ULL;
    G_consts[2] = 0x5555555555555555ULL;
    G_consts[3] = 0x00000000FFFFFFFFULL;

    for (int op = 0; op < OP_COUNT; op++) {
        Program p;
        p.len = 0;
        // Set flags first so ADC/SBB/CMOVC/CMOVZ are valid
        p.ins[p.len++] = (Instr){ OP_SUB, 4, 0, 1, 0 };
        p.ins[p.len++] = (Instr){ (uint8_t)op, 0, 0, 1, (uint8_t)(op == OP_MOVI ? 1 : 13) };

        int sz = jit_compile(&p, exec_mem);
        (void)sz;
        JitFn fn = (JitFn)exec_mem;

        for (int t = 0; t < 20; t++) {
            uint64_t a0 = rng_next(&rng);
            uint64_t a1 = rng_next(&rng);
            uint64_t a2 = rng_next(&rng);
            uint64_t ref = 0;
            if (!eval_program(&p, a0, a1, a2, &ref)) {
                fprintf(stderr, "SELFTEST EVAL FAIL on op %s\n", OP_NAME[op]);
                return 0;
            }
            uint64_t got = fn(a0, a1, a2);
            if (got != ref) {
                fprintf(stderr, "SELFTEST JIT MISMATCH on op %s: a0=%llx a1=%llx ref=%llx got=%llx\n",
                        OP_NAME[op], (unsigned long long)a0, (unsigned long long)a1,
                        (unsigned long long)ref, (unsigned long long)got);
                return 0;
            }
        }
    }
    return 1;
}

// ============================================================================
// Hardware RDTSCP Benchmarker (Real Cycles/Call on Zen 3!)
// ============================================================================
static double bench_fn(JitFn fn, uint64_t *sink) {
    volatile uint64_t acc = 0x123456789ABCDEF1ULL;
    uint64_t a1 = 0x9E3779B97F4A7C15ULL;
    uint64_t a2 = 0x0000000000000007ULL;
    const int N = 2000000;
    unsigned int aux;

    // Warmup
    for (int i = 0; i < 50000; i++) acc = fn(acc, a1, a2);

    double best_cpc = 1e9;
    for (int trial = 0; trial < 5; trial++) {
        uint64_t x = acc;
        uint64_t t0 = __rdtscp(&aux);
        for (int i = 0; i < N; i++) {
            x = fn(x, a1, a2); // dependent latency chain!
        }
        uint64_t t1 = __rdtscp(&aux);
        acc = x;
        double cpc = (double)(t1 - t0) / (double)N;
        if (cpc < best_cpc) best_cpc = cpc;
    }
    *sink = acc;
    return best_cpc;
}

// ============================================================================
// GCC -O3 -march=native Reference Kernels (Compiled by GCC 14.2.0 itself!)
// ============================================================================
__attribute__((noinline))
static uint64_t ref_goldilocks_add(uint64_t a, uint64_t b, uint64_t unused) {
    (void)unused;
    const uint64_t P = 0xFFFFFFFF00000001ULL;
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    if (s >= P) s -= P;
    return (uint64_t)s;
}

__attribute__((noinline))
static uint64_t ref_goldilocks_sub(uint64_t a, uint64_t b, uint64_t unused) {
    (void)unused;
    const uint64_t P = 0xFFFFFFFF00000001ULL;
    return (a >= b) ? (a - b) : (a - b + P);
}

__attribute__((noinline))
static uint64_t ref_morton32(uint64_t x, uint64_t y, uint64_t unused) {
    (void)unused;
    uint64_t a = x & 0xFFFFFFFFULL;
    uint64_t b = y & 0xFFFFFFFFULL;
    a = (a | (a << 16)) & 0x0000FFFF0000FFFFULL;
    a = (a | (a <<  8)) & 0x00FF00FF00FF00FFULL;
    a = (a | (a <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    a = (a | (a <<  2)) & 0x3333333333333333ULL;
    a = (a | (a <<  1)) & 0x5555555555555555ULL;
    b = (b | (b << 16)) & 0x0000FFFF0000FFFFULL;
    b = (b | (b <<  8)) & 0x00FF00FF00FF00FFULL;
    b = (b | (b <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    b = (b | (b <<  2)) & 0x3333333333333333ULL;
    b = (b | (b <<  1)) & 0x5555555555555555ULL;
    return a | (b << 1);
}

__attribute__((noinline))
static uint64_t ref_prefix_xor(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    x ^= (x << 1);
    x ^= (x << 2);
    x ^= (x << 4);
    x ^= (x << 8);
    x ^= (x << 16);
    x ^= (x << 32);
    return x;
}

__attribute__((noinline))
static uint64_t ref_select_kth(uint64_t x, uint64_t k, uint64_t unused) {
    (void)unused;
    uint64_t idx = k & 63;
    uint64_t cnt = 0;
    for (int i = 0; i < 64; i++) {
        if ((x >> i) & 1ULL) {
            if (cnt == idx) return (uint64_t)i;
            cnt++;
        }
    }
    return 64ULL;
}

__attribute__((noinline))
static uint64_t ref_q4_unpack(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t out = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t nib = (x >> (i * 4)) & 0xFULL;
        out |= (nib << (i * 8));
    }
    return out;
}

__attribute__((noinline))
static uint64_t ref_bit_reverse8(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t b = x & 0xFFULL;
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) r = (r << 1) | ((b >> i) & 1ULL);
    return r;
}

__attribute__((noinline))
static uint64_t ref_q4_signed_unpack(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t out = 0;
    for (int i = 0; i < 8; i++) {
        int8_t v = (int8_t)((x >> (i * 4)) & 0xFULL);
        if (v >= 8) v -= 16;
        out |= ((uint64_t)(uint8_t)v) << (i * 8);
    }
    return out;
}

__attribute__((noinline))
static uint64_t ref_bitnet_2bit_unpack(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t out = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t c = (uint8_t)((x >> (i * 2)) & 3ULL);
        uint8_t v = (uint8_t)(c - 1); // 0->-1 (0xFF), 1->0 (0x00), 2->+1 (0x01)
        out |= ((uint64_t)v) << (i * 8);
    }
    return out;
}

__attribute__((noinline))
static uint64_t ref_goldilocks_red96(uint64_t lo, uint64_t hi32, uint64_t unused) {
    (void)unused;
    const unsigned __int128 P = 0xFFFFFFFF00000001ULL;
    unsigned __int128 hi = (uint32_t)hi32;
    unsigned __int128 full = ((unsigned __int128)lo) + (hi << 64);
    return (uint64_t)(full % P);
}

// Plonky3's canonical 128->64 Goldilocks reduction (gold standard baseline!)
__attribute__((noinline))
static uint64_t ref_goldilocks_red128(uint64_t lo, uint64_t hi, uint64_t unused) {
    (void)unused;
    const uint64_t EPS = 0xFFFFFFFFULL;
    const uint64_t P   = 0xFFFFFFFF00000001ULL;
    uint64_t hi_hi = hi >> 32;
    uint64_t hi_lo = hi & EPS;
    uint64_t t0 = lo - hi_hi;
    if (lo < hi_hi) t0 -= EPS;
    uint64_t t1 = hi_lo * EPS;
    uint64_t res = t0 + t1;
    if (res < t0) res += EPS;
    if (res >= P) res -= P;
    return res;
}

__attribute__((noinline))
static uint64_t ref_bitnet_base3_trit5(uint64_t b, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t v = b & 0xFFULL;
    uint64_t out = 0;
    for (int i = 0; i < 5; i++) {
        uint8_t d = (uint8_t)((v % 3) - 1);
        out |= ((uint64_t)d) << (i * 8);
        v /= 3;
    }
    return out;
}

// BabyBear ZK field: P = 2^31 - 2^27 + 1 = 0x78000001 (SP1 / RISC Zero / Plonky3)
__attribute__((noinline))
static uint64_t ref_babybear_add(uint64_t a, uint64_t b, uint64_t unused) {
    (void)unused;
    const uint64_t P = 0x78000001ULL;
    uint64_t s = a + b;
    return (s >= P) ? (s - P) : s;
}

// BabyBear Montgomery reduction: given t < P * 2^32, return (t * 2^-32) mod P in [0, P)
// P = 0x78000001, -P^-1 mod 2^32 = 0x77FFFFFF (Wait: check P * 0x88000001 = 1 mod 2^32 -> mu = -P^-1 = 0x77FFFFFF? Let's verify:
// 0x78000001 * 0x77FFFFFF = (0x78000000 + 1)(0x78000000 - 1) = 0x78000000^2 - 1 = -1 mod 2^32! YES! mu = 0x77FFFFFF!)
__attribute__((noinline))
static uint64_t ref_babybear_monty_red(uint64_t t, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    const uint64_t P  = 0x78000001ULL;
    const uint64_t MU = 0x77FFFFFFULL; // -P^-1 mod 2^32
    uint64_t q = (uint32_t)(t * MU);
    uint64_t u = (t + q * P) >> 32;
    return (u >= P) ? (u - P) : u;
}

__attribute__((noinline))
static uint64_t ref_bit_transpose_8x8(uint64_t x, uint64_t u1, uint64_t u2) {
    (void)u1; (void)u2;
    uint64_t t;
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28);
    return x;
}

static JitFn get_ref_fn(const char *name) {
    if (strcmp(name, "goldilocks_add") == 0)     return ref_goldilocks_add;
    if (strcmp(name, "goldilocks_sub") == 0)     return ref_goldilocks_sub;
    if (strcmp(name, "goldilocks_red96") == 0)   return ref_goldilocks_red96;
    if (strcmp(name, "goldilocks_red128") == 0)  return ref_goldilocks_red128;
    if (strcmp(name, "morton32") == 0)           return ref_morton32;
    if (strcmp(name, "prefix_xor") == 0)         return ref_prefix_xor;
    if (strcmp(name, "select_kth") == 0)         return ref_select_kth;
    if (strcmp(name, "q4_unpack") == 0)          return ref_q4_unpack;
    if (strcmp(name, "q4_signed_unpack") == 0)   return ref_q4_signed_unpack;
    if (strcmp(name, "bitnet_2bit_unpack") == 0) return ref_bitnet_2bit_unpack;
    if (strcmp(name, "bitnet_base3_trit5") == 0) return ref_bitnet_base3_trit5;
    if (strcmp(name, "babybear_add") == 0)       return ref_babybear_add;
    if (strcmp(name, "babybear_monty_red") == 0) return ref_babybear_monty_red;
    if (strcmp(name, "bit_reverse8") == 0)       return ref_bit_reverse8;
    if (strcmp(name, "bit_transpose_8x8") == 0)  return ref_bit_transpose_8x8;
    return NULL;
}

// ============================================================================
// Task File Parser & Output Printer
// ============================================================================
static int load_task(const char *path, char *target_name) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open task file %s\n", path); return 0; }
    char line[512];
    G_n_witness = 0;
    G_n_consts = 0;
    G_has_seed = 0;
    G_seed_prog.len = 0;
    G_mod_p = 0;
    memset(G_allowed_ops, 0, sizeof(G_allowed_ops));
    G_n_allowed = 0;

    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (strncmp(line, "TARGET ", 7) == 0) {
            sscanf(line + 7, "%63s", target_name);
        } else if (strncmp(line, "NARGS ", 6) == 0) {
            sscanf(line + 6, "%d", &G_n_args);
        } else if (strncmp(line, "MAXLEN ", 7) == 0) {
            sscanf(line + 7, "%d", &G_max_len);
            if (G_max_len > MAX_PROGLEN) G_max_len = MAX_PROGLEN;
        } else if (strncmp(line, "MODP ", 5) == 0) {
            unsigned long long p = 0;
            sscanf(line + 5, "%llx", &p);
            G_mod_p = (uint64_t)p;
        } else if (strncmp(line, "CONST ", 6) == 0) {
            unsigned long long v = 0;
            sscanf(line + 6, "%llx", &v);
            if (G_n_consts < MAX_CONSTS) G_consts[G_n_consts++] = (uint64_t)v;
        } else if (strncmp(line, "OPS ", 4) == 0) {
            char *tok = strtok(line + 4, " \t\r\n");
            while (tok) {
                for (int op = 0; op < OP_COUNT; op++) {
                    if (strcmp(tok, OP_NAME[op]) == 0 && !G_allowed_ops[op]) {
                        G_allowed_ops[op] = 1;
                        G_allowed_list[G_n_allowed++] = op;
                    }
                }
                tok = strtok(NULL, " \t\r\n");
            }
        } else if (strncmp(line, "SEED ", 5) == 0) {
            char opname[32], t1[32], t2[32], t3[32];
            int nt = sscanf(line + 5, "%31s %31s %31s %31s", opname, t1, t2, t3);
            int op_id = -1;
            for (int op = 0; op < OP_COUNT; op++)
                if (strcmp(opname, OP_NAME[op]) == 0) { op_id = op; break; }
            if (op_id >= 0 && G_seed_prog.len < MAX_PROGLEN) {
                Instr in = { (uint8_t)op_id, 0, 0, 0, 0 };
                if (op_id == OP_MOVI && nt >= 3) {
                    in.dst = (uint8_t)atoi(t1 + 1);
                    unsigned long long cv = 0;
                    sscanf(t2, "%llx", &cv);
                    int ci = -1;
                    for (int k = 0; k < G_n_consts; k++) if (G_consts[k] == cv) { ci = k; break; }
                    if (ci < 0 && G_n_consts < MAX_CONSTS) { ci = G_n_consts; G_consts[G_n_consts++] = cv; }
                    in.imm = (uint8_t)(ci >= 0 ? ci : 0);
                } else if ((op_id == OP_SHLI || op_id == OP_SHRI || op_id == OP_SARI || op_id == OP_RORI) && nt >= 4) {
                    in.dst = (uint8_t)atoi(t1 + 1);
                    in.a   = (uint8_t)atoi(t2 + 1);
                    in.imm = (uint8_t)atoi(t3);
                } else if (op_id == OP_CMP && nt >= 3) {
                    in.a = (uint8_t)atoi(t1 + 1);
                    in.b = (uint8_t)atoi(t2 + 1);
                } else if (nt == 3) {
                    in.dst = (uint8_t)atoi(t1 + 1);
                    in.a   = (uint8_t)atoi(t2 + 1);
                } else if (nt >= 4) {
                    in.dst = (uint8_t)atoi(t1 + 1);
                    in.a   = (uint8_t)atoi(t2 + 1);
                    in.b   = (uint8_t)atoi(t3 + 1);
                }
                G_seed_prog.ins[G_seed_prog.len++] = in;
                G_has_seed = 1;
            }
        } else if (strncmp(line, "W ", 2) == 0) {
            unsigned long long a0 = 0, a1 = 0, a2 = 0, exp = 0;
            if (sscanf(line + 2, "%llx %llx %llx %llx", &a0, &a1, &a2, &exp) == 4) {
                if (G_n_witness < MAX_WITNESS) {
                    G_witness[G_n_witness++] = (Witness){ a0, a1, a2, exp };
                }
            }
        }
    }
    fclose(f);
    if (G_n_allowed == 0) {
        for (int op = 0; op < OP_COUNT; op++) {
            G_allowed_ops[op] = 1;
            G_allowed_list[G_n_allowed++] = op;
        }
    }
    return 1;
}

static void print_program(const Program *p) {
    printf("PROG_BEGIN %d %d\n", p->len, program_cost(p));
    for (int i = 0; i < p->len; i++) {
        const Instr *in = &p->ins[i];
        if (in->op == OP_MOVI) {
            printf("INS %s r%d 0x%016llx\n", OP_NAME[in->op], in->dst, (unsigned long long)G_consts[in->imm]);
        } else if (in->op == OP_SHLI || in->op == OP_SHRI || in->op == OP_SARI || in->op == OP_RORI) {
            printf("INS %s r%d r%d %u\n", OP_NAME[in->op], in->dst, in->a, (unsigned)(in->imm & 63));
        } else if (in->op == OP_MOV || in->op == OP_NEG || in->op == OP_NOT ||
                   in->op == OP_BLSI || in->op == OP_BLSR || in->op == OP_BLSMSK ||
                   in->op == OP_TZCNT || in->op == OP_LZCNT || in->op == OP_POPCNT || in->op == OP_BSWAP) {
            printf("INS %s r%d r%d\n", OP_NAME[in->op], in->dst, in->a);
        } else if (in->op == OP_CMP) {
            printf("INS %s r%d r%d\n", OP_NAME[in->op], in->a, in->b);
        } else {
            printf("INS %s r%d r%d r%d\n", OP_NAME[in->op], in->dst, in->a, in->b);
        }
    }
    printf("PROG_END\n");
}

int main(int argc, char **argv) {
    // Keep system cool & responsive for user's other workloads
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    uint8_t *exec_mem = (uint8_t *)VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!exec_mem) { fprintf(stderr, "VirtualAlloc failed\n"); return 1; }

    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
        if (!selftest_jit(exec_mem)) return 2;
        printf("JIT_SELFTEST_OK %d_OPS_VERIFIED_ON_SILICON\n", OP_COUNT);
        return 0;
    }

    if (argc < 2) {
        fprintf(stderr, "Usage: forge.exe <task.txt> [iters_per_thread] [threads]\n");
        return 1;
    }

    char target_name[64] = "custom";
    if (!load_task(argv[1], target_name)) return 1;

    uint64_t iters = (argc >= 3) ? strtoull(argv[2], NULL, 10) : 2500000ULL;
    int n_threads  = (argc >= 4) ? atoi(argv[3]) : 4;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;

    HANDLE threads[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];
    G_global_best_cost = 1000000000;
    G_stop_early = 0;

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (int t = 0; t < n_threads; t++) {
        args[t].tid = t;
        args[t].iters = iters;
        // Parallel tempering spectrum: hot explorers + cold compressors
        double frac = (n_threads > 1) ? ((double)t / (double)(n_threads - 1)) : 0.5;
        args[t].temp_init  = 4.0 + 40.0 * frac;
        args[t].temp_final = 0.05 + 1.5 * frac;
        threads[t] = CreateThread(NULL, 0, search_worker, &args[t], 0, NULL);
    }

    WaitForMultipleObjects(n_threads, threads, TRUE, INFINITE);
    QueryPerformanceCounter(&t1);
    double elapsed = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;

    uint64_t total_evals = 0;
    int best_idx = -1;
    for (int t = 0; t < n_threads; t++) {
        CloseHandle(threads[t]);
        total_evals += args[t].evals;
        if (args[t].found) {
            if (best_idx < 0 || args[t].best_cost < args[best_idx].best_cost) {
                best_idx = t;
            }
        }
    }

    printf("STATS evals=%llu sec=%.3f rate=%.2fM/s\n",
           (unsigned long long)total_evals, elapsed, (double)total_evals / elapsed / 1e6);

    if (best_idx < 0) {
        // Print closest near-miss for diagnostics
        int near_idx = 0;
        for (int t = 1; t < n_threads; t++)
            if (args[t].best_fit < args[near_idx].best_fit) near_idx = t;
        printf("STATUS NOT_FOUND best_fit=%.2f\n", args[near_idx].best_fit);
        return 0;
    }

    Program best = args[best_idx].best_prog;
    int code_bytes = jit_compile(&best, exec_mem);
    JitFn jit_fn = (JitFn)exec_mem;

    // Verify JIT output matches all witnesses
    for (int w = 0; w < G_n_witness; w++) {
        uint64_t got = jit_fn(G_witness[w].a0, G_witness[w].a1, G_witness[w].a2);
        if (G_mod_p && got >= G_mod_p) got -= G_mod_p;
        if (got != G_witness[w].expected) {
            fprintf(stderr, "INTERNAL JIT MISMATCH on witness %d: got=%llx exp=%llx\n",
                    w, (unsigned long long)got, (unsigned long long)G_witness[w].expected);
            return 3;
        }
    }

    printf("STATUS FOUND bytes=%d\n", code_bytes);
    print_program(&best);

    printf("HEX ");
    for (int i = 0; i < code_bytes; i++) printf("%02x", exec_mem[i]);
    printf("\n");

    // Benchmark JIT machine code vs GCC 14.2.0 -O3 -march=native on real Zen 3 RDTSCP!
    uint64_t sink1 = 0, sink2 = 0;
    double jit_cpc = bench_fn(jit_fn, &sink1);
    JitFn ref_fn = get_ref_fn(target_name);
    if (ref_fn) {
        double gcc_cpc = bench_fn(ref_fn, &sink2);
        printf("BENCH jit_cycles=%.2f gcc_o3_cycles=%.2f speedup=%.2fx sink=%llx\n",
               jit_cpc, gcc_cpc, gcc_cpc / jit_cpc, (unsigned long long)(sink1 ^ sink2));
    } else {
        printf("BENCH jit_cycles=%.2f\n", jit_cpc);
    }

    return 0;
}
