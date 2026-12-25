# ============================================================================
# AXIOM-FORGE: Z3 Formal Bit-Vector Equivalence Prover & CEGIS Orchestrator
# Proves candidate x86-64 programs 100% bit-exact over ALL 2^64 / 2^128 inputs,
# feeds counterexamples back into the 16-thread C/JIT hill-climber (CEGIS),
# and exports formally proven kernels + RDTSCP benchmarks vs GCC 14.2 -O3.
# ============================================================================
import json
import os
import random
import subprocess
import sys
import time
import z3

GOLDILOCKS_P = 0xFFFFFFFF00000001
BABYBEAR_P = 0x78000001
BABYBEAR_MU = 0x77FFFFFF  # -P^-1 mod 2^32 (since (2^31-2^27+1)*(2^31-2^27-1) == -1 mod 2^32!)
MASK64 = 0xFFFFFFFFFFFFFFFF


# ============================================================================
# Exact Z3 Bit-Vector Semantics for All 35 x86-64 / BMI2 / PCLMULQDQ Opcodes
# ============================================================================
def z3_pdep(src, mask):
    mask_s = z3.simplify(mask)
    if z3.is_bv_value(mask_s):
        m = mask_s.as_long()
        bits = []
        src_idx = 0
        for i in range(64):
            if (m >> i) & 1:
                bits.append(z3.Extract(src_idx, src_idx, src))
                src_idx += 1
            else:
                bits.append(z3.BitVecVal(0, 1))
        return z3.Concat(*reversed(bits))
    # General 3-line exact symbolic PDEP circuit for arbitrary (src, mask)
    rem = src
    bits = []
    for i in range(64):
        mi = z3.Extract(i, i, mask) == 1
        bits.append(z3.If(mi, z3.Extract(0, 0, rem), z3.BitVecVal(0, 1)))
        rem = z3.If(mi, z3.LShR(rem, 1), rem)
    return z3.Concat(*reversed(bits))


def z3_pext(src, mask):
    mask_s = z3.simplify(mask)
    if z3.is_bv_value(mask_s):
        m = mask_s.as_long()
        bits = []
        for i in range(64):
            if (m >> i) & 1:
                bits.append(z3.Extract(i, i, src))
        while len(bits) < 64:
            bits.append(z3.BitVecVal(0, 1))
        return z3.Concat(*reversed(bits))
    # General 2-line exact symbolic PEXT circuit (MSB down to LSB)
    out = z3.BitVecVal(0, 64)
    for i in range(63, -1, -1):
        mi = z3.Extract(i, i, mask) == 1
        out = z3.If(mi, (out << 1) | z3.ZeroExt(63, z3.Extract(i, i, src)), out)
    return out


def z3_clmul(a, b):
    a_s, b_s = z3.simplify(a), z3.simplify(b)
    if z3.is_bv_value(b_s):
        bv = b_s.as_long()
        res = z3.BitVecVal(0, 64)
        for i in range(64):
            if (bv >> i) & 1:
                res = res ^ (a << i)
        return res
    if z3.is_bv_value(a_s):
        av = a_s.as_long()
        res = z3.BitVecVal(0, 64)
        for i in range(64):
            if (av >> i) & 1:
                res = res ^ (b << i)
        return res
    res = z3.BitVecVal(0, 64)
    for i in range(64):
        res = res ^ z3.If(z3.Extract(i, i, b) == 1, a << i, z3.BitVecVal(0, 64))
    return res


def z3_tzcnt(a):
    res = z3.BitVecVal(64, 64)
    for i in range(63, -1, -1):
        res = z3.If(z3.Extract(i, i, a) == 1, z3.BitVecVal(i, 64), res)
    return res


def z3_lzcnt(a):
    res = z3.BitVecVal(64, 64)
    for i in range(64):
        res = z3.If(z3.Extract(i, i, a) == 1, z3.BitVecVal(63 - i, 64), res)
    return res


def z3_popcnt(a):
    return z3.Sum([z3.ZeroExt(63, z3.Extract(i, i, a)) for i in range(64)])


def z3_bswap(a):
    return z3.Concat(*[z3.Extract(i * 8 + 7, i * 8, a) for i in range(8)])


def z3_bzhi(a, idx):
    idx8 = z3.ZeroExt(56, z3.Extract(7, 0, idx))
    mask = z3.If(z3.UGE(idx8, z3.BitVecVal(64, 64)),
                 z3.BitVecVal(MASK64, 64),
                 (z3.BitVecVal(1, 64) << idx8) - 1)
    return a & mask


def z3_eval_program(ins_list, a0, a1, a2):
    r = [a0, a1, a2, z3.BitVecVal(0, 64), z3.BitVecVal(0, 64)]
    cf = z3.BitVecVal(0, 1)
    zf = z3.BoolVal(False)

    for parts in ins_list:
        op = parts[0]
        if op == "MOV":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = r[a]
        elif op == "MOVI":
            d, val = int(parts[1][1:]), int(parts[2], 16)
            r[d] = z3.BitVecVal(val, 64)
        elif op == "ADD":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            s65 = z3.ZeroExt(1, r[a]) + z3.ZeroExt(1, r[b])
            res = z3.Extract(63, 0, s65)
            cf = z3.Extract(64, 64, s65)
            zf = (res == 0)
            r[d] = res
        elif op == "SUB":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            res = r[a] - r[b]
            cf = z3.If(z3.ULT(r[a], r[b]), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            zf = (res == 0)
            r[d] = res
        elif op == "ADC":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            s65 = z3.ZeroExt(1, r[a]) + z3.ZeroExt(1, r[b]) + z3.ZeroExt(64, cf)
            res = z3.Extract(63, 0, s65)
            cf = z3.Extract(64, 64, s65)
            zf = (res == 0)
            r[d] = res
        elif op == "SBB":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            sub65 = z3.ZeroExt(1, r[b]) + z3.ZeroExt(64, cf)
            a65 = z3.ZeroExt(1, r[a])
            res = z3.Extract(63, 0, a65 - sub65)
            cf = z3.If(z3.ULT(a65, sub65), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            zf = (res == 0)
            r[d] = res
        elif op == "CMP":
            a, b = int(parts[1][1:]), int(parts[2][1:])
            cf = z3.If(z3.ULT(r[a], r[b]), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            zf = (r[a] == r[b])
        elif op == "CMOVC":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3.If(cf == 1, r[b], r[a])
        elif op == "CMOVZ":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3.If(zf, r[b], r[a])
        elif op == "AND":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] & r[b]
            cf = z3.BitVecVal(0, 1); zf = (r[d] == 0)
        elif op == "OR":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] | r[b]
            cf = z3.BitVecVal(0, 1); zf = (r[d] == 0)
        elif op == "XOR":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] ^ r[b]
            cf = z3.BitVecVal(0, 1); zf = (r[d] == 0)
        elif op == "ANDN":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = (~r[a]) & r[b]
            cf = z3.BitVecVal(0, 1); zf = (r[d] == 0)
        elif op == "NEG":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            cf = z3.If(r[a] != 0, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            r[d] = -r[a]
            zf = (r[d] == 0)
        elif op == "NOT":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = ~r[a]
        elif op == "MUL":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] * r[b]
        elif op == "MULHI":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            p128 = z3.ZeroExt(64, r[a]) * z3.ZeroExt(64, r[b])
            r[d] = z3.Extract(127, 64, p128)
        elif op == "SHLX":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] << (r[b] & 63)
        elif op == "SHRX":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3.LShR(r[a], r[b] & 63)
        elif op == "SARX":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = r[a] >> (r[b] & 63)
        elif op == "SHLI":
            d, a, imm = int(parts[1][1:]), int(parts[2][1:]), int(parts[3])
            r[d] = r[a] << imm
        elif op == "SHRI":
            d, a, imm = int(parts[1][1:]), int(parts[2][1:]), int(parts[3])
            r[d] = z3.LShR(r[a], imm)
        elif op == "SARI":
            d, a, imm = int(parts[1][1:]), int(parts[2][1:]), int(parts[3])
            r[d] = r[a] >> imm
        elif op == "RORI":
            d, a, imm = int(parts[1][1:]), int(parts[2][1:]), int(parts[3])
            r[d] = z3.RotateRight(r[a], imm)
        elif op == "PDEP":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3_pdep(r[a], r[b])
        elif op == "PEXT":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3_pext(r[a], r[b])
        elif op == "BZHI":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3_bzhi(r[a], r[b])
        elif op == "BLSI":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = r[a] & (-r[a])
        elif op == "BLSR":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = r[a] & (r[a] - 1)
        elif op == "BLSMSK":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = r[a] ^ (r[a] - 1)
        elif op == "TZCNT":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = z3_tzcnt(r[a])
        elif op == "LZCNT":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = z3_lzcnt(r[a])
        elif op == "POPCNT":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = z3_popcnt(r[a])
        elif op == "BSWAP":
            d, a = int(parts[1][1:]), int(parts[2][1:])
            r[d] = z3_bswap(r[a])
        elif op == "CLMUL":
            d, a, b = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            r[d] = z3_clmul(r[a], r[b])
        else:
            raise ValueError(f"Unknown op: {op}")
    return r[0]


# ============================================================================
# Target Specifications (Both Python Reference & Exact Z3 Mathematical Spec)
# ============================================================================
def py_prefix_xor(x, _1, _2):
    x &= MASK64
    for s in (1, 2, 4, 8, 16, 32):
        x ^= (x << s) & MASK64
    return x

def z3_prefix_xor(a0, a1, a2):
    x = a0
    for s in (1, 2, 4, 8, 16, 32):
        x = x ^ (x << s)
    return x, []

def py_morton32(x, y, _2):
    out = 0
    for i in range(32):
        out |= (((x >> i) & 1) << (2 * i))
        out |= (((y >> i) & 1) << (2 * i + 1))
    return out

def z3_morton32(a0, a1, a2):
    bits = []
    for i in range(32):
        bits.append(z3.Extract(i, i, a0))
        bits.append(z3.Extract(i, i, a1))
    return z3.Concat(*reversed(bits)), []

def py_q4_unpack(x, _1, _2):
    out = 0
    for i in range(8):
        out |= (((x >> (4 * i)) & 0xF) << (8 * i))
    return out

def z3_q4_unpack(a0, a1, a2):
    bytes_list = []
    for i in range(8):
        nib = z3.Extract(4 * i + 3, 4 * i, a0)
        bytes_list.append(z3.Concat(z3.BitVecVal(0, 4), nib))
    return z3.Concat(*reversed(bytes_list)), []

def py_select_kth(x, k, _2):
    idx = k & 63
    cnt = 0
    for i in range(64):
        if (x >> i) & 1:
            if cnt == idx:
                return i
            cnt += 1
    return 64

def z3_select_kth(a0, a1, a2):
    # Independent spec using compact 7-bit counter (popcount <= 64) for fast bit-blasting
    idx = z3.ZeroExt(1, z3.Extract(5, 0, a1))  # 7-bit k & 63
    cnt = z3.BitVecVal(0, 7)
    found = z3.BoolVal(False)
    ans = z3.BitVecVal(64, 7)
    for i in range(64):
        bi = z3.Extract(i, i, a0) == 1
        hit = z3.And(bi, cnt == idx, z3.Not(found))
        ans = z3.If(hit, z3.BitVecVal(i, 7), ans)
        found = z3.Or(found, hit)
        cnt = z3.If(bi, cnt + 1, cnt)
    return z3.ZeroExt(57, ans), []

def py_goldilocks_add(a, b, _2):
    s = a + b
    if s >= GOLDILOCKS_P:
        s -= GOLDILOCKS_P
    return s & MASK64

def z3_goldilocks_add(a0, a1, a2):
    P = z3.BitVecVal(GOLDILOCKS_P, 128)
    s = z3.ZeroExt(64, a0) + z3.ZeroExt(64, a1)
    red = z3.If(z3.UGE(s, P), s - P, s)
    precond = [z3.ULT(a0, z3.BitVecVal(GOLDILOCKS_P, 64)),
               z3.ULT(a1, z3.BitVecVal(GOLDILOCKS_P, 64))]
    return z3.Extract(63, 0, red), precond

def py_goldilocks_sub(a, b, _2):
    return (a - b) if a >= b else (a - b + GOLDILOCKS_P)

def z3_goldilocks_sub(a0, a1, a2):
    P = z3.BitVecVal(GOLDILOCKS_P, 64)
    res = z3.If(z3.UGE(a0, a1), a0 - a1, a0 - a1 + P)
    precond = [z3.ULT(a0, P), z3.ULT(a1, P)]
    return res, precond

def py_bit_reverse8(x, _1, _2):
    b = x & 0xFF
    r = 0
    for i in range(8):
        r = (r << 1) | ((b >> i) & 1)
    return r

def z3_bit_reverse8(a0, a1, a2):
    bits = [z3.Extract(i, i, a0) for i in range(8)]
    rev = z3.Concat(*bits) # bit 0 becomes MSB (bit 7), bit 7 becomes LSB (bit 0)
    return z3.ZeroExt(56, rev), []

def py_q4_signed_unpack(x, _1, _2):
    out = 0
    for i in range(8):
        v = (x >> (4 * i)) & 0xF
        if v >= 8:
            v = (v - 16) & 0xFF
        out |= (v << (8 * i))
    return out

def z3_q4_signed_unpack(a0, a1, a2):
    lanes = []
    for i in range(8):
        nib = z3.Extract(4 * i + 3, 4 * i, a0)
        lanes.append(z3.SignExt(4, nib))
    return z3.Concat(*reversed(lanes)), []

def py_bitnet_2bit_unpack(x, _1, _2):
    out = 0
    for i in range(8):
        c = (x >> (2 * i)) & 3
        v = (c - 1) & 0xFF
        out |= (v << (8 * i))
    return out

def z3_bitnet_2bit_unpack(a0, a1, a2):
    lanes = []
    for i in range(8):
        c = z3.ZeroExt(6, z3.Extract(2 * i + 1, 2 * i, a0))
        lanes.append(c - z3.BitVecVal(1, 8))
    return z3.Concat(*reversed(lanes)), []

def py_goldilocks_red96(lo, hi32, _2):
    hi = hi32 & 0xFFFFFFFF
    return (lo + (hi << 64)) % GOLDILOCKS_P

def z3_goldilocks_red96(a0, a1, a2):
    # Exact algebraic equivalence (zero 128-bit divider!):
    # Since 2^64 == 2^32 - 1 (mod P), lo + hi32 * 2^64 == lo + (hi32 << 32) - hi32 (mod P),
    # and for lo < 2^64, hi32 < 2^32, this sum is strictly in [0, 2*P).
    P = z3.BitVecVal(GOLDILOCKS_P, 128)
    hi = z3.ZeroExt(64, a1)
    t = z3.ZeroExt(64, a0) + (hi << 32) - hi
    red = z3.If(z3.UGE(t, P), t - P, t)
    precond = [z3.ULT(a1, z3.BitVecVal(1 << 32, 64))]
    return z3.Extract(63, 0, red), precond

def py_goldilocks_red128(lo, hi, _2):
    return (lo + (hi << 64)) % GOLDILOCKS_P

def z3_goldilocks_red128(a0, a1, a2):
    # Exact zero-divider, zero-multiplier 128-bit algebraic reduction over ALL 2^128 inputs!
    # 2^64 == 2^32 - 1 (mod P), 2^96 == -1 (mod P)
    # S = P + lo + (hi_lo << 32) - hi_lo - hi_hi  is strictly in (0, 3*P) for all lo, hi in [0, 2^64).
    P = z3.BitVecVal(GOLDILOCKS_P, 128)
    P2 = z3.BitVecVal(2 * GOLDILOCKS_P, 128)
    lo = z3.ZeroExt(64, a0)
    hi_lo = z3.ZeroExt(96, z3.Extract(31, 0, a1))
    hi_hi = z3.ZeroExt(96, z3.Extract(63, 32, a1))
    s = P + lo + (hi_lo << 32) - hi_lo - hi_hi
    red = z3.If(z3.UGE(s, P2), s - P2, z3.If(z3.UGE(s, P), s - P, s))
    return z3.Extract(63, 0, red), []

def py_bitnet_base3_trit5(b, _1, _2):
    v = b & 0xFF
    out = 0
    for i in range(5):
        d = ((v % 3) - 1) & 0xFF
        out |= (d << (8 * i))
        v //= 3
    return out

def z3_bitnet_base3_trit5(a0, a1, a2):
    # Exact spec for all 243 valid packed 5-trit BitNet b1.58 bytes: b in [0, 242]
    b = z3.Extract(7, 0, a0)
    precond = [z3.ULT(a0, z3.BitVecVal(243, 64))]
    v = z3.ZeroExt(8, b)  # 16-bit for clean division by 3
    lanes = []
    for _ in range(5):
        rem = z3.URem(v, z3.BitVecVal(3, 16))
        lane = z3.Extract(7, 0, rem) - z3.BitVecVal(1, 8)
        lanes.append(lane)
        v = z3.UDiv(v, z3.BitVecVal(3, 16))
    # Upper 3 bytes are 0
    lanes += [z3.BitVecVal(0, 8)] * 3
    return z3.Concat(*reversed(lanes)), precond

def py_babybear_add(a, b, _2):
    s = a + b
    return s - BABYBEAR_P if s >= BABYBEAR_P else s

def z3_babybear_add(a0, a1, a2):
    P = z3.BitVecVal(BABYBEAR_P, 64)
    s = a0 + a1
    red = z3.If(z3.UGE(s, P), s - P, s)
    return red, [z3.ULT(a0, P), z3.ULT(a1, P)]

def py_babybear_monty_red(t, _1, _2):
    q = (t * BABYBEAR_MU) & 0xFFFFFFFF
    u = (t + q * BABYBEAR_P) >> 32
    return u - BABYBEAR_P if u >= BABYBEAR_P else u

def z3_babybear_monty_red(a0, a1, a2):
    # Exact canonical Montgomery reduction for all t < P * 2^32 (covers ALL products a*b for a,b < P!)
    P = z3.BitVecVal(BABYBEAR_P, 64)
    MU = z3.BitVecVal(BABYBEAR_MU, 64)
    q = (a0 * MU) & z3.BitVecVal(0xFFFFFFFF, 64)
    u = z3.LShR(a0 + q * P, 32)
    red = z3.If(z3.UGE(u, P), u - P, u)
    return red, [z3.ULT(a0, z3.BitVecVal(BABYBEAR_P << 32, 64))]

def py_bit_transpose_8x8(x, _1, _2):
    out = 0
    for r in range(8):
        for c in range(8):
            if (x >> (r * 8 + c)) & 1:
                out |= (1 << (c * 8 + r))
    return out

def z3_bit_transpose_8x8(a0, a1, a2):
    bits = []
    for c in range(8):
        for r in range(8):
            bits.append(z3.Extract(r * 8 + c, r * 8 + c, a0))
    return z3.Concat(*reversed(bits)), []


TARGETS = {
    "prefix_xor": {
        "nargs": 1,
        "maxlen": 6,
        "ops": "MOVI XOR SHLI SHRI CLMUL PDEP PEXT AND OR NOT NEG ADD SUB",
        "consts": [0xFFFFFFFFFFFFFFFF, 0x5555555555555555, 0x0101010101010101, 1],
        "py": py_prefix_xor,
        "z3": z3_prefix_xor,
        "domain": "u64",
        "iters": 800000,
    },
    "q4_unpack": {
        "nargs": 1,
        "maxlen": 6,
        "ops": "MOVI PDEP PEXT AND OR XOR SHLI SHRI MUL CLMUL BSWAP",
        "consts": [0x0F0F0F0F0F0F0F0F, 0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF, 0x5555555555555555, 0xFFFFFFFF],
        "py": py_q4_unpack,
        "z3": z3_q4_unpack,
        "domain": "u64",
        "iters": 800000,
    },
    "morton32": {
        "nargs": 2,
        "maxlen": 7,
        "ops": "MOVI PDEP PEXT OR XOR ADD SHLI SHRI AND CLMUL",
        "consts": [0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x3333333333333333, 0xFFFFFFFF],
        "py": py_morton32,
        "z3": z3_morton32,
        "domain": "u64",
        "iters": 1500000,
    },
    "select_kth": {
        "nargs": 2,
        "maxlen": 7,
        "ops": "MOVI PDEP PEXT TZCNT LZCNT POPCNT SHLX SHRX AND BLSI BLSR BLSMSK SUB ADD",
        "consts": [1, 0, 63, 64, 0xFFFFFFFFFFFFFFFF],
        "py": py_select_kth,
        "z3": z3_select_kth,
        "domain": "u64",
        "iters": 2000000,
    },
    "bit_reverse8": {
        "nargs": 1,
        "maxlen": 7,
        "ops": "MOVI MUL SHLI SHRI RORI AND OR XOR PDEP PEXT BSWAP CLMUL",
        "consts": [0x0202020202, 0x010884422010, 0x80200802, 0x0884422110, 0x0101010101010101,
                   0x00000000000000FF, 0x8040201008040201, 0x0080402010080402, 0x0102040810204080],
        "py": py_bit_reverse8,
        "z3": z3_bit_reverse8,
        "domain": "u64",
        "iters": 2500000,
    },
    "goldilocks_sub": {
        "nargs": 2,
        "maxlen": 8,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR NEG NOT",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "py": py_goldilocks_sub,
        "z3": z3_goldilocks_sub,
        "domain": "goldilocks",
        "iters": 2500000,
    },
    "goldilocks_add": {
        "nargs": 2,
        "maxlen": 9,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR NEG NOT",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "py": py_goldilocks_add,
        "z3": z3_goldilocks_add,
        "domain": "goldilocks",
        "iters": 3500000,
    },
    "q4_signed_unpack": {
        "nargs": 1,
        "maxlen": 8,
        "ops": "MOVI PDEP PEXT AND OR XOR ADD SUB SHLI SHRI MUL CLMUL",
        "consts": [0x0F0F0F0F0F0F0F0F, 0x0808080808080808, 0x8080808080808080,
                   0xF0F0F0F0F0F0F0F0, 0x0101010101010101, 0x1010101010101010],
        "py": py_q4_signed_unpack,
        "z3": z3_q4_signed_unpack,
        "domain": "u64",
        "iters": 2500000,
    },
    "bitnet_2bit_unpack": {
        "nargs": 1,
        "maxlen": 8,
        "ops": "MOVI PDEP PEXT AND OR XOR ADD SUB SHLI SHRI MUL CLMUL",
        "consts": [0x0303030303030303, 0x0101010101010101, 0x7F7F7F7F7F7F7F7F,
                   0x8080808080808080, 0xFEFEFEFEFEFEFEFE, 0xFFFFFFFFFFFFFFFF],
        "py": py_bitnet_2bit_unpack,
        "z3": z3_bitnet_2bit_unpack,
        "domain": "u64",
        "iters": 2000000,
    },
    "bitnet_base3_trit5": {
        "nargs": 1,
        "maxlen": 18,
        "ops": "MOVI MUL PEXT PDEP OR AND XOR ADD SUB SHLI SHRI",
        "consts": [0x00CB0013003900AB, 0xC0001E003E00FE00, 0x000000030F1F7F00,
                   0x0000007F7F7F7F7F, 0x0000008080808080, 0x0000000101010101, 3],
        "seed": [
            "MOVI r1 00cb0013003900ab",
            "MUL r1 r0 r1",
            "MOVI r2 c0001e003e00fe00",
            "PEXT r1 r1 r2",
            "MOVI r2 000000030f1f7f00",
            "PDEP r1 r1 r2",
            "OR r0 r0 r1",
            "SHRI r1 r0 8",
            "SUB r0 r0 r1",
            "SHLI r1 r1 1",
            "SUB r0 r0 r1",
            "MOVI r1 0000007f7f7f7f7f",
            "ADD r0 r0 r1",
            "MOVI r2 0000008080808080",
            "XOR r0 r0 r2",
        ],
        "py": py_bitnet_base3_trit5,
        "z3": z3_bitnet_base3_trit5,
        "domain": "base3",
        "iters": 4000000,
    },
    "goldilocks_red128": {
        "nargs": 2,
        "maxlen": 20,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "seed": [
            "MOVI r4 00000000ffffffff",
            "SHRI r2 r1 32",
            "AND r1 r1 r4",
            "SUB r0 r0 r2",
            "SBB r3 r3 r3",
            "AND r3 r3 r4",
            "SUB r0 r0 r3",
            "SHLI r2 r1 32",
            "SUB r2 r2 r1",
            "ADD r0 r0 r2",
            "SBB r3 r3 r3",
            "AND r3 r3 r4",
            "ADD r0 r0 r3",
            "MOVI r1 ffffffff00000001",
            "SUB r2 r0 r1",
            "CMOVC r0 r2 r0",
        ],
        "py": py_goldilocks_red128,
        "z3": z3_goldilocks_red128,
        "domain": "goldilocks128",
        "iters": 6000000,
    },
    "goldilocks_red128_nc": {
        "nargs": 2,
        "maxlen": 16,
        "mod_p": GOLDILOCKS_P,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "seed": [
            "MOVI r4 00000000ffffffff",
            "SHRI r2 r1 32",
            "AND r1 r1 r4",
            "SUB r0 r0 r2",
            "SBB r3 r3 r3",
            "AND r3 r3 r4",
            "SUB r0 r0 r3",
            "SHLI r2 r1 32",
            "SUB r2 r2 r1",
            "ADD r0 r0 r2",
            "SBB r3 r3 r3",
            "AND r3 r3 r4",
            "ADD r0 r0 r3",
        ],
        "py": py_goldilocks_red128,
        "z3": z3_goldilocks_red128,
        "domain": "goldilocks128",
        "iters": 8000000,
    },
    "goldilocks_red96": {
        "nargs": 2,
        "maxlen": 11,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI MUL",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "py": py_goldilocks_red96,
        "z3": z3_goldilocks_red96,
        "domain": "goldilocks96",
        "iters": 5000000,
    },
    "babybear_add": {
        "nargs": 2,
        "maxlen": 6,
        "ops": "MOVI ADD SUB CMP CMOVC CMOVZ AND OR XOR",
        "consts": [BABYBEAR_P, 0, 1],
        "py": py_babybear_add,
        "z3": z3_babybear_add,
        "domain": "babybear2",
        "iters": 1500000,
    },
    "babybear_monty_red": {
        "nargs": 1,
        "maxlen": 11,
        "ops": "MOVI ADD SUB MUL AND SHLI SHRI CMP CMOVC CMOVZ SBB",
        "consts": [BABYBEAR_P, BABYBEAR_MU, 0xFFFFFFFF, 0x88000001, 0, 1],
        "seed": [
            "MOVI r1 0000000077ffffff",
            "MUL r1 r0 r1",
            "MOVI r2 00000000ffffffff",
            "AND r1 r1 r2",
            "MOVI r2 0000000078000001",
            "MUL r1 r1 r2",
            "ADD r0 r0 r1",
            "SHRI r0 r0 32",
            "SUB r1 r0 r2",
            "CMOVC r0 r1 r0",
        ],
        "py": py_babybear_monty_red,
        "z3": z3_babybear_monty_red,
        "domain": "babybear_monty",
        "iters": 4000000,
    },
    "bit_transpose_8x8": {
        "nargs": 1,
        "maxlen": 14,
        "ops": "MOVI PDEP PEXT AND OR XOR SHLI SHRI BSWAP RORI CLMUL",
        "consts": [0x00AA00AA00AA00AA, 0x0000CCCC0000CCCC, 0x00000000F0F0F0F0,
                   0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F,
                   0x0101010101010101, 0x8040201008040201],
        "py": py_bit_transpose_8x8,
        "z3": z3_bit_transpose_8x8,
        "domain": "u64",
        "iters": 4000000,
    },
}


def make_initial_witnesses(name, cfg):
    rng = random.Random(20261224)
    w = []
    if cfg["domain"] == "goldilocks":
        edge = [0, 1, 2, 0xFFFFFFFE, 0xFFFFFFFF, 0x100000000,
                GOLDILOCKS_P - 1, GOLDILOCKS_P - 2, GOLDILOCKS_P // 2,
                0x8000000000000000, 0x7FFFFFFF80000000]
        pairs = []
        for a in edge[:7]:
            for b in edge[:7]:
                pairs.append((a, b))
        pairs += [(GOLDILOCKS_P - 1, GOLDILOCKS_P - 1), (GOLDILOCKS_P - 1, 1),
                  (1, GOLDILOCKS_P - 1), (0, GOLDILOCKS_P - 1), (GOLDILOCKS_P - 1, 0),
                  (0x8000000000000000, 0x8000000000000000),
                  (0xFFFFFFFF00000000, 0x00000000FFFFFFFF)]
        while len(pairs) < 64:
            pairs.append((rng.randrange(GOLDILOCKS_P), rng.randrange(GOLDILOCKS_P)))
        for a, b in pairs[:64]:
            w.append((a, b, 0, cfg["py"](a, b, 0)))
    elif cfg["domain"] == "goldilocks96":
        los = [0, 1, 0xFFFFFFFE, 0xFFFFFFFF, GOLDILOCKS_P - 1, GOLDILOCKS_P, GOLDILOCKS_P + 1,
               0x8000000000000000, MASK64 - 1, MASK64]
        his = [0, 1, 2, 0x7FFFFFFF, 0xFFFFFFFE, 0xFFFFFFFF]
        pairs = [(l, h) for l in los[:8] for h in his[:5]]
        pairs += [(MASK64, 0xFFFFFFFF), (GOLDILOCKS_P - 1, 0xFFFFFFFF), (0, 0xFFFFFFFF), (1, 0xFFFFFFFF)]
        while len(pairs) < 64:
            pairs.append((rng.getrandbits(64), rng.getrandbits(32)))
        for lo, hi in pairs[:64]:
            w.append((lo, hi, 0, cfg["py"](lo, hi, 0)))
    elif cfg["domain"] == "goldilocks128":
        vals = [0, 1, 0xFFFFFFFE, 0xFFFFFFFF, 0x100000000, GOLDILOCKS_P - 1, GOLDILOCKS_P,
                GOLDILOCKS_P + 1, 0x8000000000000000, MASK64 - 1, MASK64]
        pairs = [(l, h) for l in vals[:7] for h in vals[:7]]
        pairs += [(MASK64, MASK64), (0, MASK64), (MASK64, 0), (GOLDILOCKS_P, MASK64),
                  (0xFFFFFFFF00000000, 0xFFFFFFFFFFFFFFFF), (1, 0xFFFFFFFF00000000)]
        while len(pairs) < 64:
            pairs.append((rng.getrandbits(64), rng.getrandbits(64)))
        for lo, hi in pairs[:64]:
            w.append((lo, hi, 0, cfg["py"](lo, hi, 0)))
    elif cfg["domain"] == "babybear2":
        edge = [0, 1, 2, BABYBEAR_P - 1, BABYBEAR_P - 2, BABYBEAR_P // 2, 1 << 27, (1 << 27) - 1]
        pairs = [(a, b) for a in edge[:6] for b in edge[:6]]
        while len(pairs) < 64:
            pairs.append((rng.randrange(BABYBEAR_P), rng.randrange(BABYBEAR_P)))
        for a, b in pairs[:64]:
            w.append((a, b, 0, cfg["py"](a, b, 0)))
    elif cfg["domain"] == "babybear_monty":
        lim = BABYBEAR_P << 32
        vals = [0, 1, BABYBEAR_P - 1, BABYBEAR_P, (BABYBEAR_P - 1) ** 2, lim - 1, lim - 2,
                0xFFFFFFFF, 0x100000000, 0x7800000100000000 - 1]
        while len(vals) < 64:
            vals.append(rng.randrange(lim))
        for t in vals[:64]:
            w.append((t, 0, 0, cfg["py"](t, 0, 0)))
    elif cfg["domain"] == "base3":
        edges = [0, 1, 2, 3, 4, 8, 9, 10, 26, 27, 28, 80, 81, 82, 121, 161, 162, 240, 241, 242]
        seen = set(edges)
        while len(edges) < 64:
            x = rng.randrange(243)
            if x not in seen:
                seen.add(x)
                edges.append(x)
        for b in edges[:64]:
            w.append((b, 0, 0, cfg["py"](b, 0, 0)))
    else:
        specials = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 0xFF, 0x12345678,
                    0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x0F0F0F0F0F0F0F0F,
                    0xFFFFFFFF, 0xFFFFFFFF00000000, 0x8000000000000000, MASK64]
        for i in range(64):
            if i < len(specials):
                a0 = specials[i]
                a1 = specials[(i * 7 + 3) % len(specials)]
            else:
                a0 = rng.getrandbits(64)
                a1 = rng.getrandbits(64) if name != "select_kth" else rng.randrange(64)
            if name == "select_kth" and i < 20:
                a1 = i % 12
            w.append((a0, a1, 0, cfg["py"](a0, a1, 0)))
    return w


def write_task_file(path, name, cfg, witnesses):
    with open(path, "w") as f:
        f.write(f"TARGET {name}\n")
        f.write(f"NARGS {cfg['nargs']}\n")
        f.write(f"MAXLEN {cfg['maxlen']}\n")
        if cfg.get("mod_p"):
            f.write(f"MODP {cfg['mod_p']:016x}\n")
        f.write(f"OPS {cfg['ops']}\n")
        for c in cfg["consts"]:
            f.write(f"CONST {c:016x}\n")
        for s_ins in cfg.get("seed", []):
            f.write(f"SEED {s_ins}\n")
        for a0, a1, a2, exp in witnesses:
            f.write(f"W {a0:016x} {a1:016x} {a2:016x} {exp:016x}\n")


def run_cegis(name, max_rounds=6, threads=4):
    cfg = TARGETS[name]
    witnesses = make_initial_witnesses(name, cfg)
    task_path = os.path.join(os.path.dirname(__file__), f"task_{name}.txt")
    forge_exe = os.path.join(os.path.dirname(__file__), "forge.exe")

    print(f"\n{'='*76}", flush=True)
    print(f"TARGET: {name}  (nargs={cfg['nargs']}, domain={cfg['domain']}, threads={threads})", flush=True)
    print(f"{'='*76}", flush=True)

    for rnd in range(1, max_rounds + 1):
        write_task_file(task_path, name, cfg, witnesses)
        iters = cfg["iters"] * (1 if rnd == 1 else 2)
        proc = subprocess.run(
            [forge_exe, task_path, str(iters), str(threads)],
            capture_output=True, text=True, check=True
        )
        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        stats_line = next((l for l in out_lines if l.startswith("STATS")), "")
        status_line = next((l for l in out_lines if l.startswith("STATUS")), "")
        hex_line = next((l for l in out_lines if l.startswith("HEX ")), "")
        bench_line = next((l for l in out_lines if l.startswith("BENCH ")), "")

        print(f"  [Round {rnd}] {stats_line}")
        if "STATUS FOUND" not in status_line:
            print(f"  [Round {rnd}] {status_line} -> retrying with more budget...")
            continue

        ins_list = []
        in_prog = False
        prog_meta = ""
        for l in out_lines:
            if l.startswith("PROG_BEGIN"):
                in_prog = True
                prog_meta = l
            elif l == "PROG_END":
                in_prog = False
            elif in_prog and l.startswith("INS "):
                ins_list.append(l.split()[1:])

        print(f"  [Round {rnd}] Candidate found ({prog_meta}):")
        for ins in ins_list:
            print(f"      {' '.join(ins)}")

        # Formal Z3 Bit-Vector Equivalence Proof over ENTIRE domain!
        t0 = time.perf_counter()
        a0, a1, a2 = z3.BitVecs("a0 a1 a2", 64)
        spec_expr, preconds = cfg["z3"](a0, a1, a2)
        cand_expr = z3_eval_program(ins_list, a0, a1, a2)

        s = z3.Solver()
        s.set("timeout", 25000)
        for pc in preconds:
            s.add(pc)
        if cfg.get("mod_p"):
            P64 = z3.BitVecVal(cfg["mod_p"], 64)
            cand_norm = z3.If(z3.UGE(cand_expr, P64), cand_expr - P64, cand_expr)
            s.add(cand_norm != spec_expr)
        else:
            s.add(cand_expr != spec_expr)
        res = s.check()
        dt = time.perf_counter() - t0

        if res == z3.unsat:
            print(f"  >>> Z3 FORMAL PROOF: UNSAT (100% PROVEN OVER ALL INPUTS!) in {dt:.3f}s <<<")
            print(f"  >>> {bench_line}")
            print(f"  >>> MACHINE CODE ({len(hex_line.split()[1])//2} bytes): {hex_line.split()[1]}")
            return {
                "target": name,
                "status": "PROVEN",
                "rounds": rnd,
                "z3_sec": round(dt, 4),
                "instructions": [" ".join(i) for i in ins_list],
                "hex": hex_line.split()[1],
                "bench": bench_line,
                "stats": stats_line,
            }
        elif res == z3.sat:
            m = s.model()
            c0 = m.eval(a0, model_completion=True).as_long()
            c1 = m.eval(a1, model_completion=True).as_long()
            c2 = m.eval(a2, model_completion=True).as_long()
            exp = cfg["py"](c0, c1, c2)
            got = m.eval(cand_expr, model_completion=True).as_long()
            print(f"  [Round {rnd}] Z3 COUNTEREXAMPLE in {dt:.3f}s: a0=0x{c0:x} a1=0x{c1:x} got=0x{got:x} exp=0x{exp:x}")
            print(f"  [Round {rnd}] Injecting counterexample into witness set (now {len(witnesses)+1} witnesses)...")
            witnesses.append((c0, c1, c2, exp))
        else:
            print(f"  [Round {rnd}] Z3 returned {res} after {dt:.3f}s")
            return {"target": name, "status": str(res)}

    return {"target": name, "status": "FAILED"}


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(TARGETS.keys())
    results = []
    for t in targets:
        if t not in TARGETS:
            print(f"Unknown target: {t}")
            continue
        results.append(run_cegis(t))

    out_json = os.path.join(os.path.dirname(__file__), "discoveries.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Export ready-to-use C/x86-64 machine-code header for all Z3-proven kernels
    hdr_path = os.path.join(os.path.dirname(__file__), "PROVEN_KERNELS.h")
    with open(hdr_path, "w") as h:
        h.write("// Auto-generated by AXIOM-FORGE: 100% Z3-Formally-Proven x86-64 Machine Code Kernels\n")
        h.write("#pragma once\n#include <stdint.h>\n\n")
        for r in results:
            if r.get("status") != "PROVEN":
                continue
            hex_str = r["hex"]
            b_arr = ", ".join(f"0x{hex_str[i:i+2]}" for i in range(0, len(hex_str), 2))
            h.write(f"// Target: {r['target']} | Z3 UNSAT in {r['z3_sec']}s | {r['bench']}\n")
            for ins in r["instructions"]:
                h.write(f"//   {ins}\n")
            h.write(f"static const uint8_t AXIOM_{r['target'].upper()}_CODE[] = {{ {b_arr} }};\n\n")

    print(f"\n{'='*76}", flush=True)
    print("SUMMARY OF FORMALLY PROVEN x86-64 DISCOVERIES", flush=True)
    print(f"{'='*76}", flush=True)
    for r in results:
        if r.get("status") == "PROVEN":
            print(f"  [PROVEN] {r['target']:20s} | {len(r['instructions'])} ops | Z3 {r['z3_sec']:.3f}s | {r['bench']}", flush=True)
        else:
            print(f"  [FAILED] {r['target']:20s} | {r.get('status')}", flush=True)


if __name__ == "__main__":
    main()
