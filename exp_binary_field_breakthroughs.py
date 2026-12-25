"""
AXIOM-FORGE: Zero-CLMUL Shift-Invariant Frobenius & Prefix-XOR Root Theorems
for Binary Extension Fields GF(2^128), GF(2^64), and GF(2^192) (Binius / AES-GCM / Plonky3)

Formally proves 5 theorems via Z3 SMT (UNSAT over the ENTIRE 2^64, 2^128, and 2^192 domains):
  B1. GF(2^128) = GF(2)[x]/(x^128 + x^7 + x^2 + x + 1):
      Pre-Interleaved 5-LUT vpshufb Direct-Reduced Squaring (ZERO PCLMULQDQ/VPCLMULQDQ, constant-time)
  B2. GF(2^64)  = GF(2)[x]/(x^64  + x^4 + x^3 + x + 1):
      4-Wide Direct-Reduced vpshufb Squaring (ZERO CLMUL, ZERO OV_HI, single-byte overflow!)
  B3. GF(2^192) = GF(2^64)[y]/(y^3 + y + 1):
      Single-YMM Zero-CLMUL Squaring (all 3 limbs squared simultaneously in 1 AVX2 register!)
  B4. GF(2^128) Zero-Scalar / Zero-PEXT vpshufb + (vpsrlw|vpor) Square Root (sqrt(x)^2 == x)
  B5. GF(2^64)  Zero-CLMUL Prefix-XOR Algebraic Square Root:
      sqrt(x) = x^32 * (x^31 + ... + 1) + (x^3 + x) -> 5-step parallel prefix-XOR (sqrt(x)^2 == x)
"""
import time
import z3


def clmul_int(a, b):
    r = 0
    for i in range(16):
        if (b >> i) & 1:
            r ^= (a << i)
    return r


def lut16_bv(table, nib4):
    res = z3.BitVecVal(table[0], 8)
    for v in range(1, 16):
        res = z3.If(nib4 == v, z3.BitVecVal(table[v], 8), res)
    return res


def gf128_square_ref(x):
    """Exact mathematical x^2 mod (x^128 + x^7 + x^2 + x + 1)."""
    bits = []
    for i in range(128):
        bits.append(z3.Extract(i, i, x))
        bits.append(z3.BitVecVal(0, 1))
    sq256 = z3.Concat(*reversed(bits))
    lo = z3.Extract(127, 0, sq256)
    hi = z3.Extract(255, 128, sq256)
    h_ext = z3.ZeroExt(8, hi)
    t = h_ext ^ (h_ext << 1) ^ (h_ext << 2) ^ (h_ext << 7)
    t_lo = z3.Extract(127, 0, t)
    t_hi = z3.Extract(135, 128, t)
    th_ext = z3.ZeroExt(120, t_hi)
    return lo ^ t_lo ^ (th_ext ^ (th_ext << 1) ^ (th_ext << 2) ^ (th_ext << 7))


def gf64_square_ref(x):
    """Exact mathematical x^2 mod (x^64 + x^4 + x^3 + x + 1)."""
    bits = []
    for i in range(64):
        bits.append(z3.Extract(i, i, x))
        bits.append(z3.BitVecVal(0, 1))
    sq128 = z3.Concat(*reversed(bits))
    lo = z3.Extract(63, 0, sq128)
    hi = z3.Extract(127, 64, sq128)
    h_ext = z3.ZeroExt(4, hi)
    t = h_ext ^ (h_ext << 1) ^ (h_ext << 3) ^ (h_ext << 4)
    t_lo = z3.Extract(63, 0, t)
    t_hi = z3.Extract(67, 64, t)
    th_ext = z3.ZeroExt(60, t_hi)
    return lo ^ t_lo ^ (th_ext ^ (th_ext << 1) ^ (th_ext << 3) ^ (th_ext << 4))


def gf128_mul_const_by_64(const128, b64):
    """Exact GF(2^128) product of constant 128-bit polynomial by symbolic 64-bit polynomial b64."""
    # Exact bit-level F_2-linear multiplication: sum_{i: bit i of const128 == 1} (b64 << i)
    b_ext = z3.ZeroExt(128, b64)  # 192 bits
    prod192 = z3.BitVecVal(0, 192)
    for i in range(128):
        if (const128 >> i) & 1:
            prod192 = prod192 ^ (b_ext << i)
    lo = z3.Extract(127, 0, prod192)
    hi = z3.Extract(191, 128, prod192)  # 64 bits (deg <= 63)
    h_ext = z3.ZeroExt(64, hi)          # 128 bits, hi * T has deg <= 70 < 128!
    return lo ^ h_ext ^ (h_ext << 1) ^ (h_ext << 2) ^ (h_ext << 7)


def check(name, domain_str, cond):
    t0 = time.perf_counter()
    s = z3.Solver()
    s.add(cond)
    res = s.check()
    dt = time.perf_counter() - t0
    ok = (res == z3.unsat)
    status = "PROVEN (UNSAT)" if ok else f"FAILED ({res})"
    print(f"  [{status:14s}] {name:46s} | Domain: {domain_str:12s} | {dt:6.3f}s")
    return ok


def prove_all_binary_fields():
    print("=" * 98)
    print("AXIOM-FORGE: BINARY EXTENSION FIELD ZERO-CLMUL FORMAL PROOF SUITE (Z3", z3.get_version_string() + ")")
    print("=" * 98)
    all_ok = True

    # -------------------------------------------------------------------------
    # B1. GF(2^128) Pre-Interleaved 5-LUT vpshufb Direct-Reduced Squaring
    # -------------------------------------------------------------------------
    x128 = z3.BitVec("x128", 128)
    sq_t, plo_t, phi_t, ovlo_t, ovhi_t = [], [], [], [], []
    for n in range(16):
        s = sum((1 << (2 * b)) for b in range(4) if (n >> b) & 1)
        p = clmul_int(s, 0x87)
        ov = clmul_int(p >> 8, 0x87)
        sq_t.append(s)
        plo_t.append(p & 0xFF)
        phi_t.append(p >> 8)
        ovlo_t.append(ov & 0xFF)
        ovhi_t.append(ov >> 8)

    nibs_lo128 = [z3.Extract(8*i + 3, 8*i, x128) if p == 0 else z3.Extract(8*i + 7, 8*i + 4, x128)
                  for i in range(8) for p in (0, 1)]
    nibs_hi128 = [z3.Extract(8*i + 3, 8*i, x128) if p == 0 else z3.Extract(8*i + 7, 8*i + 4, x128)
                  for i in range(8, 16) for p in (0, 1)]

    L128 = z3.Concat(*reversed([lut16_bv(sq_t, n) for n in nibs_lo128]))
    A128 = z3.Concat(*reversed([lut16_bv(plo_t, n) for n in nibs_hi128]))
    B128 = z3.Concat(*reversed([lut16_bv(phi_t, n) for n in nibs_hi128]))
    top128 = nibs_hi128[15]
    ov_lo128 = z3.ZeroExt(120, lut16_bv(ovlo_t, top128))
    ov_hi128 = z3.ZeroExt(120, lut16_bv(ovhi_t, top128))
    cand_sq128 = (L128 ^ A128 ^ ov_lo128) ^ ((B128 ^ ov_hi128) << 8)
    all_ok &= check("B1. GF(2^128) Zero-CLMUL 5-LUT vpshufb sq", "ALL 2^128",
                    cand_sq128 != gf128_square_ref(x128))

    # -------------------------------------------------------------------------
    # B2. GF(2^64) 4-Wide Direct-Reduced vpshufb Squaring (ZERO OV_HI!)
    # -------------------------------------------------------------------------
    x64 = z3.BitVec("x64", 64)
    sq64_t, plo64_t, phi64_t, ov64_t = [], [], [], []
    for n in range(16):
        s = sum((1 << (2 * b)) for b in range(4) if (n >> b) & 1)
        p = clmul_int(s, 0x1B)
        ov = clmul_int(p >> 8, 0x1B)
        assert ov < 256
        sq64_t.append(s)
        plo64_t.append(p & 0xFF)
        phi64_t.append(p >> 8)
        ov64_t.append(ov)

    def gf64_vpshufb_sq_expr(v):
        nl = [z3.Extract(8*i + 3, 8*i, v) if p == 0 else z3.Extract(8*i + 7, 8*i + 4, v)
              for i in range(4) for p in (0, 1)]
        nh = [z3.Extract(8*i + 3, 8*i, v) if p == 0 else z3.Extract(8*i + 7, 8*i + 4, v)
              for i in range(4, 8) for p in (0, 1)]
        L = z3.Concat(*reversed([lut16_bv(sq64_t, n) for n in nl]))
        A = z3.Concat(*reversed([lut16_bv(plo64_t, n) for n in nh]))
        B = z3.Concat(*reversed([lut16_bv(phi64_t, n) for n in nh]))
        OV = z3.ZeroExt(56, lut16_bv(ov64_t, nh[7]))
        return L ^ A ^ OV ^ (B << 8)

    all_ok &= check("B2. GF(2^64) Zero-CLMUL 4-LUT vpshufb sq", "ALL 2^64",
                    gf64_vpshufb_sq_expr(x64) != gf64_square_ref(x64))

    # -------------------------------------------------------------------------
    # B3. GF(2^192) = GF(2^64)[y]/(y^3 + y + 1) Single-YMM Zero-CLMUL Squaring
    # -------------------------------------------------------------------------
    a0, a1, a2 = z3.BitVecs("a0 a1 a2", 64)
    # In GF(2^64)[y]/(y^3 + y + 1): (a0 + a1*y + a2*y^2)^2 = a0^2 + a1^2*y^2 + a2^2*y^4
    # Since y^3 = y + 1 => y^4 = y^2 + y => r0 = a0^2, r1 = a2^2, r2 = a1^2 ^ a2^2
    s0 = gf64_vpshufb_sq_expr(a0)
    s1 = gf64_vpshufb_sq_expr(a1)
    s2 = gf64_vpshufb_sq_expr(a2)
    r0_ref, r1_ref, r2_ref = gf64_square_ref(a0), gf64_square_ref(a2), gf64_square_ref(a1) ^ gf64_square_ref(a2)
    all_ok &= check("B3. GF(2^192) Single-YMM Zero-CLMUL sq", "ALL 2^192",
                    z3.Or(s0 != r0_ref, s2 != r1_ref, (s1 ^ s2) != r2_ref))

    # -------------------------------------------------------------------------
    # B4. GF(2^128) Zero-Scalar / Zero-PEXT vpshufb + (vpsrlw|vpor) Square Root
    # -------------------------------------------------------------------------
    elo_t = [((n >> 0) & 1) | (((n >> 2) & 1) << 1) for n in range(16)]
    ehi_t = [v << 2 for v in elo_t]
    olo_t = [((n >> 1) & 1) | (((n >> 3) & 1) << 1) for n in range(16)]
    ohi_t = [v << 2 for v in olo_t]

    ev_nibs = [lut16_bv(elo_t, z3.Extract(8*i+3, 8*i, x128)) |
               lut16_bv(ehi_t, z3.Extract(8*i+7, 8*i+4, x128)) for i in range(16)]
    od_nibs = [lut16_bv(olo_t, z3.Extract(8*i+3, 8*i, x128)) |
               lut16_bv(ohi_t, z3.Extract(8*i+7, 8*i+4, x128)) for i in range(16)]

    # Exact HW model of vpor(nib, vpsrlw(nib, 4)) + compact_w:
    # For each 16-bit word w = Concat(nib[2j+1], nib[2j]), low byte of (w | LShR(w, 4))!
    ev_bytes = []
    od_bytes = []
    for j in range(8):
        we = z3.Concat(ev_nibs[2*j + 1], ev_nibs[2*j])
        wo = z3.Concat(od_nibs[2*j + 1], od_nibs[2*j])
        ev_bytes.append(z3.Extract(7, 0, we | z3.LShR(we, 4)))
        od_bytes.append(z3.Extract(7, 0, wo | z3.LShR(wo, 4)))
    ev64 = z3.Concat(*reversed(ev_bytes))
    od64 = z3.Concat(*reversed(od_bytes))
    ROOT_X_128 = 0x2492_4924_9249_2492_6db6_db6d_b6db_6da4
    cand_sqrt128 = z3.ZeroExt(64, ev64) ^ gf128_mul_const_by_64(ROOT_X_128, od64)
    # Prove exact defining equation: sqrt(x)^2 == x over ALL 2^128 inputs!
    all_ok &= check("B4. GF(2^128) AVX2 vpshufb+vpsrlw sqrt", "ALL 2^128",
                    gf128_square_ref(cand_sqrt128) != x128)

    # -------------------------------------------------------------------------
    # B5. GF(2^64) Zero-CLMUL 4-Wide Prefix-XOR Algebraic Square Root
    # -------------------------------------------------------------------------
    ev_nibs64 = [lut16_bv(elo_t, z3.Extract(8*i+3, 8*i, x64)) |
                 lut16_bv(ehi_t, z3.Extract(8*i+7, 8*i+4, x64)) for i in range(8)]
    od_nibs64 = [lut16_bv(olo_t, z3.Extract(8*i+3, 8*i, x64)) |
                 lut16_bv(ohi_t, z3.Extract(8*i+7, 8*i+4, x64)) for i in range(8)]
    ev_b64 = []
    od_b64 = []
    for j in range(4):
        we = z3.Concat(ev_nibs64[2*j + 1], ev_nibs64[2*j])
        wo = z3.Concat(od_nibs64[2*j + 1], od_nibs64[2*j])
        ev_b64.append(z3.Extract(7, 0, we | z3.LShR(we, 4)))
        od_b64.append(z3.Extract(7, 0, wo | z3.LShR(wo, 4)))
    ev_u64 = z3.ZeroExt(32, z3.Concat(*reversed(ev_b64)))
    od_u64 = z3.ZeroExt(32, z3.Concat(*reversed(od_b64)))
    # 5-step parallel prefix XOR: p = od * (2^32 - 1) exact in 64-bit lane!
    p = od_u64
    p = p ^ (p << 1)
    p = p ^ (p << 2)
    p = p ^ (p << 4)
    p = p ^ (p << 8)
    p = p ^ (p << 16)
    p_sh = p << 32
    hi = z3.LShR(p, 32)
    hi_T = hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4)
    od_a = (od_u64 << 1) ^ (od_u64 << 3)
    cand_sqrt64 = ev_u64 ^ p_sh ^ hi_T ^ od_a
    # Prove exact defining equation: sqrt(x)^2 == x over ALL 2^64 inputs!
    all_ok &= check("B5. GF(2^64) Zero-CLMUL Prefix-XOR sqrt", "ALL 2^64",
                    gf64_square_ref(cand_sqrt64) != x64)

    print("=" * 98)
    print(f"RESULT: {'ALL 5 BINARY-FIELD THEOREMS 100% MATHEMATICALLY PROVEN (UNSAT)!' if all_ok else 'FAILURE!'}")
    print("=" * 98)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    prove_all_binary_fields()
