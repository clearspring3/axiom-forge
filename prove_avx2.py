# ============================================================================
# AXIOM-FORGE: Formal Z3 Bit-Vector Proofs for AVX2 Vectorized Theorems
# 1. AVX2 4-wide Shifted-Interval Canonical 128->64 Goldilocks Reduction
#    (using ONLY signed vpcmpgtq + vpaddq/vpsubq/vpandn — ZERO carry flags!)
#    Proven 100% exact over ALL 2^128 = 3.4e38 (lo, hi) inputs!
# 2. AVX2 80-weight-wide Zero-LUT BitNet b1.58 Base-3 Unpacker
#    (using 4 parallel vpmulhuw magic multipliers: 21846, 7282, 2428, 810!)
#    Proven 100% exact over ALL 243 packed base-3 bytes!
# ============================================================================
import time
import z3

def prove_avx2_goldilocks_red128():
    print("=" * 76)
    print("THEOREM 1: AVX2 Signed-Compare Shifted-Interval Goldilocks 128->64 Reduction")
    print("=" * 76)
    P = z3.BitVecVal(0xFFFFFFFF00000001, 64)
    EPS = z3.BitVecVal(0x00000000FFFFFFFF, 64)
    SIGN = z3.BitVecVal(0x8000000000000000, 64)
    ALL1 = z3.BitVecVal(0xFFFFFFFFFFFFFFFF, 64)
    Z = z3.BitVecVal(0, 64)

    lo, hi = z3.BitVecs("lo hi", 64)

    # Exact AVX2 lane-wise instructions (NO carry flag CF! ONLY signed vpcmpgtq!):
    hhi = z3.LShR(hi, 32)
    hlo = hi & EPS
    prod = (hlo << 32) - hlo

    # Signed vpcmpgtq(hhi ^ SIGN, lo ^ SIGN) == -1 iff unsigned(hhi) > unsigned(lo) (borrow!)
    borrow_mask = z3.If(hhi ^ SIGN > lo ^ SIGN, ALL1, Z)  # signed '>' in Z3 BV!
    adj = (~borrow_mask) & P                              # vpandn(borrow_mask, P)
    prod2 = prod - adj
    out1 = lo - hhi
    out2 = out1 + prod2

    # Signed vpcmpgtq(out1 ^ SIGN, out2 ^ SIGN) == -1 iff unsigned(out1) > unsigned(out2) (wrapped!)
    wrap_mask = z3.If(out1 ^ SIGN > out2 ^ SIGN, ALL1, Z)
    fix = (~wrap_mask) & P                                # vpandn(wrap_mask, P)
    final = out2 + fix

    # Exact mathematical specification over all 2^128 inputs:
    P128 = z3.BitVecVal(0xFFFFFFFF00000001, 128)
    P2_128 = z3.BitVecVal(2 * 0xFFFFFFFF00000001, 128)
    s128 = P128 + z3.ZeroExt(64, lo) + (z3.ZeroExt(64, hlo) << 32) - z3.ZeroExt(64, hlo) - z3.ZeroExt(64, hhi)
    spec = z3.Extract(63, 0, z3.If(z3.UGE(s128, P2_128), s128 - P2_128,
                             z3.If(z3.UGE(s128, P128), s128 - P128, s128)))

    t0 = time.perf_counter()
    s = z3.Solver()
    s.add(final != spec)
    res = s.check()
    dt = time.perf_counter() - t0
    print(f"  Result: {res} in {dt:.4f}s  (Domain: ALL 2^128 = 3.40e38 pairs)")
    if res == z3.sat:
        m = s.model()
        print(f"  COUNTEREXAMPLE: lo=0x{m.eval(lo).as_long():016x} hi=0x{m.eval(hi).as_long():016x}")
        return False
    return res == z3.unsat


def prove_avx2_bitnet_base3():
    print("\n" + "=" * 76)
    print("THEOREM 2: AVX2 Zero-LUT vpmulhuw BitNet b1.58 Base-3 Unpacker (5 trits/byte)")
    print("=" * 76)
    b16 = z3.BitVec("b16", 16)
    precond = z3.ULT(b16, z3.BitVecVal(243, 16))

    def mulhi_u16(x, c):
        p = z3.ZeroExt(16, x) * z3.BitVecVal(c, 32)
        return z3.Extract(31, 16, p)

    # Exact AVX2 _mm256_mulhi_epu16 magic constants:
    q1 = mulhi_u16(b16, 21846)  # floor(b / 3)
    q2 = mulhi_u16(b16,  7282)  # floor(b / 9)
    q3 = mulhi_u16(b16,  2428)  # floor(b / 27)
    q4 = mulhi_u16(b16,   810)  # floor(b / 81)

    # Signed int8 ternary weights {-1, 0, +1}:
    w0 = z3.Extract(7, 0, b16 - (q1 + (q1 << 1)) - 1)
    w1 = z3.Extract(7, 0, q1  - (q2 + (q2 << 1)) - 1)
    w2 = z3.Extract(7, 0, q2  - (q3 + (q3 << 1)) - 1)
    w3 = z3.Extract(7, 0, q3  - (q4 + (q4 << 1)) - 1)
    w4 = z3.Extract(7, 0, q4 - 1)
    cand = [w0, w1, w2, w3, w4]

    # Exact mathematical specification via repeated URem/UDiv by 3:
    v = b16
    spec = []
    for _ in range(5):
        rem = z3.URem(v, z3.BitVecVal(3, 16))
        spec.append(z3.Extract(7, 0, rem) - z3.BitVecVal(1, 8))
        v = z3.UDiv(v, z3.BitVecVal(3, 16))

    t0 = time.perf_counter()
    s = z3.Solver()
    s.add(precond)
    s.add(z3.Or(*[cand[i] != spec[i] for i in range(5)]))
    res = s.check()
    dt = time.perf_counter() - t0
    print(f"  Result: {res} in {dt:.4f}s  (Domain: ALL 243 packed base-3 bytes)")
    return res == z3.unsat


if __name__ == "__main__":
    ok1 = prove_avx2_goldilocks_red128()
    ok2 = prove_avx2_bitnet_base3()
    print(f"\nALL AVX2 FORMAL PROOFS PASSED: {ok1 and ok2}")
