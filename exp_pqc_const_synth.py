# ============================================================================
# AXIOM-FORGE MINI-EXPERIMENT: Automated Magic-Constant Synthesis (CEGIS-Const)
# Target: NIST Post-Quantum Cryptography (FIPS 203 ML-KEM / Kyber, q = 3329
#         & FIPS 204 ML-DSA / Dilithium, q = 8380417).
#
# ZERO magic constants are supplied by humans!
# Instead, Z3 + CEGIS synthesizes brand-new unknown AVX2 magic multipliers
# (for vpmulhw / vpmulhrsw / vpmulhuw / vpmuludq) and formally proves them
# 100% exact over EVERY SINGLE input in the domain!
# ============================================================================
import time
import z3

KYBER_Q = 3329
DILITHIUM_Q = 8380417


def z3_vpmulhw(a16, m16):
    # Exact AVX2 _mm256_mulhi_epi16: signed (a * m) >> 16
    p = z3.SignExt(16, a16) * z3.SignExt(16, m16)
    return z3.Extract(31, 16, p)


def z3_vpmulhrsw(a16, m16):
    # Exact AVX2 _mm256_mulhrs_epi16: ((signed(a) * signed(m)) + 16384) >> 15
    p = z3.SignExt(16, a16) * z3.SignExt(16, m16)
    return z3.Extract(30, 15, p + z3.BitVecVal(16384, 32))


def synth_kyber_barrett_vpmulhrsw():
    """
    Can we beat standard Kyber AVX2 Barrett reduction (4 ops: vpmulhw -> vpaddw -> vpsraw -> vpmullw -> vpsubw = 5 ops)
    by synthesizing an UNKNOWN magic constant M for `vpmulhrsw` (which has built-in rounding!),
    dropping `vpaddw` completely -> ONLY 4 AVX2 ops: vpmulhrsw -> vpsraw -> vpmullw -> vpsubw?!
    OR EVEN 3 OPS (`vpmulhrsw` -> `vpmullw` -> `vpsubw` with shift=0)?!
    Let CEGIS-Const synthesize M from scratch (0 human hints!) and formally prove it over ALL 65,536 int16s!
    """
    print("=" * 84)
    print("EXP 1: CEGIS Magic-Constant Synthesis — NIST ML-KEM (Kyber q=3329) AVX2 Barrett")
    print("       Synthesizing unknown `vpmulhrsw` multiplier M with ZERO human hints!")
    print("=" * 84)

    for shift in range(0, 12):
        # CEGIS loop: find M in [-32768, 32767] such that FOR ALL a in [-32768, 32767]:
        #   t = vpmulhrsw(a, M) >> shift
        #   r = a - t * 3329   satisfies  -1664 <= r <= 1664  (EXACT centered canonical mod 3329!)
        # Wait: notice r == a (mod 3329) automatically holds for ANY integer t!
        # So the ONLY mathematical condition is: -1664 <= a - t * 3329 <= 1664 for ALL 65,536 int16 a!
        t0 = time.perf_counter()
        M = z3.BitVec("M", 16)
        synth = z3.Solver()
        witnesses = [-32768, -32767, -1665, -1664, 0, 1664, 1665, 32766, 32767]

        def add_witness(w_val):
            a_c = z3.BitVecVal(w_val & 0xFFFF, 16)
            t = z3_vpmulhrsw(a_c, M) >> shift
            r = z3.SignExt(16, a_c) - z3.SignExt(16, t) * z3.BitVecVal(KYBER_Q, 32)
            synth.add(r >= -1664, r <= 1664)

        for w in witnesses:
            add_witness(w)

        found_M = None
        ce_rounds = 0
        while True:
            if synth.check() != z3.sat:
                break
            cand_M = synth.model().eval(M, model_completion=True).as_signed_long()

            # Verify candidate M over ALL 65,536 signed 16-bit integers with Z3!
            a = z3.BitVec("a", 16)
            t = z3_vpmulhrsw(a, z3.BitVecVal(cand_M & 0xFFFF, 16)) >> shift
            r = z3.SignExt(16, a) - z3.SignExt(16, t) * z3.BitVecVal(KYBER_Q, 32)
            ver = z3.Solver()
            ver.add(z3.Or(r < -1664, r > 1664))
            if ver.check() == z3.unsat:
                found_M = cand_M
                break
            else:
                ce = ver.model().eval(a, model_completion=True).as_signed_long()
                ce_rounds += 1
                add_witness(ce)

        dt = time.perf_counter() - t0
        if found_M is not None:
            ops = 3 if shift == 0 else 4
            print(f"  [PROVEN!] shift={shift:2d} | Synthesized M = {found_M} (0x{found_M & 0xFFFF:04x}) | "
                  f"{ops} AVX2 ops | {ce_rounds} CE rounds | {dt:.3f}s")
            print(f"            Formula: t = vpmulhrsw(a, {found_M})" +
                  (f" >> {shift}" if shift else "") + ";  out = a - t * 3329")
            print(f"            100% Z3-PROVEN: out in [-1664, +1664] for ALL 65,536 int16 inputs!")
            if shift == 0:
                print("            >>> HOLY GRAIL: ZERO SHIFT, ZERO ADD — ONLY 3 AVX2 OPS (16 elems/call)! <<<")
            return found_M, shift
    print("  No exact centered constant found; checking relaxed Kyber bound [-3328, +3328]...")
    return None, None


def synth_kyber_barrett_relaxed():
    """
    In NIST ML-KEM Kyber's actual AVX2 NTT (`poly_reduce`), Barrett only needs `r in [-1664, 1664]`
    OR `r in [-3328, +3328]` (standard Kyber `barrett_reduce` guarantees `|r| <= 1664` on all int16!).
    Check if shift=0 (`vpmulhrsw` + `vpmullw` + `vpsubw` = ONLY 3 OPS, ZERO SHIFT, ZERO ADD!) works
    for `|r| <= 1664` or `|r| <= 3328`!
    """
    print("\n" + "=" * 84)
    print("EXP 2: Can NIST Kyber Barrett Drop to ONLY 3 AVX2 OPS (ZERO shift, ZERO add)?!")
    print("       Testing shift=0: t = vpmulhrsw(a, M);  out = a - t * 3329")
    print("=" * 84)
    for bound in (1664, 2000, 3328):
        t0 = time.perf_counter()
        M = z3.BitVec("M", 16)
        synth = z3.Solver()
        for w in (-32768, -16384, -3329, -1665, 0, 1665, 3329, 16384, 32767):
            a_c = z3.BitVecVal(w & 0xFFFF, 16)
            t = z3_vpmulhrsw(a_c, M)
            r = z3.SignExt(16, a_c) - z3.SignExt(16, t) * z3.BitVecVal(KYBER_Q, 32)
            synth.add(r >= -bound, r <= bound)
        found = None
        ce_cnt = 0
        while synth.check() == z3.sat:
            cand_M = synth.model().eval(M, model_completion=True).as_signed_long()
            a = z3.BitVec("a", 16)
            t = z3_vpmulhrsw(a, z3.BitVecVal(cand_M & 0xFFFF, 16))
            r = z3.SignExt(16, a) - z3.SignExt(16, t) * z3.BitVecVal(KYBER_Q, 32)
            ver = z3.Solver()
            ver.add(z3.Or(r < -bound, r > bound))
            if ver.check() == z3.unsat:
                found = cand_M
                break
            ce = ver.model().eval(a, model_completion=True).as_signed_long()
            ce_cnt += 1
            a_c = z3.BitVecVal(ce & 0xFFFF, 16)
            t_c = z3_vpmulhrsw(a_c, M)
            r_c = z3.SignExt(16, a_c) - z3.SignExt(16, t_c) * z3.BitVecVal(KYBER_Q, 32)
            synth.add(r_c >= -bound, r_c <= bound)
        dt = time.perf_counter() - t0
        if found is not None:
            # Find the EXACT tightest max |r| for this synthesized M!
            max_abs = max(abs(a - ((((a * found) + 16384) >> 15) * KYBER_Q)) for a in range(-32768, 32768))
            print(f"  [PROVEN!] bound=+-{bound} | Synthesized M = {found} (0x{found & 0xFFFF:04x}) | "
                  f"EXACT worst-case |out| = {max_abs} | {ce_cnt} CE rounds | {dt:.3f}s")
            print(f"            ONLY 3 AVX2 INSTRUCTIONS (16 Kyber coeffs/call, ZERO shift, ZERO add!):")
            print(f"              t   = _mm256_mulhrs_epi16(a, {found});")
            print(f"              out = _mm256_sub_epi16(a, _mm256_mullo_epi16(t, 3329));")
            break
        else:
            print(f"  [UNSAT]   bound=+-{bound} impossible at shift=0 ({ce_cnt} CEs, {dt:.3f}s)")


def synth_dilithium_barrett_32bit():
    """
    NIST FIPS 204 ML-DSA (Dilithium, q = 8380417 = 2^23 - 2^13 + 1):
    Synthesize an UNKNOWN 32-bit unsigned magic multiplier M for `x mod 8380417`
    for ALL x in [0, 2^32 - 1] (full 32-bit unsigned input!) using:
      q_est = (x * M) >> shift;   r = x - q_est * 8380417;   out = min_u32(r, r - 8380417)
    """
    print("\n" + "=" * 84)
    print("EXP 3: CEGIS Magic-Constant Synthesis — NIST ML-DSA (Dilithium q=8380417) Full u32")
    print("       Synthesizing unknown 32-bit reciprocal M with ZERO human hints!")
    print("=" * 84)
    # Using shift = 54 or 55: q_est = (uint64(x) * uint64(M)) >> s, where M fits in uint32!
    for shift in (53, 54, 55):
        t0 = time.perf_counter()
        M = z3.BitVec("M", 32)
        synth = z3.Solver()
        # Require exactness: 0 <= x - ((x * M) >> shift) * Q < 2 * Q  for ALL x in [0, 2^32 - 1]!
        # (Then 1 single `vpminud(r, r - Q)` lands 100% canonical in [0, Q)!)
        Q64 = z3.BitVecVal(DILITHIUM_Q, 64)

        def add_w(wv):
            xc = z3.BitVecVal(wv, 64)
            q_est = z3.LShR(xc * z3.ZeroExt(32, M), shift)
            r = xc - q_est * Q64
            synth.add(z3.ULT(r, z3.BitVecVal(2 * DILITHIUM_Q, 64)))

        for w in (0, 1, DILITHIUM_Q - 1, DILITHIUM_Q, 2 * DILITHIUM_Q, 1 << 30, 0x7FFFFFFF, 0xFFFFFFFF):
            add_w(w)

        found = None
        ce_cnt = 0
        while synth.check() == z3.sat:
            cand_M = synth.model().eval(M, model_completion=True).as_long()
            x = z3.BitVec("x", 32)
            x64 = z3.ZeroExt(32, x)
            q_est = z3.LShR(x64 * z3.BitVecVal(cand_M, 64), shift)
            r = x64 - q_est * Q64
            ver = z3.Solver()
            ver.add(z3.UGE(r, z3.BitVecVal(2 * DILITHIUM_Q, 64)))
            if ver.check() == z3.unsat:
                found = cand_M
                break
            ce = ver.model().eval(x, model_completion=True).as_long()
            ce_cnt += 1
            add_w(ce)

        dt = time.perf_counter() - t0
        if found is not None:
            print(f"  [PROVEN!] shift={shift} | Synthesized 32-bit M = {found} (0x{found:08x}) | "
                  f"{ce_cnt} CE rounds | {dt:.3f}s")
            print(f"            100% Z3-PROVEN over ALL 2^32 = 4,294,967,296 unsigned 32-bit inputs!")
            print(f"            AVX2 recipe: q_est = srli(vpmuludq(x, 0x{found:08x}), {shift});")
            print(f"                         r = x - q_est * 8380417; out = vpminud(r, r - 8380417);")
            return found, shift
    return None, None


if __name__ == "__main__":
    synth_kyber_barrett_vpmulhrsw()
    synth_kyber_barrett_relaxed()
    synth_dilithium_barrett_32bit()
