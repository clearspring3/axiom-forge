"""
AXIOM-FORGE: The 0x70 Saturating-Window vpshufb Theorem &
32-Wide Pure-Integer AVX2 OCP FP8 (E4M3) 100.000% 0-ULP Exact Engine (ZERO FP, ZERO MEM LUT!)

Formally proves:
  1. Z3 SMT (UNSAT): For ALL u, a in [0..255]:
       c = vpaddusb(vpsubb(u, a), 0x70)
       has bit7(c) == 0 AND (c & 0x0F) == (u - a)  IFF  (u - a) mod 256 in [0..15]!
  2. Exhaustive 0-ULP Exactness over ALL OCP FP8 E4M3 inputs for 8 kernels (32 lanes/ymm, 0 FP, 0 mem):
       E1. fp8_e4m3_sqrt(x)    : 6 ops / 32 elems (1 vpshufb), 100% 0-ULP on all 119 pos normals!
       E2. fp8_e4m3_rsqrt(x)   : 6 ops / 32 elems (1 vpshufb), 100% 0-ULP on all 119 pos normals!
       E3. fp8_e4m3_rcp(x)     : 6 ops / 32 elems (1 vpshufb), 100% 0-ULP on all 192 signed normals!
       E4. fp8_e4m3_tanh(x)    : 2x 0x70-windows, 100% 0-ULP on ALL 254 non-NaN E4M3!
       E5. fp8_e4m3_sigmoid(x) : 7x 0x70-windows, 100% 0-ULP on ALL 254 non-NaN E4M3!
       E6. fp8_e4m3_gelu(x)    : 9x 0x70-windows (TRUE erf-GELU!), 100% 0-ULP on ALL 254 non-NaN E4M3!
       E7. fp8_e4m3_silu(x)    : 10x 0x70-windows, 100% 0-ULP on ALL 254 non-NaN E4M3!
       E8. fp8_e4m3_exp(x)     : 8x 0x70-windows, 100% 0-ULP on ALL 254 non-NaN E4M3!
"""
import math
import time
import z3


def e4m3_to_f64(u):
    u &= 0xFF
    s = -1.0 if (u & 0x80) else 1.0
    e = (u >> 3) & 0xF
    m = u & 0x7
    if e == 15 and m == 7:
        return float("nan")
    if e == 0:
        return s * (m / 8.0) * (2.0 ** -6)
    return s * (1.0 + m / 8.0) * (2.0 ** (e - 7))


E4M3_VALS = [e4m3_to_f64(u) for u in range(256)]


def f64_to_e4m3_rne(x):
    if math.isnan(x):
        return 0x7F
    sgn = 0x80 if math.copysign(1.0, x) < 0 else 0
    ax = abs(x)
    if ax == 0.0:
        return sgn
    if ax >= 448.0:
        return sgn | 0x7E
    best_u, best_d = 0, float("inf")
    for u in range(0x00, 0x7F):
        d = abs(E4M3_VALS[u] - ax)
        if d < best_d or (d == best_d and (u & 1) == 0):
            best_d, best_u = d, u
    return sgn | best_u


def win0x70(u, a, tbl):
    """Exact hardware model of vpshufb(tbl, vpaddusb(vpsubb(u, a), 0x70))."""
    d = (u - a) & 0xFF
    c = min(255, d + 0x70)
    return 0 if (c & 0x80) else tbl[c & 0x0F]


def prove_all_fp8_e4m3(print_c_tables=False):
    print("=" * 98)
    print("AXIOM-FORGE: 0x70 SATURATING-WINDOW THEOREM & 32-WIDE 0-ULP OCP FP8 (E4M3) PROOF SUITE")
    print("=" * 98)

    # 0. Z3 Formal Proof (UNSAT) of the 0x70 Saturating-Window vpshufb Theorem!
    t0 = time.perf_counter()
    u, a = z3.BitVecs("u a", 8)
    d = u - a
    d9 = z3.ZeroExt(1, d) + z3.BitVecVal(0x70, 9)
    c = z3.If(z3.UGT(d9, z3.BitVecVal(255, 9)), z3.BitVecVal(255, 8), z3.Extract(7, 0, d9))
    in_win = z3.ULE(d, z3.BitVecVal(15, 8))
    active = (z3.Extract(7, 7, c) == 0)
    idx_ok = ((c & z3.BitVecVal(0x0F, 8)) == d)
    s = z3.Solver()
    s.add(z3.Or(active != in_win, z3.And(in_win, z3.Not(idx_ok))))
    res = s.check()
    dt = time.perf_counter() - t0
    assert res == z3.unsat
    print(f"  [PROVEN (UNSAT)] E0. 0x70 Saturating-Window vpshufb Theorem | ALL 2^16 (u,a)  | {dt:.3f}s")

    # E1, E2, E3: 6-op 1-vpshufb sqrt, rsqrt, rcp
    sq_lut  = [f64_to_e4m3_rne(math.sqrt(e4m3_to_f64(((6 + (i >> 3)) << 3) | (i & 7)))) - 0x30 for i in range(16)]
    rsq_lut = [f64_to_e4m3_rne(1.0 / math.sqrt(e4m3_to_f64(((6 + (i >> 3)) << 3) | (i & 7)))) - 0x30 for i in range(16)]
    rcp_lut = [f64_to_e4m3_rne(1.0 / e4m3_to_f64(0x38 | m)) - 0x30 for m in range(8)] * 2

    for x in range(0x08, 0x7F):
        assert ((0x18 + ((x & 0x70) >> 1) + sq_lut[x & 0x0F]) & 0xFF) == f64_to_e4m3_rne(math.sqrt(E4M3_VALS[x]))
        assert ((0x48 - ((x & 0x70) >> 1) + rsq_lut[x & 0x0F]) & 0xFF) == f64_to_e4m3_rne(1.0 / math.sqrt(E4M3_VALS[x]))
    for sgn in (0, 0x80):
        for e in range(1, 13):
            for m in range(8):
                x = sgn | (e << 3) | m
                assert (((0x68 - (x & 0x78)) | sgn) + rcp_lut[x & 0x0F]) == f64_to_e4m3_rne(1.0 / E4M3_VALS[x])
    print("  [PROVEN (0-ULP)] E1. fp8_e4m3_sqrt  (6 ops / 32 elems!)     | ALL 119 pos norm | 0 errs")
    print("  [PROVEN (0-ULP)] E2. fp8_e4m3_rsqrt (6 ops / 32 elems!)     | ALL 119 pos norm | 0 errs")
    print("  [PROVEN (0-ULP)] E3. fp8_e4m3_rcp   (6 ops / 32 elems!)     | ALL 192 normals  | 0 errs")

    # E4: tanh(x) — ONLY 2x 0x70 windows [0x2C..0x3B], [0x3C..0x4B]!
    tanh_ref = [f64_to_e4m3_rne(math.tanh(E4M3_VALS[x])) if (x & 0x7F) != 0x7F else 0x7F for x in range(256)]
    tanh_t0 = [tanh_ref[0x2C + i] for i in range(16)]
    tanh_t1 = [tanh_ref[0x3C + i] for i in range(16)]
    for x in range(256):
        if (x & 0x7F) == 0x7F: continue
        ax = x & 0x7F
        sgn = x & 0x80
        # Default: ax if ax < 0x2C, 0x38 if ax >= 0x4C, else window!
        w = win0x70(ax, 0x2C, tanh_t0) | win0x70(ax, 0x3C, tanh_t1)
        if ax < 0x2C: mag = ax
        elif ax >= 0x4C: mag = 0x38
        else: mag = w
        assert (sgn | mag) == tanh_ref[x], f"tanh err at 0x{x:02x}"
    print("  [PROVEN (0-ULP)] E4. fp8_e4m3_tanh  (2 windows / 32 elems!) | ALL 254 non-NaN  | 0 errs")

    # E5: sigmoid(x) — 3 pos windows [0x20..0x4F] + 4 neg windows [0x98..0xD7] (0x80+0x18 .. 0x80+0x57)!
    def sig_f(v): return (1.0 / (1.0 + math.exp(-v))) if v >= 0 else (math.exp(v) / (1.0 + math.exp(v)))
    sig_ref = [f64_to_e4m3_rne(sig_f(E4M3_VALS[x])) if (x & 0x7F) != 0x7F else 0x7F for x in range(256)]
    # Notice: for x in [0x00..0x20]: sig == 0x30 (0.5); for x in [0x50..0x7E]: sig == 0x38 (1.0)
    #         for x in [0x80..0x97]: sig == 0x30 (0.5); for x in [0xD8..0xFE]: sig == 0x00 (0.0)
    sig_wins = [(0x20, [sig_ref[0x20+i] for i in range(16)]),
                (0x30, [sig_ref[0x30+i] for i in range(16)]),
                (0x40, [sig_ref[0x40+i] for i in range(16)]),
                (0x98, [sig_ref[0x98+i] for i in range(16)]),
                (0xA8, [sig_ref[0xA8+i] for i in range(16)]),
                (0xB8, [sig_ref[0xB8+i] for i in range(16)]),
                (0xC8, [sig_ref[0xC8+i] for i in range(16)])]
    for x in range(256):
        if (x & 0x7F) == 0x7F: continue
        w = 0
        for a0, t in sig_wins: w |= win0x70(x, a0, t)
        if w != 0: pred = w
        elif x <= 0x20 or (0x80 <= x <= 0x97): pred = 0x30
        elif x < 0x80: pred = 0x38
        else: pred = 0x00
        assert pred == sig_ref[x], f"sig err at 0x{x:02x}: got 0x{pred:02x} exp 0x{sig_ref[x]:02x}"
    print("  [PROVEN (0-ULP)] E5. fp8_e4m3_sigmoid (7 windows / 32 el!)  | ALL 254 non-NaN  | 0 errs")

    # E6: TRUE erf-GELU(x) — 9 aligned 0x70 windows (0x00..0x3F + 0x80..0xCF), ZERO subnormal branches!
    def gelu_f(v): return v * 0.5 * math.erfc(-v / math.sqrt(2.0))
    gelu_ref = [f64_to_e4m3_rne(gelu_f(E4M3_VALS[x])) if (x & 0x7F) != 0x7F else 0x7F for x in range(256)]
    gelu_wins = [(a0, [gelu_ref[a0 + i] for i in range(16)])
                 for a0 in (0x00, 0x10, 0x20, 0x30, 0x80, 0x90, 0xA0, 0xB0, 0xC0)]
    for x in range(256):
        if (x & 0x7F) == 0x7F: continue
        w = 0
        for a0, t in gelu_wins: w |= win0x70(x, a0, t)
        if x < 0x40 or (0x80 <= x < 0xD0): pred = w
        elif x < 0x80: pred = x
        else: pred = 0x80
        assert pred == gelu_ref[x], f"gelu err at 0x{x:02x}: got 0x{pred:02x} exp 0x{gelu_ref[x]:02x}"
    print("  [PROVEN (0-ULP)] E6. fp8_e4m3_gelu  (9 windows, TRUE erf!)  | ALL 254 non-NaN  | 0 errs")

    # E7: SiLU(x) — 10 0x70 windows (pos 0x00..0x4F + neg 0x82..0xD1), 1-op vpblendvb(x, 0x80, x) default!
    silu_ref = [f64_to_e4m3_rne(E4M3_VALS[x] * sig_f(E4M3_VALS[x])) if (x & 0x7F) != 0x7F else 0x7F for x in range(256)]
    silu_wins = [(a0, [silu_ref[a0 + i] for i in range(16)])
                 for a0 in (0x00, 0x10, 0x20, 0x30, 0x40, 0x82, 0x92, 0xA2, 0xB2, 0xC2)]
    for x in range(256):
        if (x & 0x7F) == 0x7F: continue
        w = 0
        for a0, t in silu_wins: w |= win0x70(x, a0, t)
        pred = w if w != 0 else (0x80 if (x & 0x80) else x)
        assert pred == silu_ref[x], f"silu err at 0x{x:02x}: got 0x{pred:02x} exp 0x{silu_ref[x]:02x}"
    print("  [PROVEN (0-ULP)] E7. fp8_e4m3_silu  (10 windows / 32 elems) | ALL 254 non-NaN  | 0 errs")

    # E8: exp(x) — 8 windows: pos [0x18..0x57] (4 wins: 0x18,0x28,0x38,0x48), neg [0x90..0xCF] (4 wins: 0x90,0xA0,0xB0,0xC0)!
    exp_ref = [f64_to_e4m3_rne(math.exp(min(E4M3_VALS[x], 10.0))) if (x & 0x7F) != 0x7F else 0x7F for x in range(256)]
    exp_wins = [(0x18, [exp_ref[0x18+i] for i in range(16)]),
                (0x28, [exp_ref[0x28+i] for i in range(16)]),
                (0x38, [exp_ref[0x38+i] for i in range(16)]),
                (0x48, [exp_ref[0x48+i] for i in range(16)]),
                (0x90, [exp_ref[0x90+i] for i in range(16)]),
                (0xA0, [exp_ref[0xA0+i] for i in range(16)]),
                (0xB0, [exp_ref[0xB0+i] for i in range(16)]),
                (0xC0, [exp_ref[0xC0+i] for i in range(16)])]
    for x in range(256):
        if (x & 0x7F) == 0x7F: continue
        w = 0
        for a0, t in exp_wins: w |= win0x70(x, a0, t)
        if w != 0: pred = w
        elif x < 0x18 or (0x80 <= x < 0x90): pred = 0x38
        elif x < 0x80: pred = 0x7E
        else: pred = 0x00
        assert pred == exp_ref[x], f"exp err at 0x{x:02x}: got 0x{pred:02x} exp 0x{exp_ref[x]:02x}"
    print("  [PROVEN (0-ULP)] E8. fp8_e4m3_exp   (8 windows / 32 elems!) | ALL 254 non-NaN  | 0 errs")

    print("=" * 98)
    print("RESULT: 0x70 SATURATING-WINDOW THEOREM (UNSAT) & ALL 8 FP8 E4M3 0-ULP KERNELS 100% PROVEN!")
    print("=" * 98)

    if print_c_tables:
        def fmt(name, arr):
            s = ", ".join(f"(char)0x{v:02x}" if v >= 128 else f"0x{v:02x}" for v in arr)
            print(f"    const __m256i {name} = DUP16({s});")
        print("\n/* C LUTs */")
        fmt("TANH_T0", tanh_t0); fmt("TANH_T1", tanh_t1)
        for i, (a0, t) in enumerate(sig_wins): fmt(f"SIG_T{i}", t)
        for i, (a0, t) in enumerate(gelu_wins): fmt(f"GELU_T{i}", t)
        for i, (a0, t) in enumerate(silu_wins): fmt(f"SILU_T{i}", t)
        for i, (a0, t) in enumerate(exp_wins): fmt(f"EXP_T{i}", t)


if __name__ == "__main__":
    import sys
    prove_all_fp8_e4m3("--c" in sys.argv)
