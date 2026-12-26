"""
AXIOM-FORGE: Exhaustive Zero-Dependency Formal Verification of Live Dec 2026 QArena #1 Records.

Verifies ALL 10 QArena records in `records/qarena_constadd/` and `records/qarena_andcount/`:
  1. 9 `constadd` quantum constant-addition circuits (unconditional and controlled, a=1 and a=3):
     - Simulates every single gate (`X`, `CX`, `CCX`, `MX`, `RZ`, `PZ`, `PCZ`, `Z`, `CZ`)
       using exact arbitrary-precision bitmasks across ALL 2^n (or 2^(n+1)) computational basis states
       simultaneously (9,449,600 total basis states across all 9 circuits!).
     - Verifies exact output register `(x + c) mod 2^n` (or `(x + q*c) mod 2^n`), untouched control,
       all ancillas returned to |0> (and unmeasured / reset), AND that the global phase vector AND
       every individual `MX` measurement-outcome phase polynomial is identically constant (`all-0` or `all-1`).
  2. 1 `andcount/mult-7` binary field GF(2^7) (mod x^7 + x + 1) bilinear multiplication scheme (r = 21):
     - Exhaustively verifies `W * ((U*a) & (V*b)) == (a * b) mod (x^7 + x + 1)` across ALL
       128 * 128 = 16,384 field-element pairs, and verifies exact naive XOR count (137).

Zero external dependencies (pure Python standard library only). Runs in ~1 second.
"""
import json
import os
import time


CONSTADD_RECORDS = [
    # (filename, n, const, controlled, max_anc, exp_ccx, exp_ops, qarena_prev_str)
    ("add20-d6b5b-a1.json",  20, 0xD6B5B, False, 1, 170, 697, "192 CCX, 348 ops (-22 CCX)"),
    ("cadd06-2b-a3.json",     6, 0x2B,    True,  3,   6,  49, "9 CCX, 67 ops (-3 CCX, -18 ops)"),
    ("add12-9b7-a3.json",    12, 0x9B7,   False, 3,  17,  88, "17 CCX, 90 ops (-2 ops tiebreak)"),
    ("cadd12-9b7-a3.json",   12, 0x9B7,   True,  3,  20, 138, "23 CCX, 123 ops (-3 CCX)"),
    ("add20-a308d-a3.json",  20, 0xA308D, False, 3,  41, 195, "43 CCX, 195 ops (-2 CCX)"),
    ("add20-e638d-a3.json",  20, 0xE638D, False, 3,  41, 196, "43 CCX, 199 ops (-2 CCX, -3 ops)"),
    ("cadd20-d6b5b-a3.json", 20, 0xD6B5B, True,  3,  44, 309, "47 CCX, 236 ops (-3 CCX)"),
    ("cadd20-a308d-a3.json", 20, 0xA308D, True,  3,  44, 276, "47 CCX, 209 ops (-3 CCX)"),
    ("cadd20-e638d-a3.json", 20, 0xE638D, True,  3,  44, 275, "47 CCX, 192 ops (-3 CCX)"),
]


def _make_input_masks(n_in):
    """Build exact 2^n_in-bit integer bitmasks for each input bit b in 0..n_in-1 in O(n_in) ops."""
    N = 1 << n_in
    all1 = (1 << N) - 1
    masks = []
    for b in range(n_in):
        # Bit i has value ((i >> b) & 1): block of 2^b zeros followed by 2^b ones, tiled to N bits.
        m = ((1 << (1 << b)) - 1) << (1 << b)
        step = 1 << (b + 1)
        while step < N:
            m |= m << step
            step <<= 1
        masks.append(m)
    return all1, masks


def verify_constadd_exact(data, n, const, controlled=False, max_anc=None):
    """100%-exhaustive bitmask verifier over ALL 2^n (or 2^(n+1)) inputs and ALL MX/PZ/PCZ phases."""
    anc = data["ancillas"]
    ops = data["ops"]
    if not isinstance(anc, int) or anc < 0:
        return False, f"invalid ancillas={anc}", {}
    if max_anc is not None and anc > max_anc:
        return False, f"ancillas {anc} > max {max_anc}", {}

    n_in = n + (1 if controlled else 0)
    n_wires = n_in + anc
    ALL1, in_masks = _make_input_masks(n_in)

    wires = list(in_masks) + [0] * anc
    measured = [False] * n_wires
    phases = []
    global_phase = 0
    toffoli = 0

    for step, op in enumerate(ops):
        g = op[0]
        if g == "X":
            t = op[1]
            if not (0 <= t < n_wires) or measured[t]:
                return False, f"step {step}: invalid X {op}", {}
            wires[t] ^= ALL1
        elif g == "CX":
            c, t = op[1], op[2]
            if c == t or not (0 <= c < n_wires and 0 <= t < n_wires) or measured[c] or measured[t]:
                return False, f"step {step}: invalid CX {op}", {}
            wires[t] ^= wires[c]
        elif g == "CCX":
            c1, c2, t = op[1], op[2], op[3]
            if len({c1, c2, t}) != 3 or not all(0 <= w < n_wires for w in (c1, c2, t)):
                return False, f"step {step}: invalid CCX {op}", {}
            if measured[c1] or measured[c2] or measured[t]:
                return False, f"step {step}: CCX on measured wire {op}", {}
            wires[t] ^= (wires[c1] & wires[c2])
            toffoli += 1
        elif g == "MX":
            a = op[1]
            if not (n_in <= a < n_wires) or measured[a]:
                return False, f"step {step}: invalid MX {op}", {}
            phases.append(wires[a])
            measured[a] = True
            wires[a] = 0
        elif g == "RZ":
            a = op[1]
            if not (n_in <= a < n_wires) or not measured[a]:
                return False, f"step {step}: invalid RZ {op}", {}
            measured[a] = False
            wires[a] = 0
        elif g == "PZ":
            t, mlist, par = op[1], op[2], op[3]
            if not (0 <= t < n_wires) or measured[t] or par not in (0, 1):
                return False, f"step {step}: invalid PZ {op}", {}
            wt = wires[t]
            for m in mlist:
                if not (0 <= m < len(phases)):
                    return False, f"step {step}: bad measurement index {m}", {}
                phases[m] ^= wt
            if par == 0:
                global_phase ^= wt
        elif g == "PCZ":
            c1, c2, mlist, par = op[1], op[2], op[3], op[4]
            if c1 == c2 or not (0 <= c1 < n_wires and 0 <= c2 < n_wires) or measured[c1] or measured[c2] or par not in (0, 1):
                return False, f"step {step}: invalid PCZ {op}", {}
            prod = wires[c1] & wires[c2]
            for m in mlist:
                if not (0 <= m < len(phases)):
                    return False, f"step {step}: bad measurement index {m}", {}
                phases[m] ^= prod
            if par == 0:
                global_phase ^= prod
        elif g == "Z":
            t = op[1]
            if not (0 <= t < n_wires) or measured[t]:
                return False, f"step {step}: invalid Z {op}", {}
            global_phase ^= wires[t]
        elif g == "CZ":
            c1, c2 = op[1], op[2]
            if c1 == c2 or not (0 <= c1 < n_wires and 0 <= c2 < n_wires) or measured[c1] or measured[c2]:
                return False, f"step {step}: invalid CZ {op}", {}
            global_phase ^= (wires[c1] & wires[c2])
        else:
            return False, f"step {step}: unknown gate {g}", {}

    # Compute exact bit-sliced expected output (x + q*const) mod 2^n over ALL 2^n_in inputs!
    q_mask = in_masks[n] if controlled else ALL1
    carry = 0
    for b in range(n):
        kb = q_mask if ((const >> b) & 1) else 0
        xb = in_masks[b]
        exp_b = xb ^ kb ^ carry
        carry = (xb & kb) | (carry & (xb ^ kb))
        if wires[b] != exp_b:
            return False, f"data wire {b} mismatch", {}

    if controlled and wires[n] != in_masks[n]:
        return False, "control wire modified", {}

    for a in range(n_in, n_wires):
        if measured[a]:
            return False, f"ancilla {a} left measured (missing RZ)", {}
        if wires[a] != 0:
            return False, f"ancilla {a} not returned to |0>", {}

    if global_phase not in (0, ALL1):
        return False, "global_phase is non-constant", {}
    for m, ph in enumerate(phases):
        if ph not in (0, ALL1):
            return False, f"MX outcome m={m} has non-constant residual phase", {}

    return True, "PASS", {
        "toffoli": toffoli,
        "gates": len(ops),
        "ancillas": anc,
        "mx": len(phases),
        "states": 1 << n_in,
    }


def verify_andcount_gf2m(data, m, mod_poly):
    """Exhaustively verify GF(2^m) bilinear multiplication scheme across all 2^m x 2^m pairs."""
    assert data["m"] == m
    U_rows = data["U"]
    V_rows = data["V"]
    W_rows = data["W"]
    r = len(U_rows)
    assert len(V_rows) == r and len(W_rows) == m
    assert all(len(s) == m and set(s) <= {"0", "1"} for s in U_rows)
    assert all(len(s) == m and set(s) <= {"0", "1"} for s in V_rows)
    assert all(len(s) == r and set(s) <= {"0", "1"} for s in W_rows)

    # Convert bit-strings to integer masks (index j -> bit j)
    U_masks = [sum(((row[j] == "1") << j) for j in range(m)) for row in U_rows]
    V_masks = [sum(((row[j] == "1") << j) for j in range(m)) for row in V_rows]
    W_masks = [sum(((row[k] == "1") << k) for k in range(r)) for row in W_rows]

    def gf_mul(a, b):
        res = 0
        for i in range(m):
            if (b >> i) & 1:
                res ^= a << i
        for deg in range(2 * m - 2, m - 1, -1):
            if (res >> deg) & 1:
                res ^= mod_poly << (deg - m)
        return res

    # Precompute u_vec[a] and v_vec[b] bitmasks of length r
    N = 1 << m
    u_vec = [0] * N
    v_vec = [0] * N
    for x in range(N):
        um = 0
        vm = 0
        for k in range(r):
            if (U_masks[k] & x).bit_count() & 1:
                um |= (1 << k)
            if (V_masks[k] & x).bit_count() & 1:
                vm |= (1 << k)
        u_vec[x] = um
        v_vec[x] = vm

    for a in range(N):
        ua = u_vec[a]
        for b in range(N):
            p = ua & v_vec[b]
            got = 0
            for c in range(m):
                if (W_masks[c] & p).bit_count() & 1:
                    got |= (1 << c)
            exp = gf_mul(a, b)
            if got != exp:
                return False, f"mismatch at a={a}, b={b}: got {got}, exp {exp}", {}

    naive_xor = (
        sum(max(0, s.count("1") - 1) for s in U_rows)
        + sum(max(0, s.count("1") - 1) for s in V_rows)
        + sum(max(0, s.count("1") - 1) for s in W_rows)
    )
    return True, "PASS", {"rank": r, "naive_xor": naive_xor, "pairs": N * N}


def prove_all():
    base = os.path.dirname(os.path.abspath(__file__))
    c_dir = os.path.join(base, "records", "qarena_constadd")
    a_dir = os.path.join(base, "records", "qarena_andcount")

    print("=" * 94)
    print("29. QARENA LIVE DEC 2026 #1 RECORDS: 9 CONSTADD + GF(2^7) ANDCOUNT (EXHAUSTIVE PROOF)")
    print("=" * 94)
    t_all = time.perf_counter()
    total_states = 0

    for fn, n, const, ctrl, max_anc, exp_ccx, exp_ops, prev_str in CONSTADD_RECORDS:
        t0 = time.perf_counter()
        with open(os.path.join(c_dir, fn), "r", encoding="utf-8") as f:
            data = json.load(f)
        ok, msg, st = verify_constadd_exact(data, n, const, controlled=ctrl, max_anc=max_anc)
        dt = time.perf_counter() - t0
        assert ok, f"constadd verification FAILED on {fn}: {msg}"
        assert st["toffoli"] == exp_ccx, f"{fn}: expected {exp_ccx} CCX, got {st['toffoli']}"
        assert st["gates"] == exp_ops, f"{fn}: expected {exp_ops} ops, got {st['gates']}"
        total_states += st["states"]
        name = fn[:-5]
        print(
            f"  [PROVEN EXACT  ] constadd/{name:16s} | {st['toffoli']:3d} CCX, {st['gates']:3d} ops "
            f"| ALL 2^{n + (1 if ctrl else 0):<2d} + {st['mx']:2d} MX | {dt:.3f}s"
        )

    # Verify andcount/mult-7 (GF(2^7) mod 0x83 = x^7 + x + 1)
    t0 = time.perf_counter()
    with open(os.path.join(a_dir, "mult-7.json"), "r", encoding="utf-8") as f:
        gf7 = json.load(f)
    ok, msg, st = verify_andcount_gf2m(gf7, 7, 0x83)
    dt = time.perf_counter() - t0
    assert ok, f"andcount/mult-7 verification FAILED: {msg}"
    assert st["rank"] == 21 and st["naive_xor"] == 137
    print(
        f"  [PROVEN EXACT  ] andcount/mult-7           | r={st['rank']:2d}, xor={st['naive_xor']:3d}  "
        f"| ALL {st['pairs']:,} GF(2^7)^2 | {dt:.3f}s"
    )

    dt_all = time.perf_counter() - t_all
    print("=" * 94)
    print(
        f"ALL 10 QARENA #1 RECORDS 100% EXHAUSTIVELY VERIFIED "
        f"({total_states:,} quantum states + 16,384 GF(2^7)^2 pairs in {dt_all:.2f}s)!"
    )
    print("=" * 94)


if __name__ == "__main__":
    prove_all()
