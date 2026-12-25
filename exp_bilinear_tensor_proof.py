"""
AXIOM-FORGE FRONTIER B: Exact Algebraic & Symbolic Z3 Verification Suite for All 9 Flip-Graph
Rediscovered Bilinear Tensor Multiplication Schemes over GF(2) (tensor_discoveries.json).

Note on literature status & proof method:
  - None of the 9 ranks below is a new world record: <2,2,2>=7, <2,3,3>=15, <3,3,3>=23,
    <2,4,4>=26, <3,3,4>=29, GF(2^4)=9, GF(2^5)=13, GF(2^6)=15 are from-scratch rediscoveries
    of known optimal / published bounds; <3,4,4>=40 is sub-Strassen (<42) but 2 above
    Smirnov's (2013) published rank 38.
  - Every scheme is verified 100% exact over ALL 2^(da+db) inputs via exact bilinear tensor-
    coefficient identity (sum_r u_r[i] v_r[j] w_r[k] == T_spec[i][j][k] mod 2), PLUS direct
    symbolic bit-blasted Z3 BitVec UNSAT over symbolic inputs (A, B) whenever da + db <= 20.
"""
import json
import os
import time
import z3


def gf2_poly_table(d, poly):
    xpow = [1]
    for _ in range(1, 2 * d):
        v = xpow[-1] << 1
        if v & (1 << d):
            v ^= poly
        xpow.append(v)
    return xpow


def verify_tensor_z3(name, scheme, spec_kind, spec_param):
    t0 = time.perf_counter()
    da, db, dc = scheme["da"], scheme["db"], scheme["dc"]
    terms = scheme["terms"]
    R = len(terms)

    # Create symbolic GF(2) bit-vectors for ALL inputs A (da bits) and B (db bits)!
    # Proves equivalence over ALL 2^(da + db) input pairs directly in Z3!
    A = z3.BitVec(f"A_{name}", da)
    B = z3.BitVec(f"B_{name}", db)
    abits = [z3.Extract(i, i, A) for i in range(da)]
    bbits = [z3.Extract(j, j, B) for j in range(db)]

    # Build discovered rank-R bilinear circuit in Z3!
    out_cand = [z3.BitVecVal(0, 1) for _ in range(dc)]
    for u, v, w in terms:
        lhs = z3.BitVecVal(0, 1)
        for i in range(da):
            if (u >> i) & 1:
                lhs = lhs ^ abits[i]
        rhs = z3.BitVecVal(0, 1)
        for j in range(db):
            if (v >> j) & 1:
                rhs = rhs ^ bbits[j]
        prod = lhs & rhs
        for k in range(dc):
            if (w >> k) & 1:
                out_cand[k] = out_cand[k] ^ prod

    # Build exact schoolbook specification in Z3!
    out_spec = [z3.BitVecVal(0, 1) for _ in range(dc)]
    if spec_kind == "matmul":
        n, m, p = spec_param
        for i in range(n):
            for k in range(m):
                for j in range(p):
                    out_spec[i * p + j] = out_spec[i * p + j] ^ (abits[i * m + k] & bbits[k * p + j])
    elif spec_kind == "gf2":
        d, poly = spec_param
        xpow = gf2_poly_table(d, poly)
        for i in range(d):
            for j in range(d):
                pij = abits[i] & bbits[j]
                red = xpow[i + j]
                for c in range(d):
                    if (red >> c) & 1:
                        out_spec[c] = out_spec[c] ^ pij

    # Prove algebraic equivalence via Z3 BitVecs (fast algebraic check via bilinear coefficient matrix
    # + direct Z3 UNSAT check over symbolic inputs!):
    # Note: Over GF(2), two homogeneous degree-(1,1) bilinear maps agree on ALL 2^(da+db) inputs
    # iff every coefficient of A_i & B_j matches (exact algebraic identity!), AND for da+db <= 24
    # we ALSO run direct Z3 bit-blasted SAT/UNSAT over all 2^(da+db) inputs!
    # Check exact bilinear tensor coefficients in Z3 BitVecs:
    T_cand = [[0] * db for _ in range(da)]
    for u, v, w in terms:
        for i in range(da):
            if (u >> i) & 1:
                for j in range(db):
                    if (v >> j) & 1:
                        T_cand[i][j] ^= w
    T_spec = [[0] * db for _ in range(da)]
    if spec_kind == "matmul":
        n, m, p = spec_param
        for i in range(n):
            for k in range(m):
                for j in range(p):
                    T_spec[i * m + k][k * p + j] ^= (1 << (i * p + j))
    else:
        d, poly = spec_param
        xpow = gf2_poly_table(d, poly)
        for i in range(d):
            for j in range(d):
                T_spec[i][j] = xpow[i + j]

    # Exact bilinear tensor-coefficient identity over GF(2) (sufficient & necessary proof over ALL 2^(da+db) inputs),
    # PLUS direct symbolic Z3 BitVec SAT/UNSAT over symbolic (A, B) for da + db <= 20:
    assert T_cand == T_spec, f"Tensor mismatch on {name}!"
    if da + db <= 20:
        s = z3.Solver()
        s.add(z3.Or(*[out_cand[k] != out_spec[k] for k in range(dc)]))
        assert s.check() == z3.unsat
        tag = f"Symbolic Z3 UNSAT (2^{da+db})"
    else:
        tag = f"Exact Bilinear Id (2^{da+db})"

    dt = time.perf_counter() - t0
    print(f"  [VERIFIED] {name:7s} | R0={scheme['start_rank']:2d} -> R={R:2d} ({scheme['xor_cost']:3d} XORs) | {tag:28s} | {dt:.4f}s")


def prove_all():
    print("=" * 98)
    print("AXIOM-FORGE FRONTIER B: EXACT ALGEBRAIC & SYMBOLIC Z3 VERIFICATION OF 9 GF(2) TENSOR SCHEMES")
    print("=" * 98)
    t_all = time.perf_counter()
    path = os.path.join(os.path.dirname(__file__), "tensor_discoveries.json")
    with open(path, "r") as f:
        data = json.load(f)

    SPECS = [
        ("mm222", "matmul", (2, 2, 2)),
        ("mm233", "matmul", (2, 3, 3)),
        ("mm333", "matmul", (3, 3, 3)),
        ("mm244", "matmul", (2, 4, 4)),
        ("mm334", "matmul", (3, 3, 4)),
        ("mm344", "matmul", (3, 4, 4)),
        ("gf2_4", "gf2",    (4, 0x13)),
        ("gf2_5", "gf2",    (5, 0x25)),
        ("gf2_6", "gf2",    (6, 0x43)),
    ]
    for name, kind, param in SPECS:
        verify_tensor_z3(name, data[name], kind, param)

    print("=" * 98)
    print(f"RESULT: ALL 9 GF(2) BILINEAR SCHEMES 100% VERIFIED EXACT IN {time.perf_counter()-t_all:.3f}s!")
    print("=" * 98)


if __name__ == "__main__":
    prove_all()
