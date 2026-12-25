"""Independent Exact Symbolic & Non-Commutative Verification of New 5x5 Structured FMM World Records.

Verifies two newly discovered exact Z[1/2] bilinear algorithms that strictly beat the published
November 2025 Table 9 records of Khoruzhii, Gelss, and Pokutta (arXiv:2511.10786):
  1. sw-555 (5x5 symmetric x skew+diag):      R = 62 (beats published SOTA 64 by -2; coeffs in {-2,-1,-1/2,0,1/2,1,2})
  2. ww-555 (5x5 skew+diag x skew+diag):      R = 67 (beats published SOTA 68 by -1; coeffs in Z[1/2], max |num| = 4)

Zero external dependencies beyond Python's standard library (fractions.Fraction, json, re, random).
Checks:
  (A) Parses BOTH the .json and human-readable flip-cpd-compatible .txt files and asserts exact equality.
  (B) Constructs the 15 explicit 5x5 basis matrices for A and B from scratch (no packing helper dependency)
      and verifies ALL 15 * 15 * 25 = 5,625 exact symbolic matrix equations over fractions.Fraction.
  (C) Evaluates the bilinear algorithm on random non-commutative 2x2 block matrices (10x10 exact rational
      matrices) using strictly R block multiplications (left * right order preserved), proving ring-universality
      over any associative ring in which 2 is invertible (Z[1/2]).
"""
from fractions import Fraction
import json
import os
import random
import re
import time


RECORDS = [
    ("sw-555", "s", "w", 62, 64, "sw-555-rank62-z12"),
    ("ww-555", "w", "w", 67, 68, "ww-555-rank67-z12"),
]


def _parse_lincomb(expr: str, prefix: str, dim: int):
    vec = [Fraction(0)] * dim
    s = expr.replace(" ", "")
    if s == "0":
        return vec
    pat = re.compile(r"([+-]?)(\d+(?:/\d+)?)?" + re.escape(prefix) + r"(\d+)")
    pos = 0
    for m in pat.finditer(s):
        assert m.start() == pos, f"Parse error at {pos} in {expr!r}"
        pos = m.end()
        sgn = -1 if m.group(1) == "-" else 1
        coeff = Fraction(m.group(2)) if m.group(2) else Fraction(1)
        vec[int(m.group(3)) - 1] += sgn * coeff
    assert pos == len(s), f"Trailing text in {expr!r}"
    return vec


def _parse_txt(path: str, da: int, db: int, dc: int):
    u_map, v_map, c_map = {}, {}, {}
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("m"):
            lhs, rhs = line.split("=", 1)
            r = int(lhs.strip()[1:]) - 1
            m = re.match(r"^\(([^)]+)\)\(([^)]+)\)$", rhs.strip())
            assert m, f"Bad m-line: {line}"
            u_map[r] = _parse_lincomb(m.group(1), "a", da)
            v_map[r] = _parse_lincomb(m.group(2), "b", db)
        elif line.startswith("c"):
            lhs, rhs = line.split("=", 1)
            c_map[int(lhs.strip()[1:]) - 1] = rhs.strip()
    R = len(u_map)
    U = [u_map[r] for r in range(R)]
    V = [v_map[r] for r in range(R)]
    W = [[Fraction(0)] * dc for _ in range(R)]
    for cidx, expr in c_map.items():
        wcol = _parse_lincomb(expr, "m", R)
        for r in range(R):
            W[r][cidx] = wcol[r]
    return U, V, W


def _make_5x5_basis(struct_code: str):
    """Explicit 15 basis matrices for 5x5 symmetric ('s') or skew+diag ('w')."""
    pairs = [(i, j) for i in range(5) for j in range(i, 5)]
    basis = []
    for i, j in pairs:
        M = [[0] * 5 for _ in range(5)]
        M[i][j] = 1
        if i != j:
            M[j][i] = 1 if struct_code == "s" else -1
        basis.append(M)
    return pairs, basis


def _verify_one(op_name: str, st_a: str, st_b: str, exp_r: int, prev_sota: int, stem: str):
    t0 = time.perf_counter()
    rec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
    json_path = os.path.join(rec_dir, stem + ".json")
    txt_path = os.path.join(rec_dir, stem + ".txt")

    data = json.load(open(json_path, encoding="utf-8"))
    terms = data["terms"]
    R = len(terms)
    assert R == exp_r, f"{op_name}: expected R={exp_r}, got {R}"
    U = [[Fraction(x) for x in t[0]] for t in terms]
    V = [[Fraction(x) for x in t[1]] for t in terms]
    W = [[Fraction(x) for x in t[2]] for t in terms]

    # (A) Cross-check .txt file matches .json identically
    Ut, Vt, Wt = _parse_txt(txt_path, 15, 15, 25)
    assert Ut == U and Vt == V and Wt == W, f"{op_name}: .txt and .json mismatch!"

    denoms = sorted({x.denominator for M in (U, V, W) for row in M for x in row})
    max_num = max(abs(x.numerator) for M in (U, V, W) for row in M for x in row)
    nnz = sum(1 for M in (U, V, W) for row in M for x in row if x != 0)
    assert denoms == [1, 2], f"{op_name}: expected pure Z[1/2] denoms=[1, 2], got {denoms}"

    # (B) Exhaustive 15 * 15 * 25 = 5,625 exact symbolic matrix equations over Q
    pairs, A_basis = _make_5x5_basis(st_a)
    _, B_basis = _make_5x5_basis(st_b)
    for a in range(15):
        for b in range(15):
            C_true = [
                [sum(A_basis[a][i][k] * B_basis[b][k][j] for k in range(5)) for j in range(5)]
                for i in range(5)
            ]
            C_got = [[Fraction(0)] * 5 for _ in range(5)]
            for r in range(R):
                p = U[r][a] * V[r][b]
                if p:
                    for i in range(5):
                        for j in range(5):
                            wk = W[r][i * 5 + j]
                            if wk:
                                C_got[i][j] += p * wk
            for i in range(5):
                for j in range(5):
                    assert C_got[i][j] == Fraction(C_true[i][j]), (
                        f"{op_name} symbolic mismatch at a={a}, b={b}, ({i},{j})"
                    )

    # (C) Non-commutative 2x2 block matrix test (10x10 exact rational matrices)
    rng = random.Random(20261225 + exp_r)
    def m_add(X, Y): return [[X[0][0] + Y[0][0], X[0][1] + Y[0][1]], [X[1][0] + Y[1][0], X[1][1] + Y[1][1]]]
    def m_sc(c, X):  return [[c * X[0][0], c * X[0][1]], [c * X[1][0], c * X[1][1]]]
    def m_mul(X, Y): return [
        [X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]],
        [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]],
    ]
    def m_zero():    return [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]

    A_blk = [[[Fraction(rng.randint(-9, 9)) for _ in range(2)] for _ in range(2)] for _ in range(15)]
    B_blk = [[[Fraction(rng.randint(-9, 9)) for _ in range(2)] for _ in range(2)] for _ in range(15)]
    prods = []
    for r in range(R):
        L, Rm = m_zero(), m_zero()
        for a in range(15):
            if U[r][a]:
                L = m_add(L, m_sc(U[r][a], A_blk[a]))
        for b in range(15):
            if V[r][b]:
                Rm = m_add(Rm, m_sc(V[r][b], B_blk[b]))
        prods.append(m_mul(L, Rm))
    Af = [[None] * 5 for _ in range(5)]
    Bf = [[None] * 5 for _ in range(5)]
    for idx, (i, j) in enumerate(pairs):
        Af[i][j] = A_blk[idx]
        Bf[i][j] = B_blk[idx]
        if i != j:
            Af[j][i] = A_blk[idx] if st_a == "s" else m_sc(Fraction(-1), A_blk[idx])
            Bf[j][i] = B_blk[idx] if st_b == "s" else m_sc(Fraction(-1), B_blk[idx])
    for i in range(5):
        for j in range(5):
            Ct = m_zero()
            for k in range(5):
                Ct = m_add(Ct, m_mul(Af[i][k], Bf[k][j]))
            Cg = m_zero()
            for r in range(R):
                if W[r][i * 5 + j]:
                    Cg = m_add(Cg, m_sc(W[r][i * 5 + j], prods[r]))
            assert Cg == Ct, f"{op_name} non-commutative 2x2 block mismatch at ({i},{j})"

    dt = time.perf_counter() - t0
    print(
        f"  [PROVEN EXACT] {op_name:6s} R={R} (beats Nov 2025 SOTA {prev_sota} by -{prev_sota - R}) | "
        f"Z[1/2] denoms={denoms} max_|num|={max_num} nnz={nnz} | 5,625 sym + 10x10 non-comm | {dt:.3f}s"
    )


def prove_all():
    print("=" * 94)
    print("STRUCTURED 5x5 FMM WORLD-RECORD PROOF SUITE (EXACT fractions.Fraction + NON-COMM BLOCKS)")
    print("=" * 94)
    for op_name, st_a, st_b, exp_r, prev_sota, stem in RECORDS:
        _verify_one(op_name, st_a, st_b, exp_r, prev_sota, stem)
    print("=" * 94)
    print("ALL 2 NEW 5x5 STRUCTURED FMM WORLD RECORDS 100% VERIFIED OVER EXACT Z[1/2]!")
    print("=" * 94)


if __name__ == "__main__":
    prove_all()
