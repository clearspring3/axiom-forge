"""Independent Exact Symbolic & Non-Commutative Verification of Structured FMM Records (n=5, n=6, n=7).

Verifies eight newly discovered exact bilinear schemes over Z / Z[1/2] / Q:
  1. wt-666 (6x6 skew+diag x skew+diag^T -> sym): R = 71 over exact Q (beats flip-cpd#1 CUDA SOTA 77 by -6; schoolbook 126)
  2. kt-666 (6x6 skew x skew^T -> sym):           R = 55 over exact Q (first published kt-666; schoolbook 90)
  3. us-666 (6x6 upper-tri x sym -> gen):         R = 89 over exact Q (first published us-666; denoms=[1,3], max_|num|=3; schoolbook 126)
  4. uk-666 (6x6 upper-tri x skew -> gen):        R = 99 over exact Q (first published uk-666; schoolbook 105)
  5. ut-777 (7x7 upper-tri x upper-tri^T -> sym): R = 75 over pure Z  (first published n=7; coeffs in {-1,0,+1}; schoolbook 84)
  6. uu-777 (7x7 upper-tri x upper-tri -> tri):   R = 74 over pure Z  (first published n=7; coeffs in {-1,0,+1}; schoolbook 84)
  7. sw-555 (5x5 sym x skew+diag -> gen):         R = 62 over exact Z[1/2] (beats arXiv:2511.10786 Table 9 SOTA 64 by -2; coeffs in {-2,-1,-1/2,0,1/2,1,2})
  8. ww-555 (5x5 skew+diag x skew+diag -> gen):   R = 67 over exact Z[1/2] (beats arXiv:2511.10786 Table 9 SOTA 68 by -1; denoms=[1,2])

Zero external dependencies beyond Python's standard library (fractions.Fraction, json, re, random).
For EVERY record, verifies:
  (A) Both .json and human-readable flip-cpd-compatible .txt files parse identically.
  (B) Exhaustive exact symbolic matrix verification across ALL da * db * dc basis products over fractions.Fraction
      (constructed directly from explicit n x n basis matrices, with zero dependency on tensor-packing helpers).
  (C) Non-commutative 2x2 block matrix verification (10x10 for n=5, 12x12 for n=6, 14x14 for n=7) using strictly R block
      multiplications with left * right order preserved, proving ring-universality.
"""
from fractions import Fraction
import json
import os
import random
import re
import time


# (op_name, n, st_a, st_b, is_t_op, exp_r, baseline_note, stem)
RECORDS = [
    ("wt-666", 6, "w", "w", True,  71, "beats flip-cpd#1 SOTA 77 by -6",  "wt-666-rank71-q"),
    ("kt-666", 6, "k", "k", True,  55, "first kt-666 (schoolbook 90)",    "kt-666-rank55-q"),
    ("us-666", 6, "u", "s", False, 89, "first us-666 (schoolbook 126)",   "us-666-rank89-q"),
    ("uk-666", 6, "u", "k", False, 99, "first uk-666 (schoolbook 105)",   "uk-666-rank99-q"),
    ("ut-777", 7, "u", "u", True,  75, "first ut-777 (schoolbook 84)",    "ut-777-rank75-z"),
    ("uu-777", 7, "u", "u", False, 74, "first uu-777 (schoolbook 84)",    "uu-777-rank74-z"),
    ("sw-555", 5, "s", "w", False, 62, "beats Table 9 SOTA 64 by -2",     "sw-555-rank62-z12"),
    ("ww-555", 5, "w", "w", False, 67, "beats Table 9 SOTA 68 by -1",     "ww-555-rank67-z12"),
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


def _make_nxn_basis(n: int, struct_code: str):
    """Explicit basis matrices for n x n upper-tri ('u'), symmetric ('s'), skew+diag ('w'), or skew ('k')."""
    if struct_code == "k":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pairs = [(i, j) for i in range(n) for j in range(i, n)]
    basis = []
    for i, j in pairs:
        M = [[0] * n for _ in range(n)]
        M[i][j] = 1
        if i != j and struct_code != "u":
            M[j][i] = 1 if struct_code == "s" else -1
        basis.append(M)
    return pairs, basis


def _verify_one(op_name: str, n: int, st_a: str, st_b: str, is_t: bool, exp_r: int, note: str, stem: str):
    t0 = time.perf_counter()
    rec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
    json_path = os.path.join(rec_dir, stem + ".json")
    txt_path = os.path.join(rec_dir, stem + ".txt")

    data = json.load(open(json_path, encoding="utf-8"))
    terms = data["terms"]
    R = len(terms)
    assert R == exp_r, f"{op_name}: expected R={exp_r}, got {R}"

    pairs_a, A_basis = _make_nxn_basis(n, st_a)
    pairs_b, B_basis = _make_nxn_basis(n, st_b)
    packed_out = is_t or (st_a == "u" and st_b == "u")
    out_pairs = [(i, k) for i in range(n) for k in range(i, n)] if packed_out else [(i, k) for i in range(n) for k in range(n)]
    da, db, dc = len(A_basis), len(B_basis), len(out_pairs)

    U = [[Fraction(x) for x in t[0]] for t in terms]
    V = [[Fraction(x) for x in t[1]] for t in terms]
    W = [[Fraction(x) for x in t[2]] for t in terms]

    # (A) Cross-check .txt file matches .json identically
    Ut, Vt, Wt = _parse_txt(txt_path, da, db, dc)
    assert Ut == U and Vt == V and Wt == W, f"{op_name}: .txt and .json mismatch!"

    denoms = sorted({x.denominator for M in (U, V, W) for row in M for x in row})
    max_num = max(abs(x.numerator) for M in (U, V, W) for row in M for x in row)
    nnz = sum(1 for M in (U, V, W) for row in M for x in row if x != 0)

    # (B) Exhaustive exact symbolic verification across ALL da * db * dc matrix equations
    for a in range(da):
        for b in range(db):
            active = [(r, U[r][a] * V[r][b]) for r in range(R) if U[r][a] != 0 and V[r][b] != 0]
            for cidx, (i, k) in enumerate(out_pairs):
                if is_t:
                    expected = sum(A_basis[a][i][j] * B_basis[b][k][j] for j in range(n))
                else:
                    expected = sum(A_basis[a][i][j] * B_basis[b][j][k] for j in range(n))
                got = Fraction(0)
                for r, p in active:
                    wk = W[r][cidx]
                    if wk:
                        got += p * wk
                assert got == Fraction(expected), f"{op_name} symbolic mismatch at a={a}, b={b}, out=({i},{k})"

    # (C) Non-commutative 2x2 block matrix verification (10x10 / 12x12 / 14x14 exact rational matrices)
    rng = random.Random(20261225 + exp_r * 17 + n)
    def m_add(X, Y): return [[X[0][0] + Y[0][0], X[0][1] + Y[0][1]], [X[1][0] + Y[1][0], X[1][1] + Y[1][1]]]
    def m_sc(c, X):  return [[c * X[0][0], c * X[0][1]], [c * X[1][0], c * X[1][1]]]
    def m_mul(X, Y): return [
        [X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]],
        [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]],
    ]
    def m_zero():    return [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]

    A_blk = [[[Fraction(rng.randint(-7, 7)) for _ in range(2)] for _ in range(2)] for _ in range(da)]
    B_blk = [[[Fraction(rng.randint(-7, 7)) for _ in range(2)] for _ in range(2)] for _ in range(db)]
    prods = []
    for r in range(R):
        L, Rm = m_zero(), m_zero()
        for a in range(da):
            if U[r][a]:
                L = m_add(L, m_sc(U[r][a], A_blk[a]))
        for b in range(db):
            if V[r][b]:
                Rm = m_add(Rm, m_sc(V[r][b], B_blk[b]))
        prods.append(m_mul(L, Rm))

    Af = [[m_zero() for _ in range(n)] for _ in range(n)]
    Bf = [[m_zero() for _ in range(n)] for _ in range(n)]
    for idx, (i, j) in enumerate(pairs_a):
        Af[i][j] = A_blk[idx]
        if i != j and st_a != "u":
            Af[j][i] = A_blk[idx] if st_a == "s" else m_sc(Fraction(-1), A_blk[idx])
    for idx, (i, j) in enumerate(pairs_b):
        Bf[i][j] = B_blk[idx]
        if i != j and st_b != "u":
            Bf[j][i] = B_blk[idx] if st_b == "s" else m_sc(Fraction(-1), B_blk[idx])

    for cidx, (i, k) in enumerate(out_pairs):
        Ct = m_zero()
        for j in range(n):
            Ct = m_add(Ct, m_mul(Af[i][j], Bf[k][j] if is_t else Bf[j][k]))
        Cg = m_zero()
        for r in range(R):
            if W[r][cidx]:
                Cg = m_add(Cg, m_sc(W[r][cidx], prods[r]))
        assert Cg == Ct, f"{op_name} non-commutative 2x2 block mismatch at ({i},{k})"

    dt = time.perf_counter() - t0
    ring = "Z" if denoms == [1] else ("Z[1/2]" if all((x & (x - 1)) == 0 for x in denoms) else "Q")
    print(
        f"  [PROVEN EXACT] {op_name:6s} R={R:2d} ({note:32s}) | "
        f"{ring:6s} max_d={max(denoms):2d} max_|num|={max_num:2d} nnz={nnz:4d} | {da*db*dc:6,} sym + {2*n}x{2*n} non-comm | {dt:.3f}s"
    )


def prove_all():
    print("=" * 116)
    print("STRUCTURED FMM (n=5, n=6, n=7) RECORD PROOF SUITE (EXACT fractions.Fraction + NON-COMM BLOCK MATRICES)")
    print("=" * 116)
    for rec in RECORDS:
        _verify_one(*rec)
    print("=" * 116)
    print("ALL 8 STRUCTURED FMM RECORDS (wt6=71, kt6=55, us6=89, uk6=99, ut7=75, uu7=74, sw5=62, ww5=67) 100% VERIFIED EXACT!")
    print("=" * 116)


if __name__ == "__main__":
    prove_all()
