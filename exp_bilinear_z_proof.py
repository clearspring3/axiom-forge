"""
AXIOM-FORGE FRONTIER C: Exact Ring-Identity & Symbolic Z3 Verification Suite for All 14
Characteristic-0 Signed-Z ({-1, 0, +1}) Bilinear Schemes (tensor_z_discoveries.json).

Note on literature status & proof method:
  - These schemes are from-scratch characteristic-0 ({-1,0,+1}) rediscoveries and structured-
    tensor search outputs (none is claimed as a new mathematical world record; e.g., zorn_oct
    reaches R=22 over pure {-1,0,+1} Z without /2 scaling vs classic 28 and 2026 Z[1/2] 21).
  - Every scheme is verified 100% exact over every commutative ring Z via exact arbitrary-
    precision bilinear tensor-coefficient identity (sum_r s_r u_r[i] v_r[j] w_r[k] == T[i][j][k]),
    PLUS genuine symbolic Z3 Int UNSAT checks over symbolic variables on small algebras and
    Zorn Split-Octonion composition-algebra norm multiplicativity N(x*y) == N(x)*N(y).
"""
import json
import os
import time
import z3


QUAT_IDX = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
QUAT_SGN = [[1, 1, 1, 1], [1, -1, 1, -1], [1, -1, -1, 1], [1, 1, -1, -1]]


def make_spec_tensor(name):
    if name.startswith("mm"):
        n, m, p = int(name[2]), int(name[3]), int(name[4])
        da, db, dc = n * m, m * p, n * p
        T = [[[0] * dc for _ in range(db)] for _ in range(da)]
        for i in range(n):
            for k in range(m):
                for j in range(p):
                    T[i * m + k][k * p + j][i * p + j] += 1
        return da, db, dc, T

    if name == "quat":
        T = [[[0] * 4 for _ in range(4)] for _ in range(4)]
        for i in range(4):
            for j in range(4):
                T[i][j][QUAT_IDX[i][j]] += QUAT_SGN[i][j]
        return 4, 4, 4, T

    if name == "biquat":
        T = [[[0] * 8 for _ in range(8)] for _ in range(8)]
        for i in range(4):
            for j in range(4):
                c, sg = QUAT_IDX[i][j], QUAT_SGN[i][j]
                T[i][j][c] += sg
                T[i + 4][j + 4][c] -= sg
                T[i][j + 4][c + 4] += sg
                T[i + 4][j][c + 4] += sg
        return 8, 8, 8, T

    if name == "cmm222":
        T = [[[0] * 8 for _ in range(8)] for _ in range(8)]
        for i in range(2):
            for k in range(2):
                for j in range(2):
                    a, b, c = i * 2 + k, k * 2 + j, i * 2 + j
                    T[a][b][c] += 1
                    T[a + 4][b + 4][c] -= 1
                    T[a][b + 4][c + 4] += 1
                    T[a + 4][b][c + 4] += 1
        return 8, 8, 8, T

    if name == "conv2d_22":
        T = [[[0] * 4 for _ in range(4)] for _ in range(9)]
        for oy in range(2):
            for ox in range(2):
                for ky in range(2):
                    for kx in range(2):
                        T[(oy + ky) * 3 + (ox + kx)][ky * 2 + kx][oy * 2 + ox] += 1
        return 9, 4, 4, T

    if name == "poly4":
        T = [[[0] * 7 for _ in range(4)] for _ in range(4)]
        for i in range(4):
            for j in range(4):
                T[i][j][i + j] += 1
        return 4, 4, 7, T

    if name == "sym3_gen3":
        sidx = [[0, 1, 2], [1, 3, 4], [2, 4, 5]]
        T = [[[0] * 9 for _ in range(9)] for _ in range(6)]
        for i in range(3):
            for k in range(3):
                for j in range(3):
                    T[sidx[i][k]][k * 3 + j][i * 3 + j] += 1
        return 6, 9, 9, T

    if name == "sym3_sym3":
        sidx = [[0, 1, 2], [1, 3, 4], [2, 4, 5]]
        T = [[[0] * 9 for _ in range(6)] for _ in range(6)]
        for i in range(3):
            for k in range(3):
                for j in range(3):
                    T[sidx[i][k]][sidx[k][j]][i * 3 + j] += 1
        return 6, 6, 9, T

    if name == "sym4_sym4":
        sidx = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]]
        T = [[[0] * 16 for _ in range(10)] for _ in range(10)]
        for i in range(4):
            for k in range(4):
                for j in range(4):
                    T[sidx[i][k]][sidx[k][j]][i * 4 + j] += 1
        return 10, 10, 16, T

    if name == "skew4_skew4":
        idx = [[-1, 0, 1, 2], [0, -1, 3, 4], [1, 3, -1, 5], [2, 4, 5, -1]]
        sg = [[0, 1, 1, 1], [-1, 0, 1, 1], [-1, -1, 0, 1], [-1, -1, -1, 0]]
        T = [[[0] * 16 for _ in range(6)] for _ in range(6)]
        for i in range(4):
            for k in range(4):
                if idx[i][k] < 0:
                    continue
                for j in range(4):
                    if idx[k][j] < 0:
                        continue
                    T[idx[i][k]][idx[k][j]][i * 4 + j] += sg[i][k] * sg[k][j]
        return 6, 6, 16, T

    if name == "zorn_oct":
        T = [[[0] * 8 for _ in range(8)] for _ in range(8)]
        T[0][0][0] += 1
        T[4][4][4] += 1
        for i in range(3):
            T[1 + i][5 + i][0] += 1
            T[5 + i][1 + i][4] += 1
            T[0][1 + i][1 + i] += 1
            T[1 + i][4][1 + i] += 1
            T[4][5 + i][5 + i] += 1
            T[5 + i][0][5 + i] += 1
        # + (w1 x w2) -> v'
        T[6][7][1] += 1; T[7][6][1] -= 1
        T[7][5][2] += 1; T[5][7][2] -= 1
        T[5][6][3] += 1; T[6][5][3] -= 1
        # - (v1 x v2) -> w'
        T[2][3][5] -= 1; T[3][2][5] += 1
        T[3][1][6] -= 1; T[1][3][6] += 1
        T[1][2][7] -= 1; T[2][1][7] += 1
        return 8, 8, 8, T

    raise ValueError(f"Unknown target {name}")


def verify_z_scheme(name, scheme):
    t0 = time.perf_counter()
    da, db, dc, T_spec = make_spec_tensor(name)
    assert (scheme["da"], scheme["db"], scheme["dc"]) == (da, db, dc)
    assert scheme.get("scale", 1) == 1, f"{name} must be pure Z (scale=1)!"
    terms = scheme["terms"]
    R = len(terms)

    # 1. Verify EVERY single coefficient is strictly in {-1, 0, +1} (exact over ALL rings!)
    for tr in terms:
        assert tr["s"] in (-1, 1)
        assert all(c in (-1, 0, 1) for c in tr["u"])
        assert all(c in (-1, 0, 1) for c in tr["v"])
        assert all(c in (-1, 0, 1) for c in tr["w"])

    # 2. Exact algebraic bilinear tensor-coefficient proof over Z (Python exact arbitrary-precision int):
    #    Two homogeneous degree-(1,1) maps agree over EVERY commutative ring iff every monomial
    #    coefficient A_i * B_j in output C_k matches identically in Z.
    for i in range(da):
        for j in range(db):
            for k in range(dc):
                acc = 0
                for tr in terms:
                    c = tr["s"] * tr["u"][i] * tr["v"][j] * tr["w"][k]
                    if c:
                        acc += c
                assert acc == T_spec[i][j][k], f"Tensor mismatch on {name} at ({i},{j},{k}): {acc} != {T_spec[i][j][k]}"

    # 3. Genuine symbolic Z3 Int UNSAT proofs over symbolic variables (no constant-only Z3 calls!):
    #    - For small algebras (quat, conv2d_22, poly4, mm222): symbolic Z3 Int equivalence of output polynomials.
    #    - For Zorn Split-Octonions: symbolic Z3 Int proof of norm multiplicativity N(x*y) == N(x)*N(y).
    extra = "Exact Ring Identity (Z)"
    if name in ("quat", "conv2d_22", "poly4", "mm222"):
        xs = [z3.Int(f"a_{name}_{i}") for i in range(da)]
        ys = [z3.Int(f"b_{name}_{j}") for j in range(db)]
        out_c = [z3.IntVal(0) for _ in range(dc)]
        for tr in terms:
            lu = z3.Sum([tr["u"][i] * xs[i] for i in range(da) if tr["u"][i]])
            rv = z3.Sum([tr["v"][j] * ys[j] for j in range(db) if tr["v"][j]])
            prod = tr["s"] * lu * rv
            for k in range(dc):
                if tr["w"][k]:
                    out_c[k] = out_c[k] + tr["w"][k] * prod
        out_s = [z3.IntVal(0) for _ in range(dc)]
        for i in range(da):
            for j in range(db):
                for k in range(dc):
                    if T_spec[i][j][k]:
                        out_s[k] = out_s[k] + T_spec[i][j][k] * xs[i] * ys[j]
        s_sym = z3.Solver()
        s_sym.add(z3.Or(*[z3.simplify(out_c[k] - out_s[k]) != 0 for k in range(dc)]))
        assert s_sym.check() == z3.unsat, f"Symbolic Z3 check failed on {name}!"
        extra = "Exact Ring + Sym Z3 UNSAT"
    elif name == "zorn_oct":
        x = [z3.Int(f"x{i}") for i in range(8)]
        y = [z3.Int(f"y{i}") for i in range(8)]
        out = [z3.IntVal(0) for _ in range(8)]
        for tr in terms:
            lu = z3.Sum([tr["u"][i] * x[i] for i in range(8) if tr["u"][i]])
            rv = z3.Sum([tr["v"][j] * y[j] for j in range(8) if tr["v"][j]])
            prod = tr["s"] * lu * rv
            for k in range(8):
                if tr["w"][k]:
                    out[k] = out[k] + tr["w"][k] * prod
        nx = x[0] * x[4] - (x[1] * x[5] + x[2] * x[6] + x[3] * x[7])
        ny = y[0] * y[4] - (y[1] * y[5] + y[2] * y[6] + y[3] * y[7])
        nxy = out[0] * out[4] - (out[1] * out[5] + out[2] * out[6] + out[3] * out[7])
        s2 = z3.Solver()
        s2.add(z3.simplify(nxy - nx * ny) != 0)
        assert s2.check() == z3.unsat, "Zorn Split-Octonion norm identity failed!"
        extra = "Exact Ring + Z3 N(xy) UNSAT"

    dt = time.perf_counter() - t0
    print(f"  [VERIFIED] {name:11s} | Z({{-1,0,+1}}) | R0={scheme['start_rank']:2d} -> R={R:2d} ({scheme['add_cost']:3d} adds) | {extra:27s} | {dt:.4f}s")


def prove_all():
    print("=" * 104)
    print("AXIOM-FORGE FRONTIER C: EXACT RING-IDENTITY & SYMBOLIC Z3 VERIFICATION OF 14 Z ({-1,0,+1}) SCHEMES")
    print("=" * 104)
    t_all = time.perf_counter()
    path = os.path.join(os.path.dirname(__file__), "tensor_z_discoveries.json")
    with open(path, "r") as f:
        data = json.load(f)

    for name in [
        "quat", "conv2d_22", "poly4",
        "mm222", "mm233", "mm333", "mm244",
        "cmm222", "biquat",
        "sym3_gen3", "sym3_sym3", "skew4_skew4", "sym4_sym4",
        "zorn_oct",
    ]:
        verify_z_scheme(name, data[name])

    print("=" * 104)
    print(f"RESULT: ALL 14 CHARACTERISTIC-0 Z ({{-1,0,+1}}) SCHEMES 100% VERIFIED EXACT IN {time.perf_counter()-t_all:.3f}s!")
    print("=" * 104)


if __name__ == "__main__":
    prove_all()
