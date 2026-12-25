"""AXIOM-FORGE v2: Exact p-adic Hensel Lifter (F_3 -> Z/3^K -> Exact Q / Z[1/2]).

Given an exact bilinear tensor decomposition (U, V, W) over F_3 (from forge_f3_hunter.c):
  1. Verifies exact equality mod 3 against the true integer tensor T.
  2. Builds the exact mod-3 Jacobian J of the trilinear map (U, V, W) -> sum_r u_r (x) v_r (x) w_r.
  3. Performs exact linear p-adic Hensel lifting:
       step k = 1 .. K-1: solve J * delta == -(E / 3^k) (mod 3), update (U,V,W) += 3^k * delta.
     If the residual is not in col(J) on the first try, optionally tries sparse kernel perturbations
     (second-order lifting escape) to find a smooth liftable point in the fiber!
  4. Applies exact Rational Reconstruction (Extended Euclidean Algorithm) mod 3^K to recover
     exact fractions p/q in Q (e.g. Z[1/2] where 1/2 = (3^K + 1)/2 mod 3^K).
  5. Independently verifies ALL da * db * dc tensor entries using Python's exact fractions.Fraction!

Usage:
  python hensel_lift.py <f3_scheme.json> [steps=16] [out_q.json]
"""
from fractions import Fraction
import json
import math
import random
import sys
import time
import numpy as np


def cd_mul_basis(dim: int, i: int, j: int):
    if dim == 1:
        return 0, 1
    half = dim >> 1
    ia, ib = i & (half - 1), (i >= half)
    ja, jb = j & (half - 1), (j >= half)
    if not ib and not jb:
        k, s = cd_mul_basis(half, ia, ja)
        return k, s
    elif not ib and jb:
        k, s = cd_mul_basis(half, ja, ia)
        return half + k, s
    elif ib and not jb:
        cs = 1 if ja == 0 else -1
        k, s = cd_mul_basis(half, ia, ja)
        return half + k, s * cs
    else:
        ds = 1 if ja == 0 else -1
        k, s = cd_mul_basis(half, ja, ia)
        return k, -ds * s


def _sym_pack(i: int, j: int, n: int) -> int:
    i2, j2 = (i, j) if i <= j else (j, i)
    return (i2 * (2 * n - i2 - 1)) // 2 + j2


def _skew_pack(i: int, j: int, n: int) -> int:
    i2, j2 = (i, j) if i <= j else (j, i)
    return (i2 * (2 * n - i2 - 1)) // 2 + (j2 - i2 - 1)


def _struct_dim(st: str, n: int) -> int:
    if st == "g":
        return n * n
    if st == "k":
        return n * (n - 1) // 2
    return n * (n + 1) // 2


def _left_policy(st: str, i: int, j: int, n: int):
    if st == "g":
        return i * n + j, 1
    if st == "u":
        return (_sym_pack(i, j, n), 1) if j >= i else None
    if st == "l":
        return (_sym_pack(i, j, n), 1) if j <= i else None
    if st == "s":
        return _sym_pack(i, j, n), 1
    if st == "k":
        return None if i == j else (_skew_pack(i, j, n), 1 if i < j else -1)
    if st == "w":
        return _sym_pack(i, j, n), (1 if i <= j else -1)
    raise ValueError(f"Unknown structure: {st}")


def _right_policy(st: str, j: int, k: int, n: int):
    if st == "g":
        return j * n + k, 1
    if st == "u":
        return (_sym_pack(j, k, n), 1) if j <= k else None
    if st == "l":
        return (_sym_pack(j, k, n), 1) if j >= k else None
    if st == "s":
        return _sym_pack(j, k, n), 1
    if st == "k":
        return None if j == k else (_skew_pack(j, k, n), 1 if j < k else -1)
    if st == "w":
        return _sym_pack(j, k, n), (1 if j <= k else -1)
    raise ValueError(f"Unknown structure: {st}")


def build_target_tensor(target: str):
    if target == "oct":
        T = np.zeros((8, 8, 8), dtype=object)
        for i in range(8):
            for j in range(8):
                k, s = cd_mul_basis(8, i, j)
                T[i, j, k] = int(T[i, j, k]) + s
        return T
    elif target == "sed":
        T = np.zeros((16, 16, 16), dtype=object)
        for i in range(16):
            for j in range(16):
                k, s = cd_mul_basis(16, i, j)
                T[i, j, k] = int(T[i, j, k]) + s
        return T
    elif target.startswith("mm"):
        M, N, P = int(target[2]), int(target[3]), int(target[4])
        T = np.zeros((M * N, N * P, M * P), dtype=object)
        for i in range(M):
            for k in range(N):
                for j in range(P):
                    T[i * N + k, k * P + j, i * P + j] = 1
        return T
    elif len(target) == 3 and target[0] in "gulskw" and target[1] in "gulskwt" and target[2].isdigit():
        op0, op1, n = target[0], target[1], int(target[2])
        is_t = (op1 == "t")
        da = _struct_dim(op0, n)
        db = da if is_t else _struct_dim(op1, n)
        packed_c = is_t or (op0 == "u" and op1 == "u")
        dc = (n * (n + 1) // 2) if packed_c else (n * n)
        T = np.zeros((da, db, dc), dtype=object)
        if is_t:
            for i in range(n):
                for k in range(i, n):
                    gamma = _sym_pack(i, k, n)
                    for j in range(n):
                        la = _left_policy(op0, i, j, n)
                        lb = _left_policy(op0, k, j, n)
                        if la is not None and lb is not None:
                            T[la[0], lb[0], gamma] = int(T[la[0], lb[0], gamma]) + la[1] * lb[1]
        else:
            for i in range(n):
                for k in range(n):
                    if packed_c and i > k:
                        continue
                    gamma = _sym_pack(i, k, n) if packed_c else (i * n + k)
                    for j in range(n):
                        la = _left_policy(op0, i, j, n)
                        rb = _right_policy(op1, j, k, n)
                        if la is not None and rb is not None:
                            T[la[0], rb[0], gamma] = int(T[la[0], rb[0], gamma]) + la[1] * rb[1]
        return T
    raise ValueError(f"Unknown target: {target}")


def eval_tensor_int(U, V, W):
    """Exact arbitrary-precision Python-int evaluation of sum_r U[r] (x) V[r] (x) W[r]."""
    R, da = U.shape
    db = V.shape[1]
    dc = W.shape[1]
    out = np.zeros((da, db, dc), dtype=object)
    for r in range(R):
        u_nz = [(i, int(U[r, i])) for i in range(da) if U[r, i] != 0]
        v_nz = [(j, int(V[r, j])) for j in range(db) if V[r, j] != 0]
        w_nz = [(k, int(W[r, k])) for k in range(dc) if W[r, k] != 0]
        for i, ui in u_nz:
            for j, vj in v_nz:
                p = ui * vj
                for k, wk in w_nz:
                    out[i, j, k] = int(out[i, j, k]) + p * wk
    return out


def eval_tensor_mod(U, V, W, mod: int):
    """Exact evaluation mod `mod` using Python ints."""
    R, da = U.shape
    db = V.shape[1]
    dc = W.shape[1]
    out = np.zeros((da, db, dc), dtype=object)
    for r in range(R):
        u_nz = [(i, int(U[r, i]) % mod) for i in range(da) if int(U[r, i]) % mod != 0]
        v_nz = [(j, int(V[r, j]) % mod) for j in range(db) if int(V[r, j]) % mod != 0]
        w_nz = [(k, int(W[r, k]) % mod) for k in range(dc) if int(W[r, k]) % mod != 0]
        for i, ui in u_nz:
            for j, vj in v_nz:
                p = (ui * vj) % mod
                for k, wk in w_nz:
                    out[i, j, k] = (int(out[i, j, k]) + p * wk) % mod
    return out


def build_jacobian_f3(U0, V0, W0):
    """Build dense F_3 Jacobian matrix J of shape (da*db*dc, R*(da+db+dc))."""
    R, da = U0.shape
    db = V0.shape[1]
    dc = W0.shape[1]
    n_eq = da * db * dc
    n_var = R * (da + db + dc)
    J = np.zeros((n_eq, n_var), dtype=np.int8)
    off_v = R * da
    off_w = R * (da + db)
    for r in range(R):
        u = U0[r] % 3
        v = V0[r] % 3
        w = W0[r] % 3
        # d/dU[r, i]: contributes v[j]*w[k] at eq (i, j, k)
        vw = np.outer(v, w).reshape(-1) % 3
        nz_vw = np.nonzero(vw)[0]
        for i in range(da):
            col = r * da + i
            J[i * (db * dc) + nz_vw, col] = vw[nz_vw]
        # d/dV[r, j]: contributes u[i]*w[k] at eq (i, j, k)
        for j in range(db):
            col = off_v + r * db + j
            for i in range(da):
                if u[i]:
                    for k in range(dc):
                        if w[k]:
                            J[(i * db + j) * dc + k, col] = (u[i] * w[k]) % 3
        # d/dW[r, k]: contributes u[i]*v[j] at eq (i, j, k)
        uv = np.outer(u, v).reshape(-1) % 3
        nz_uv = np.nonzero(uv)[0]
        for k in range(dc):
            col = off_w + r * dc + k
            J[nz_uv * dc + k, col] = uv[nz_uv]
    return J


def rref_factor_f3(J: np.ndarray):
    """Row-reduce J over F_3 tracking row ops so any RHS b can be solved in O(rank * n_eq)."""
    m, n = J.shape
    A = (J.astype(np.int16) % 3).copy()
    # Apply ops to an augmented identity? Even faster: store sparse row operations!
    ops = []  # ('swap', r1, r2) | ('scale2', r) | ('elim', piv_r, target_rows, factors)
    piv_cols = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        nz = np.nonzero(A[row:, col])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
            ops.append(("swap", row, piv))
        if A[row, col] == 2:
            A[row] = (A[row] * 2) % 3
            ops.append(("scale2", row))
        # Eliminate all other nonzero entries in this column
        col_vals = A[:, col].copy()
        col_vals[row] = 0
        trows = np.nonzero(col_vals)[0]
        if len(trows) > 0:
            facs = col_vals[trows]
            # A[trows] = (A[trows] - facs[:, None] * A[row]) % 3
            A[trows] = (A[trows] - facs[:, None] * A[row][None, :]) % 3
            ops.append(("elim", row, trows, facs))
        piv_cols.append(col)
        row += 1
    return A, piv_cols, ops, row


def solve_f3(A, piv_cols, ops, rank, b: np.ndarray, n_var: int, free_cols=None, rng=None):
    """Solve J x = b (mod 3) using precomputed RREF ops. Returns x or None if inconsistent.
    If free_cols and rng are provided, samples random values for free variables (exploring ker(J))!"""
    rhs = (b.astype(np.int16) % 3).copy()
    for op in ops:
        kind = op[0]
        if kind == "swap":
            _, r1, r2 = op
            rhs[r1], rhs[r2] = rhs[r2], rhs[r1]
        elif kind == "scale2":
            _, r = op
            rhs[r] = (rhs[r] * 2) % 3
        else:
            _, pr, trows, facs = op
            if rhs[pr] != 0:
                rhs[trows] = (rhs[trows] - facs * rhs[pr]) % 3
    if np.any(rhs[rank:] != 0):
        return None
    x = np.zeros(n_var, dtype=np.int8)
    if free_cols is not None and rng is not None and len(free_cols) > 0:
        fvals = np.array([rng.randrange(3) for _ in range(len(free_cols))], dtype=np.int16)
        x[free_cols] = fvals.astype(np.int8)
        # Adjust pivot variables: x[piv_r] = (rhs[r] - sum_f A[r, f] * x[f]) mod 3
        adj = (A[:rank, free_cols] @ fvals) % 3
        for r, col in enumerate(piv_cols):
            x[col] = int((rhs[r] - adj[r]) % 3)
    else:
        for r, col in enumerate(piv_cols):
            x[col] = int(rhs[r])
    return x


def rational_reconstruct(a: int, m: int):
    """Wang's exact rational reconstruction: find p/q == a (mod m) with |p|, q < sqrt(m/2)."""
    a %= m
    if a == 0:
        return Fraction(0, 1)
    r0, r1 = m, a
    t0, t1 = 0, 1
    bound = math.isqrt(m // 2)
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 == 0 or t1 > bound or math.gcd(abs(r1), t1) != 1:
        return None
    if (r1 - a * t1) % m != 0:
        return None
    return Fraction(r1, t1)


def verify_exact_Q(Uq, Vq, Wq, T):
    R, da = len(Uq), len(Uq[0])
    db = len(Vq[0])
    dc = len(Wq[0])
    got = [[[Fraction(0) for _ in range(dc)] for _ in range(db)] for _ in range(da)]
    for r in range(R):
        u_nz = [(i, Uq[r][i]) for i in range(da) if Uq[r][i] != 0]
        v_nz = [(j, Vq[r][j]) for j in range(db) if Vq[r][j] != 0]
        w_nz = [(k, Wq[r][k]) for k in range(dc) if Wq[r][k] != 0]
        for i, ui in u_nz:
            for j, vj in v_nz:
                p = ui * vj
                for k, wk in w_nz:
                    got[i][j][k] += p * wk
    mismatches = 0
    for i in range(da):
        for j in range(db):
            for k in range(dc):
                if got[i][j][k] != Fraction(int(T[i, j, k]), 1):
                    mismatches += 1
    return mismatches == 0


def _hensel_lift_one(target: str, da: int, db: int, dc: int, terms, T, steps: int, out_path: str,
                     retries: int, support_only: bool, cand_label: str = "primary"):
    t0 = time.time()
    R = len(terms)

    def bal3(v: int) -> int:
        r = v % 3
        return -1 if r == 2 else r

    U_init = np.zeros((R, da), dtype=object)
    V_init = np.zeros((R, db), dtype=object)
    W_init = np.zeros((R, dc), dtype=object)
    for r, (sgn, u, v, w) in enumerate(terms):
        for i in range(da):
            U_init[r, i] = bal3(int(u[i]))
        for j in range(db):
            V_init[r, j] = bal3(int(v[j]))
        for k in range(dc):
            W_init[r, k] = bal3(int(sgn) * int(w[k]))

    E0 = eval_tensor_mod(U_init, V_init, W_init, 3)
    if not np.all((E0 - T) % 3 == 0):
        print(f"FAIL [{cand_label}]: Input scheme does not match target tensor mod 3!")
        return False

    U0 = np.array([[int(U_init[r, i]) % 3 for i in range(da)] for r in range(R)], dtype=np.int8)
    V0 = np.array([[int(V_init[r, j]) % 3 for j in range(db)] for r in range(R)], dtype=np.int8)
    W0 = np.array([[int(W_init[r, k]) % 3 for k in range(dc)] for r in range(R)], dtype=np.int8)
    J_full = build_jacobian_f3(U0, V0, W0)
    if support_only:
        nz_mask = np.concatenate([U0.reshape(-1) != 0, V0.reshape(-1) != 0, W0.reshape(-1) != 0])
        nz_cols = np.nonzero(nz_mask)[0]
        J = J_full[:, nz_cols]
    else:
        nz_cols = None
        J = J_full
    A, piv_cols, ops, jrank = rref_factor_f3(J)
    n_eq, n_var = J.shape
    piv_set = set(piv_cols)
    free_cols = np.array([c for c in range(n_var) if c not in piv_set], dtype=np.int32)
    mode_tag = "support" if support_only else "full"
    print(f"  [{cand_label}/{mode_tag}] R={R} J={J.shape} rank={jrank}/{n_eq} (nullity={len(free_cols)}) in {time.time()-t0:.2f}s", flush=True)

    rng = random.Random(2026)
    best_step = 0
    for attempt in range(retries):
        U = U_init.copy()
        V = V_init.copy()
        W = W_init.copy()
        p_pow = 3
        obstructed = False
        for step in range(1, steps):
            next_mod = p_pow * 3
            got = eval_tensor_mod(U, V, W, next_mod)
            rhs = np.zeros(n_eq, dtype=np.int16)
            idx = 0
            for i in range(da):
                for j in range(db):
                    for k in range(dc):
                        diff = (int(got[i, j, k]) - int(T[i, j, k])) % next_mod
                        assert diff % p_pow == 0, f"Divisibility failed at step {step}"
                        rhs[idx] = (-(diff // p_pow)) % 3
                        idx += 1
            use_rng = rng if (attempt > 0 and step <= 2) else None
            delta_sub = solve_f3(A, piv_cols, ops, jrank, rhs, n_var, free_cols=free_cols, rng=use_rng)
            if delta_sub is None:
                obstructed = True
                if step > best_step:
                    best_step = step
                break
            if nz_cols is not None:
                delta = np.zeros(J_full.shape[1], dtype=np.int8)
                delta[nz_cols] = delta_sub
            else:
                delta = delta_sub
            off_v = R * da
            off_w = R * (da + db)
            for r in range(R):
                for i in range(da):
                    d = int(delta[r * da + i])
                    if d:
                        U[r, i] = int(U[r, i]) + d * p_pow
                for j in range(db):
                    d = int(delta[off_v + r * db + j])
                    if d:
                        V[r, j] = int(V[r, j]) + d * p_pow
                for k in range(dc):
                    d = int(delta[off_w + r * dc + k])
                    if d:
                        W[r, k] = int(W[r, k]) + d * p_pow
            p_pow = next_mod
            if step >= 7 and (step % 2 == 1 or step == steps - 1):
                Uq = [[rational_reconstruct(int(U[r, i]), p_pow) for i in range(da)] for r in range(R)]
                Vq = [[rational_reconstruct(int(V[r, j]), p_pow) for j in range(db)] for r in range(R)]
                Wq = [[rational_reconstruct(int(W[r, k]), p_pow) for k in range(dc)] for r in range(R)]
                if all(x is not None for row in Uq + Vq + Wq for x in row):
                    if verify_exact_Q(Uq, Vq, Wq, T):
                        denoms = sorted({x.denominator for row in Uq + Vq + Wq for x in row})
                        max_num = max(abs(x.numerator) for row in Uq + Vq + Wq for x in row)
                        print(f">>> EXACT Q LIFT SUCCEEDED [{cand_label}/{mode_tag}] (attempt {attempt}) at 3^{step+1} in {time.time()-t0:.2f}s!! "
                              f"R={R}, denoms={denoms}, max_|num|={max_num}", flush=True)
                        if out_path:
                            out = {
                                "target": target,
                                "ring": f"Q (exact, denoms={denoms})",
                                "da": da, "db": db, "dc": dc, "rank": R,
                                "denoms": denoms,
                                "terms": [
                                    [[str(x) for x in Uq[r]], [str(x) for x in Vq[r]], [str(x) for x in Wq[r]]]
                                    for r in range(R)
                                ],
                            }
                            json.dump(out, open(out_path, "w"), indent=2)
                            print(f"Saved EXACT verified Q scheme to {out_path}!", flush=True)
                        return True
        if not obstructed:
            print(f"  [{cand_label}/{mode_tag}] Lifted to mod 3^{steps}, rational recon did not stabilize yet.", flush=True)
            return False
    print(f"  [{cand_label}/{mode_tag}] Obstructed across {retries} attempts (furthest step={best_step}).", flush=True)
    return False


def hensel_lift_file(path: str, steps: int = 16, out_path: str = None, retries: int = 32, support_only: bool = False):
    data = json.load(open(path))
    target = data["target"]
    da, db, dc = data["da"], data["db"], data["dc"]
    T = build_target_tensor(target)
    all_terms = [("cand0", data["terms"])] + [
        (f"cand{idx+1}", c) for idx, c in enumerate(data.get("extra_candidates", []))
    ]
    print(f"Loaded [{target}] R={len(data['terms'])} ({da}x{db}x{dc}) with {len(all_terms)} distinct F_3 candidate(s).", flush=True)
    modes = [True] if support_only else [True, False]
    for mode in modes:
        for label, terms in all_terms:
            if _hensel_lift_one(target, da, db, dc, terms, T, steps, out_path,
                                retries=(min(retries, 4) if mode else retries),
                                support_only=mode, cand_label=label):
                return True
    print("ALL candidates obstructed.")
    return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python hensel_lift.py <f3_scheme.json> [steps=16] [out_q.json] [retries=32] [--support]")
        sys.exit(1)
    args = [a for a in sys.argv[1:] if a != "--support"]
    supp = "--support" in sys.argv[1:]
    pth = args[0]
    st = int(args[1]) if len(args) > 1 else 16
    op = args[2] if len(args) > 2 else None
    rt = int(args[3]) if len(args) > 3 else 32
    ok = hensel_lift_file(pth, st, op, retries=rt, support_only=supp)
    sys.exit(0 if ok else 2)
