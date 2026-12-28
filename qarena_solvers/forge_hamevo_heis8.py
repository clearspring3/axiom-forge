"""AXIOM-FORGE Exact Levenberg-Marquardt High-Order Multi-Rate Product Formula Compiler
for QArena `hamevo/hev-heis8` (#1 grayarealabs = 5,252 rotations, weight 9,827)!

Exploits:
  1. Exact S_z block-diagonalization (9 magnetization sectors: 1,8,28,56,70,56,28,8,1 -> 5.1x faster!).
  2. Multi-rate palindromic splitting (Z-fields applied 2x-3x less often than Even/Odd Heisenberg bonds!).
  3. Exact analytical Jacobian + Levenberg-Marquardt (Gauss-Newton) quadratic convergence straight to 1e-12!
  4. Direct optimization of M^R against U = exp(-i*8*H) + automatic official `hamevo.check()` verification!
"""
import os, sys, json, time
from fractions import Fraction
import numpy as np
from scipy.linalg import expm

WORK = os.path.expanduser("~/qarena_work")
VER = os.path.join(WORK, "verifiers/hamevo/qarena-hamevo")
sys.path.insert(0, os.path.join(VER, "verifiers"))
import hamevo

I = json.load(open(os.path.join(VER, "instances/hamevo/hev-heis8.json")))
eye = np.eye(256, dtype=np.complex128)

def pmat(s):
    x = z = ny = 0
    for q, ch in enumerate(s):
        if ch in "XY": x |= 1 << q
        if ch in "ZY": z |= 1 << q
        if ch == "Y": ny += 1
    idx = np.arange(256)
    perm = idx ^ x
    pop = np.array([bin(int(v)).count("1") & 1 for v in (perm & z)])
    return ((1j ** ny) * np.where(pop == 0, 1.0, -1.0))[:, None] * eye[perm]

terms_E = [(p, num / den) for p, num, den in I["terms"] if p.count("I") == 6 and any(p[j] != "I" and p[(j + 1) % 8] != "I" for j in (0, 2, 4, 6))]
terms_O = [(p, num / den) for p, num, den in I["terms"] if p.count("I") == 6 and any(p[j] != "I" and p[(j + 1) % 8] != "I" for j in (1, 3, 5, 7))]
terms_Z = [(p, num / den) for p, num, den in I["terms"] if p.count("I") == 7]
assert len(terms_E) == 12 and len(terms_O) == 12 and len(terms_Z) == 7

H_e = sum(c * pmat(p) for p, c in terms_E)
H_o = sum(c * pmat(p) for p, c in terms_O)
H_z = sum(c * pmat(p) for p, c in terms_Z)
H = H_e + H_o + H_z
U = expm(-1j * 8.0 * H)

blocks = [np.array([b for b in range(256) if b.bit_count() == k], dtype=np.int32) for k in range(1, 8)]
U_blks = [U[np.ix_(bs, bs)] for bs in blocks]
Ge = [np.linalg.eigh(H_e[np.ix_(bs, bs)]) for bs in blocks]
Go = [np.linalg.eigh(H_o[np.ix_(bs, bs)]) for bs in blocks]
Gz = [np.diag(H_z[np.ix_(bs, bs)]).real for bs in blocks]


def export_and_verify(seq, R, p_half, out_path):
    L = len(seq)
    n_p = (L + 1) // 2
    th = np.empty(L)
    for k in range(n_p):
        th[k] = th[L - 1 - k] = p_half[k]
    # Expand R repetitions of seq, merging adjacent identical letters!
    layers = []
    for rep in range(R):
        for k, ch in enumerate(seq):
            if layers and layers[-1][0] == ch:
                layers[-1] = (ch, layers[-1][1] + th[k])
            else:
                layers.append((ch, th[k]))
    tmap = {"E": terms_E, "O": terms_O, "Z": terms_Z}
    rots = []
    DEN = 10**12
    for ch, ang in layers:
        if abs(ang) < 1e-13:
            continue
        for p_str, coeff in tmap[ch]:
            # R = exp(-i * (ang * coeff) * P)
            val = ang * coeff
            num = int(round(val * DEN))
            if num == 0:
                continue
            g = int(np.gcd(abs(num), DEN))
            rots.append([p_str, num // g, DEN // g])
    art = {"rotations": rots}
    res = hamevo.check(I, art)
    print(f"  >>> OFFICIAL VERIFIER ({len(rots)} rots): {res['status']} | score={res.get('score')} | detail={res.get('detail', {}).get('error_upper_bound', res.get('detail'))}", flush=True)
    if res["status"] == "accepted":
        json.dump(art, open(out_path, "w"), separators=(",", ":"))
        print(f"  *** SAVED VERIFIED GOLD ARTIFACT -> {out_path} ***", flush=True)
    return res


def lm_opt_3op(seq, R, n_starts=6):
    assert seq == seq[::-1], f"Not palindromic: {seq}"
    dt = 8.0 / R
    Us_blks = [expm(-1j * dt * H[np.ix_(bs, bs)]) for bs in blocks]
    L = len(seq)
    n_p = (L + 1) // 2

    def unpack(p):
        full = np.empty(L)
        for k in range(n_p):
            full[k] = full[L - 1 - k] = p[k]
        return full

    def res_and_jtj(p):
        th = unpack(p)
        frob2 = 0.0
        JTJ = np.zeros((n_p, n_p), dtype=np.float64)
        JTr = np.zeros(n_p, dtype=np.float64)
        for bi in range(len(blocks)):
            Ub = Us_blks[bi]
            d = Ub.shape[0]
            pref = [None] * (L + 1)
            pref[0] = np.eye(d, dtype=np.complex128)
            mats = [None] * L
            dmats = [None] * L
            for k in range(L):
                ch = seq[k]
                if ch == "E":
                    l, V = Ge[bi]
                    ex = np.exp(-1j * th[k] * l)
                    Mk = (V * ex) @ V.conj().T
                    dMk = (V * (-1j * l * ex)) @ V.conj().T
                    mats[k] = Mk; dmats[k] = dMk; pref[k + 1] = Mk @ pref[k]
                elif ch == "O":
                    l, V = Go[bi]
                    ex = np.exp(-1j * th[k] * l)
                    Mk = (V * ex) @ V.conj().T
                    dMk = (V * (-1j * l * ex)) @ V.conj().T
                    mats[k] = Mk; dmats[k] = dMk; pref[k + 1] = Mk @ pref[k]
                else:
                    l = Gz[bi]
                    ex = np.exp(-1j * th[k] * l)
                    mats[k] = ex; dmats[k] = -1j * l * ex; pref[k + 1] = ex[:, None] * pref[k]
            r_mat = pref[L] - Ub
            frob2 += float(np.sum(r_mat.real ** 2 + r_mat.imag ** 2))
            suff = np.eye(d, dtype=np.complex128)
            J_blk = np.zeros((n_p, d * d), dtype=np.complex128)
            for k in range(L - 1, -1, -1):
                pk = k if k < n_p else (L - 1 - k)
                if seq[k] == "Z":
                    d_k = suff @ (dmats[k][:, None] * pref[k])
                    suff = suff * mats[k][None, :]
                else:
                    d_k = suff @ (dmats[k] @ pref[k])
                    suff = suff @ mats[k]
                J_blk[pk] += d_k.ravel()
            JTJ += (J_blk @ J_blk.conj().T).real
            JTr += (J_blk @ r_mat.ravel().conj()).real
        return frob2, JTJ, JTr

    def eval_only(p):
        th = unpack(p)
        frob2 = 0.0
        for bi in range(len(blocks)):
            Ub = Us_blks[bi]
            M = np.eye(len(blocks[bi]), dtype=np.complex128)
            for k, ch in enumerate(seq):
                if ch == "E":
                    l, V = Ge[bi]; M = ((V * np.exp(-1j * th[k] * l)) @ V.conj().T) @ M
                elif ch == "O":
                    l, V = Go[bi]; M = ((V * np.exp(-1j * th[k] * l)) @ V.conj().T) @ M
                else:
                    M = np.exp(-1j * th[k] * Gz[bi])[:, None] * M
            r = M - Ub
            frob2 += float(np.sum(r.real ** 2 + r.imag ** 2))
        return frob2

    def full_err(p):
        th = unpack(p)
        mx = 0.0
        for bi in range(len(blocks)):
            M = np.eye(len(blocks[bi]), dtype=np.complex128)
            for k, ch in enumerate(seq):
                if ch == "E":
                    l, V = Ge[bi]; M = ((V * np.exp(-1j * th[k] * l)) @ V.conj().T) @ M
                elif ch == "O":
                    l, V = Go[bi]; M = ((V * np.exp(-1j * th[k] * l)) @ V.conj().T) @ M
                else:
                    M = np.exp(-1j * th[k] * Gz[bi])[:, None] * M
            V = np.linalg.matrix_power(M, R)
            mx = max(mx, float(np.linalg.norm(V - U_blks[bi], 2)))
        return mx

    rng = np.random.default_rng(1337 + L * 29 + R)
    best_e = 999.0
    best_p = None
    for sd in range(n_starts):
        p = rng.uniform(-0.8 * dt / (L / 3.0), 1.6 * dt / (L / 3.0), n_p)
        for ch in ("E", "O", "Z"):
            s_ch = sum(p[k] * (1 if k == L - 1 - k else 2) for k in range(n_p) if seq[k] == ch)
            if abs(s_ch) > 1e-6:
                for k in range(n_p):
                    if seq[k] == ch:
                        p[k] *= dt / s_ch
        lam = 1e-3
        f_cur, JTJ, JTr = res_and_jtj(p)
        for it in range(55):
            diag = np.maximum(np.diag(JTJ), 1e-12)
            try:
                dp = -np.linalg.solve(JTJ + lam * np.diag(diag), JTr)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            p_try = p + dp
            f_try = eval_only(p_try)
            if f_try < f_cur:
                p = p_try
                f_cur = f_try
                lam = max(lam * 0.25, 1e-14)
                if f_cur < 1e-18:
                    break
                f_cur, JTJ, JTr = res_and_jtj(p)
            else:
                lam = min(lam * 5.0, 1e6)
                if lam >= 1e6:
                    break
        e = full_err(p)
        if e < best_e:
            best_e = e
            best_p = p

    cost_ch = {"E": 12, "O": 12, "Z": 7}
    step_rots = sum(cost_ch[c] for c in seq)
    end_merge = cost_ch[seq[0]] if seq[0] == seq[-1] else 0
    tot_rots = R * (step_rots - end_merge) + end_merge
    flag = " *** GOLD #1 (<5252)!! ***" if (best_e < 9.5e-4 and tot_rots < 5252) else ""
    print(f"[LM-3op] {seq:28s} (np={n_p:2d}) R={R:2d} | tot_rots={tot_rots:4d} | FULL ||M^R-U||_2={best_e:.4e}{flag}", flush=True)
    if best_e < 9.5e-4 and tot_rots < 5252:
        out_p = os.path.join(WORK, f"gold_hamevo_heis8_{tot_rots}.json")
        export_and_verify(seq, R, best_p, out_p)
    return tot_rots, best_e


if __name__ == "__main__":
    # Sweep compact high-order palindromic multi-rate sequences!
    def pal(half):
        return half + half[:-1][::-1]

    candidates = [
        # (half_string, list_of_R)
        ("ZEOEZOE", [12, 16, 20, 24]),          # len=13, np=7, 153 rots/step
        ("ZEOEOZEO", [10, 13, 16, 19]),         # len=15, np=8, 201 rots/step
        ("ZEOEZOEZOE", [10, 12, 15, 18]),       # len=19, np=10, 229 rots/step
        ("ZEOEOZEOEOZ", [8, 10, 12, 14, 16]),   # len=21, np=11, 263 rots/step
        ("ZEOEOZEOEOZEO", [6, 8, 10, 12, 14]),  # len=25, np=13, 311 rots/step
        ("ZEOEOEOZEOEOEOZ", [6, 8, 10, 12]),    # len=29, np=15, 355 rots/step
        ("ZEOEOZEOEOZEOEOZ", [5, 7, 9, 11]),    # len=31, np=16, 389 rots/step
    ]
    for half, Rs in candidates:
        seq = pal(half)
        for R in Rs:
            rots, err = lm_opt_3op(seq, R, n_starts=6)
            if err < 8e-4:
                break
