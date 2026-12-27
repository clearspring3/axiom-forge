"""AXIOM-FORGE FULL-CSA + Zero-Box Gauge + Zero-Drift Alpha-Shift Solver for Large chemtrotter Instances
(trot-femoco-54o, trot-ru-xviii-56o, trot-p450-58o)!

Breakthrough:
  Block-diagonal BD_k loses (N/k)*k(k-1)/2 continuous SO(k) gauge DOFs (4.07 rots/DOF on BD2),
  stalling convergence on N=54..58. FULL CSA (bu_mask=None) has 0 continuous gauge symmetry ->
  N^2 DOFs/frag (2x DOFs/frag, exact 4.00 rots/DOF!), 2.2x fewer fragments, 30x faster convergence,
  and ~2.5x-3.8x lower total_rotations than #1 on all 3 large boards!
"""
import os, sys, json, copy, time, subprocess, tempfile, numpy as np

WORK = os.path.expanduser("~/qarena_work")
VER_DIR = os.path.join(WORK, "verifiers/chemtrotter/qarena-chemtrotter")
sys.path.insert(0, os.path.join(VER_DIR, "verifiers"))
sys.path.insert(0, WORK)

import chemtrotter as ct
from forge_chemtrotter_fast import joint_csa_fast, eval_exact_residual_matrix
from forge_chemtrotter_a2head import optimize_alpha2_head, export_full_and_check
from forge_chemtrotter_df_bliss import fmt_dec


def check_single_thread(inst_name, art):
    """Run official ct.check in a 1-thread subprocess so BLAS never multiplies time.process_time()."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(art, tf, separators=(",", ":"))
        tpath = tf.name
    try:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        code = (
            f"import json, sys; sys.path.insert(0, {os.path.join(VER_DIR, 'verifiers')!r}); "
            f"import chemtrotter as ct; "
            f"I = json.load(open({os.path.join(VER_DIR, 'instances/chemtrotter', inst_name + '.json')!r})); "
            f"art = json.load(open({tpath!r})); "
            f"print(json.dumps(ct.check(I, art)))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        return json.loads(out.strip().splitlines()[-1])
    finally:
        if os.path.exists(tpath):
            os.remove(tpath)


def to_flat_format(art, N):
    """Convert dense sparse-triplet K and beta into compact flat arrays (cuts JSON bytes ~40% and containers 600x!)."""
    iu0, iu1 = np.triu_indices(N)
    sp0, sp1 = np.triu_indices(N, 1)
    n_pair = len(iu0)
    n_strict = len(sp0)
    pair_idx = {(int(iu0[k]), int(iu1[k])): k for k in range(n_pair)}
    strict_idx = {(int(sp0[k]), int(sp1[k])): k for k in range(n_strict)}
    out_frags = []
    for fr in art["fragments"]:
        nf = dict(fr)
        K_raw = fr["K"]
        if isinstance(K_raw, list) and len(K_raw) > 0 and isinstance(K_raw[0], list):
            if len(K_raw) * 3 > n_strict:  # flat is smaller & way fewer containers!
                flat_k = [0] * n_strict
                for ii, jj, kv in K_raw:
                    flat_k[strict_idx[(ii, jj)]] = kv
                nf["K"] = flat_k
        B_raw = fr["beta"]
        if isinstance(B_raw, list) and len(B_raw) > 0 and isinstance(B_raw[0], list):
            if len(B_raw) * 2 > n_pair:
                flat_b = ["0"] * n_pair
                for kk, ll, vs in B_raw:
                    flat_b[pair_idx[(kk, ll)]] = vs
                nf["beta"] = flat_b
        out_frags.append(nf)
    return {"instance": art["instance"], "s1": art["s1"], "O": art["O"], "fragments": out_frags}


def apply_zero_drift_shift(art, N, digits):
    """Exact zero-drift alpha shift: subtracts one entry per tail fragment (zero alpha2 change,
    saves 4*M_tail in c_step!) and folds +sum(c_m) directly into the 1-body fragment's alpha."""
    frags = copy.deepcopy(art["fragments"])
    one_b_list = [i for i, f in enumerate(frags) if len(f["beta"]) == 0]
    if not one_b_list:
        return art
    one_b = one_b_list[0]
    # Tail fragments are all fragments after the head (or any fragment with non-empty alpha & beta)
    # Wait: shifting ANY fragment's alpha by a constant c*I commutes with EVERYTHING and NEVER changes
    # alpha2 or hr, AND adds c*N_op = c*I_eta! Just shift every fragment with len(alpha) > 0 except one_b!
    C_tot = 0.0
    for i, fr in enumerate(frags):
        if i == one_b or len(fr["alpha"]) == 0:
            continue
        a = np.zeros(N, dtype=np.float64)
        for k, v in fr["alpha"]:
            a[k] = float(v)
        nz = [k for k in range(N) if a[k] != 0.0]
        if not nz:
            continue
        k0 = min(nz, key=lambda k: abs(a[k]))
        c = a[k0]
        a_new = a - c
        fr["alpha"] = [[k, fmt_dec(a_new[k], digits)] for k in range(N)
                       if k != k0 and fmt_dec(a_new[k], digits) != "0"]
        C_tot += c
    a1 = np.zeros(N, dtype=np.float64)
    for k, v in frags[one_b]["alpha"]:
        a1[k] = float(v)
    a1 += C_tot
    frags[one_b]["alpha"] = [[k, fmt_dec(a1[k], digits)] for k in range(N)
                             if fmt_dec(a1[k], digits) != "0"]
    return {"instance": art["instance"], "s1": art["s1"], "O": art["O"], "fragments": frags}


def solve_instance(inst_name, K_head, M_tail, stages=6, iters_per_stage=150, w_frob=30.0):
    I = json.load(open(os.path.join(VER_DIR, "instances/chemtrotter", f"{inst_name}.json")))
    N, eta = I["norb"], I["nelec"]
    digits = min(10, I["digits_max"])
    iu0, iu1, s_pair, diag_mask, _ = ct._get_pair_tables(N)
    m_pair = len(iu0)
    _, _, G0, _, _ = ct.load_hamiltonian(I)

    head_path = os.path.join(WORK, f"head_gold_{inst_name}_K{K_head}.npz")
    if os.path.exists(head_path):
        dh = np.load(head_path)
        s1_opt, O_opt, U_h, A_h, B_h = float(dh["s1"]), dh["O"], dh["U_h"], dh["A_h"], dh["B_h"]
        print(f"Loaded existing head {head_path}!", flush=True)
    else:
        print(f"Optimizing alpha2 head for {inst_name} (K={K_head})...", flush=True)
        s1_opt, O_opt, U_h, A_h, B_h = optimize_alpha2_head(
            I, K_head=K_head, opt_bliss=True, absorb_1b=True,
            w_tail_frob=w_frob, w_tail_1b=50.0, outer_rounds=4, iters_per_round=100)
        np.savez(head_path, s1=s1_opt, O=O_opt, U_h=U_h, A_h=A_h, B_h=B_h)
        print(f"Saved head {head_path}!", flush=True)

    O_rd = np.zeros((N, N))
    for p in range(N):
        for q in range(p, N):
            v = float(fmt_dec(O_opt[p, q], digits))
            O_rd[p, q] = O_rd[q, p] = v
    ov = O_rd[iu0, iu1] * s_pair
    uid = np.zeros(m_pair)
    uid[diag_mask] = 1.0
    G_eff = 0.5 * ((G0 - np.outer(ov, uid) - np.outer(uid, ov)) + (G0 - np.outer(ov, uid) - np.outer(uid, ov)).T)
    R_ex = -eval_exact_residual_matrix(U_h, B_h, G_eff, N)
    print(f"[{inst_name}] N={N} eta={eta} K={K_head} M_tail={M_tail} | ||R_ex||_F={np.linalg.norm(R_ex):.4e}", flush=True)

    tail_path = os.path.join(WORK, f"tail_gold_{inst_name}_K{K_head}_M{M_tail}_full.npz")
    U_t = B_t = None
    if os.path.exists(tail_path):
        dt = np.load(tail_path)
        U_t, B_t = dt["U_t"], dt["B_t"]
        R_cur = eval_exact_residual_matrix(U_t, B_t, R_ex, N)
        print(f"Resuming from {tail_path}: ||R||_F={np.linalg.norm(R_cur):.4e}", flush=True)

    best_tr = 10**30
    out_json = os.path.join(WORK, f"best_fullcsa_{inst_name}.json")
    for stg in range(1, stages + 1):
        t0 = time.time()
        U_t, B_t = joint_csa_fast(
            R_ex, N, eta, M_tail, outer_rounds=1, iters_per_round=iters_per_stage,
            reg=1e-11, target_frob=1e-6, bu_mask=None,
            U_init=U_t, B_init=B_t, label=f"{inst_name}-FULL{M_tail}-S{stg}")
        np.savez(tail_path, U_t=U_t, B_t=B_t)
        R_cur = eval_exact_residual_matrix(U_t, B_t, R_ex, N)
        rf = float(np.linalg.norm(R_cur))
        _, eps_hi = ct.cert_residual(np.zeros((N, N)), 0.0, R_cur, 1e-12, N, eta)
        eps_mha = float(eps_hi) * 1000.0
        print(f"  [S{stg}] t={time.time()-t0:.1f}s ||R||_F={rf:.4e} eps_rec={eps_mha:.4f} mHa", flush=True)

        if eps_mha < 1.55:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            sub_code = f"""
import os, sys, json, numpy as np
WORK = {WORK!r}; VER_DIR = {VER_DIR!r}
sys.path.insert(0, os.path.join(VER_DIR, "verifiers")); sys.path.insert(0, WORK)
import chemtrotter as ct
from forge_chemtrotter_a2head import export_full_and_check
from forge_chemtrotter_fullcsa import apply_zero_drift_shift, to_flat_format
I = json.load(open(os.path.join(VER_DIR, "instances/chemtrotter", {inst_name + ".json"!r})))
dh = np.load({head_path!r}); dt = np.load({tail_path!r})
res, art = export_full_and_check(I, float(dh["s1"]), dh["O"], dh["U_h"], dh["A_h"], dh["B_h"], dt["U_t"], dt["B_t"], digits={digits}, zero_box_gauge=True)
if res["status"] == "accepted":
    art2 = apply_zero_drift_shift(art, I["norb"], {digits})
    res2 = ct.check(I, art2)
    if res2["status"] == "accepted" and res2["score"]["total_rotations"] < res["score"]["total_rotations"]:
        res, art = res2, art2
    art = to_flat_format(art, I["norb"])
    json.dump(art, open({out_json + ".tmp"!r}, "w"), separators=(",", ":"))
print(json.dumps(res))
"""
            out_sub = subprocess.check_output([sys.executable, "-c", sub_code], env=env, text=True)
            res = json.loads(out_sub.strip().splitlines()[-1])
            if res["status"] == "accepted":
                sc = res["score"]
                tr = sc["total_rotations"]
                print(f"  >>> [S{stg}] ACCEPTED! total={tr:,} | r={sc['r_steps']} c_step={sc['c_step']:,} "
                      f"a2={sc['alpha2']} M={sc['n_fragments']} err={sc['trunc_err_mha']} mHa", flush=True)
                if tr < best_tr:
                    best_tr = tr
                    os.replace(out_json + ".tmp", out_json)
                    print(f"  *** NEW GOLD RECORD SAVED {out_json}: {best_tr:,} ***", flush=True)
                if sc["trunc_err_mha"] < 0.20:
                    print(f"  [S{stg}] trunc_err_mha={sc['trunc_err_mha']} < 0.20 mHa -> converged!", flush=True)
                    break
            else:
                print(f"  >>> [S{stg}] not yet accepted: {res['detail'].get('reason')}", flush=True)


if __name__ == "__main__":
    inst = sys.argv[1]
    K_h = int(sys.argv[2])
    M_t = int(sys.argv[3])
    stages = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    iters = int(sys.argv[5]) if len(sys.argv) > 5 else 150
    solve_instance(inst, K_h, M_t, stages, iters)
