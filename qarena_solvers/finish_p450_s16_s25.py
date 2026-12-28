"""Resume trot-p450-58o from S15 (eps_rec=1.2674 mHa) -> S16..S25 (< 0.25 mHa, ~50B-58B vs #1=89.80B!)
with reg=0.0 (fast residual drop), zero-box gauge + zero-drift alpha-shift + flat format + official chemtrotter.check()!
"""
import os, sys, json, time, subprocess
import numpy as np

WORK = os.path.expanduser("~/qarena_work")
VER_DIR = os.path.join(WORK, "verifiers/chemtrotter/qarena-chemtrotter")
sys.path.insert(0, os.path.join(VER_DIR, "verifiers"))
sys.path.insert(0, WORK)
import chemtrotter as ct
from forge_chemtrotter_fast import joint_csa_fast, eval_exact_residual_matrix
from forge_chemtrotter_df_bliss import fmt_dec

inst_name = "trot-p450-58o"
I = json.load(open(os.path.join(VER_DIR, "instances/chemtrotter", f"{inst_name}.json")))
N, eta = I["norb"], I["nelec"]
digits = min(10, I["digits_max"])
iu0, iu1, s_pair, diag_mask, _ = ct._get_pair_tables(N)
m_pair = len(iu0)
_, _, G0, _, _ = ct.load_hamiltonian(I)

head_path = os.path.join(WORK, f"head_gold_{inst_name}_K10.npz")
out_tail  = os.path.join(WORK, f"tail_gold_{inst_name}_K10_M600_gold.npz")
out_json  = os.path.join(WORK, f"gold_{inst_name}_flat.json")

dh = np.load(head_path)
s1_opt, O_opt, U_h, A_h, B_h = float(dh["s1"]), dh["O"], dh["U_h"], dh["A_h"], dh["B_h"]
O_rd = np.zeros((N, N))
for p in range(N):
    for q in range(p, N):
        v = float(fmt_dec(O_opt[p, q], digits))
        O_rd[p, q] = O_rd[q, p] = v
ov = O_rd[iu0, iu1] * s_pair
uid = np.zeros(m_pair); uid[diag_mask] = 1.0
G_eff = 0.5 * ((G0 - np.outer(ov, uid) - np.outer(uid, ov)) + (G0 - np.outer(ov, uid) - np.outer(uid, ov)).T)
R_ex = -eval_exact_residual_matrix(U_h, B_h, G_eff, N)

dt = np.load(out_tail)
U_t, B_t = dt["U_t"], dt["B_t"]
R_cur = eval_exact_residual_matrix(U_t, B_t, R_ex, N)
print(f"Resumed {inst_name} S16..S25: ||R||_F={np.linalg.norm(R_cur):.4e} max||B||={np.max(np.linalg.norm(B_t, axis=(1,2))):.4f}", flush=True)

best_tr = 10**30
if os.path.exists(out_json):
    try:
        r0 = ct.check(I, json.load(open(out_json)))
        if r0["status"] == "accepted":
            best_tr = r0["score"]["total_rotations"]
            print(f"Existing gold {out_json}: {best_tr:,}", flush=True)
    except Exception:
        pass

for stg in range(16, 26):
    t0 = time.time()
    U_t, B_t = joint_csa_fast(
        R_ex, N, eta, 600, outer_rounds=1, iters_per_round=160,
        reg=0.0, target_frob=1e-7, bu_mask=None,
        U_init=U_t, B_init=B_t, label=f"p450-S{stg}-reg0")
    np.savez(out_tail, U_t=U_t, B_t=B_t)
    R_cur = eval_exact_residual_matrix(U_t, B_t, R_ex, N)
    rf = float(np.linalg.norm(R_cur))
    _, eps_hi = ct.cert_residual(np.zeros((N, N)), 0.0, R_cur, 1e-12, N, eta)
    eps_mha = float(eps_hi) * 1000.0
    bn = np.linalg.norm(B_t, axis=(1, 2))
    print(f"  [S{stg}] t={time.time()-t0:.1f}s ||R||_F={rf:.4e} eps_rec={eps_mha:.4f} mHa max||B||={np.max(bn):.4f}", flush=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"; env["OPENBLAS_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"
    sub_code = f"""
import os, sys, json, numpy as np
WORK = {WORK!r}; VER_DIR = {VER_DIR!r}
sys.path.insert(0, os.path.join(VER_DIR, "verifiers")); sys.path.insert(0, WORK)
import chemtrotter as ct
from forge_chemtrotter_a2head import export_full_and_check
from forge_chemtrotter_fullcsa import apply_zero_drift_shift, to_flat_format
I = json.load(open(os.path.join(VER_DIR, "instances/chemtrotter", {inst_name + ".json"!r})))
dh = np.load({head_path!r}); dt = np.load({out_tail!r})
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
        sc = res["score"]; tr = sc["total_rotations"]
        print(f"  >>> [S{stg}] ACCEPTED! total={tr:,} | r={sc['r_steps']} c_step={sc['c_step']:,} a2={sc['alpha2']} M={sc['n_fragments']} err={sc['trunc_err_mha']} mHa", flush=True)
        if tr < best_tr:
            best_tr = tr
            os.replace(out_json + ".tmp", out_json)
            print(f"  *** NEW GOLD RECORD SAVED {out_json}: {best_tr:,} (vs #1=89.80B!!) ***", flush=True)
        if sc["trunc_err_mha"] < 0.08:
            print("  Converged < 0.08 mHa!", flush=True)
            break
    else:
        print(f"  >>> [S{stg}] REJECTED: {res['detail'].get('reason')}", flush=True)
