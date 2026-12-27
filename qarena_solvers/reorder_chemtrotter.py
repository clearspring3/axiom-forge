"""Ultra-Low-RAM (< 100 MB) Exact Fragment Reordering Optimizer for large chemtrotter artifacts (54o/56o/58o).
Computes only hr_hi per fragment (O(1) RAM), then evaluates top candidate orderings via official ct.check()!
"""
import os, sys, json, time
import numpy as np

WORK = os.path.expanduser("~/qarena_work")
VER_DIR = os.path.join(WORK, "verifiers/chemtrotter/qarena-chemtrotter")
sys.path.insert(0, os.path.join(VER_DIR, "verifiers"))
import chemtrotter as ct


def optimize_order(inst_name, in_json, out_json):
    t0 = time.time()
    I = json.load(open(os.path.join(VER_DIR, "instances/chemtrotter", f"{inst_name}.json")))
    art = json.load(open(in_json))
    N, eta = I["norb"], I["nelec"]
    parsed = ct.parse_artifact(art, I)
    frags = parsed["fragments"]
    M = len(frags)

    hr_hi_list = []
    is_1b = []
    for fr in frags:
        da_m = 1e-12
        db_m = 1e-12
        _, hr_hi = ct.cert_hr_frag(fr["alpha"], da_m, fr["beta"], db_m, N, eta)
        hr_hi_list.append(float(hr_hi))
        is_1b.append(len(fr["beta"]) == 0 or float(np.max(np.abs(fr["beta"]))) == 0.0)

    idx_1b = [i for i in range(M) if is_1b[i]]
    idx_2b = [i for i in range(M) if not is_1b[i]]
    print(f"[{time.time()-t0:.1f}s] {inst_name}: M={M} (1b={idx_1b}), top12 hr_hi={sorted([round(x,2) for x in hr_hi_list], reverse=True)[:12]}", flush=True)

    base = list(range(M))
    cands = [
        ("head_tail_desc", base[:11] + sorted(base[11:], key=lambda i: -hr_hi_list[i])),
        ("head_tail_asc",  base[:11] + sorted(base[11:], key=lambda i: hr_hi_list[i])),
        ("tail_desc_head", sorted(base[11:], key=lambda i: -hr_hi_list[i]) + base[:11]),
    ]

    best_tr = 10**30
    best_art = None
    best_name = None
    for name, ord_c in cands:
        cand_art = {
            "instance": art["instance"],
            "s1": art["s1"],
            "O": art["O"],
            "fragments": [art["fragments"][i] for i in ord_c],
        }
        t1 = time.time()
        res = ct.check(I, cand_art)
        if res["status"] == "accepted":
            sc = res["score"]
            tr = sc["total_rotations"]
            mark = ""
            if tr < best_tr:
                best_tr = tr; best_art = cand_art; best_name = name; mark = " *** NEW BEST ***"
                json.dump(best_art, open(out_json, "w"), separators=(",", ":"))
            print(f"  [{name:16s} {time.time()-t1:4.1f}s] total={tr:14,} | r={sc['r_steps']:5d} a2={sc['alpha2']:10.2f} err={sc['trunc_err_mha']:.4f}{mark}", flush=True)
        else:
            print(f"  [{name:16s} {time.time()-t1:4.1f}s] REJECTED: {res['detail'].get('reason')}", flush=True)
    print(f"DONE {inst_name}: best={best_name} total={best_tr:,} -> {out_json}", flush=True)


if __name__ == "__main__":
    optimize_order(sys.argv[1], sys.argv[2], sys.argv[3])
