"""Export & officially verify forge_hamevo_brick.c output against QArena hamevo.check() (python-flint)!"""
import os, sys, json, math
import numpy as np

WORK = os.path.expanduser("~/qarena_work")
VER = os.path.join(WORK, "verifiers/hamevo/qarena-hamevo")
sys.path.insert(0, os.path.join(VER, "verifiers"))
import hamevo

def export_brick(param_txt, out_json, prune_tol=1e-9):
    I = json.load(open(os.path.join(VER, "instances/hamevo/hev-heis8.json")))
    lines = open(param_txt).read().strip().splitlines()
    n_layers, n_params, use_z8, est_spec = lines[0].split()
    n_layers, use_z8 = int(n_layers), int(use_z8)

    def mk_p(ops):
        s = ["I"] * 8
        for q, ch in ops.items(): s[q] = ch
        return "".join(s)

    DEN = 10**12
    rots = []
    def add_rot(p_str, ang):
        # Wrap ang into (-pi, pi]
        ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
        if abs(ang) < prune_tol: return
        num = int(round(ang * DEN))
        if num == 0: return
        g = math.gcd(abs(num), DEN)
        rots.append([p_str, num // g, DEN // g])

    for line in lines[1:]:
        parts = line.split()
        tp, cnt = int(parts[0]), int(parts[1])
        vals = [float(x) for x in parts[2:]]
        if tp == 0 or tp == 1:
            for k in range(4):
                b = 2 * k + tp
                q0, q1 = b, (b + 1) & 7
                beta, gamma = vals[2 * k], vals[2 * k + 1]
                add_rot(mk_p({q0: "X", q1: "X"}), beta)
                add_rot(mk_p({q0: "Y", q1: "Y"}), beta)
                add_rot(mk_p({q0: "Z", q1: "Z"}), gamma)
        else:
            idx = 0
            for q in range(8):
                if not use_z8 and q == 2: continue
                add_rot(mk_p({q: "Z"}), vals[idx])
                idx += 1

    art = {"rotations": rots}
    print(f"Exported {len(rots)} rotations (est_spec={est_spec}) -> running official python-flint verifier...", flush=True)
    res = hamevo.check(I, art)
    print("OFFICIAL VERIFIER:", json.dumps(res, indent=2), flush=True)
    if res["status"] == "accepted":
        json.dump(art, open(out_json, "w"), separators=(",", ":"))
        print(f"*** VERIFIED GOLD #1 SAVED -> {out_json} ({res['score']}) ***", flush=True)
    return res

if __name__ == "__main__":
    export_brick(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9)
