"""Stitch exact 3-CX cut + N_b-tapered V5_L + V5_R + Phase 3+4 tail into 12-qubit h6-r150 circuit!"""
import os, sys, json, math, numpy as np

WORK = os.path.expanduser("~/qarena_work")
sys.path.insert(0, os.path.join(WORK, "verifiers/chemcx/qarena-chemcx/verifiers"))
import chemcx

def make_2q_real_prep(q4, q5, amps):
    """Exact 1-CX prep from |00> of amps[0]|00> + amps[1]|01> + amps[2]|10> + amps[3]|11> (q4=bit0, q5=bit1)."""
    # Matrix M[b4, b5] = [[a00, a01], [a10, a11]]
    M = np.array([[amps[0], amps[1]], [amps[2], amps[3]]], dtype=np.float64)
    U, s, Vt = np.linalg.svd(M)
    if np.linalg.det(U) < 0: U[:, 1] *= -1; Vt[1, :] *= -1
    if np.linalg.det(Vt) < 0: U[:, 1] *= -1; s[1] *= -1  # wait: keep U, Vt in SO(2)!
    # Re-do cleanly: U, V in SO(2), s0 >= 0, s1 can be signed!
    U, s, Vt = np.linalg.svd(M)
    if np.linalg.det(U) < 0: U[:, 1] *= -1; s[1] *= -1
    if np.linalg.det(Vt) < 0: Vt[1, :] *= -1; s[1] *= -1
    # Prepare (s0|00> + s1|11>) from |00>: RY(q4, atan2(s1, s0)) then CX(q4, q5)!
    th_s = math.atan2(s[1], s[0])
    # U = [[cos(a), -sin(a)], [sin(a), cos(a)]] -> RY(q4, a)
    th_u = math.atan2(U[1, 0], U[0, 0])
    # V = Vt.T = [[cos(b), -sin(b)], [sin(b), cos(b)]] -> RY(q5, b)
    V = Vt.T
    th_v = math.atan2(V[1, 0], V[0, 0])
    return [
        ("RY", q4, th_s),
        ("CX", q4, q5),
        ("RY", q4, th_u),
        ("RY", q5, th_v),
    ]

def load_txt_circ(path, q_off):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p: continue
            if p[0] == "CX": out.append(("CX", int(p[1]) + q_off, int(p[2]) + q_off))
            else: out.append((p[0], int(p[1]) + q_off, float(p[2])))
    return out

def stitch(ncL, ncR, out_txt, suffix="b"):
    d = np.load(os.path.join(WORK, "iso_schmidt_5302.npz"))
    sv = d["sv"]
    sv = sv / np.linalg.norm(sv)
    cx72_idx = int(d["cx72_idx"])
    art5302 = json.load(open(os.path.join(WORK, "our_5302_h6_115.json")))
    tail = art5302["gates"][cx72_idx:]

    ops = []
    # 1. Flip |111111000000> -> |000000000000>: RY(q, -pi/2) maps |1> -> |0> with +1 sign!
    for q in range(6):
        ops.append(("RY", q, -math.pi / 2.0))
    # 2. Exact 1-CX prep on (q4, q5):
    #    inL = [0 (00), 32 (q5=1 -> 01), 48 (q4=1,q5=1 -> 11), 16 (q4=1 -> 10)]
    #    Wait: amps order for make_2q_real_prep is (b4=0,b5=0), (b4=0,b5=1), (b4=1,b5=0), (b4=1,b5=1)
    #    = [sv[0], sv[1], sv[3], sv[2]]!
    ops.extend(make_2q_real_prep(4, 5, [sv[0], sv[1], sv[3], sv[2]]))
    # 3. Copy (q4, q5) -> (q10, q11) and flip q11 (2 CX!):
    ops.append(("CX", 4, 10))
    ops.append(("CX", 5, 11))
    ops.append(("RX", 11, math.pi / 2.0))
    # 4. V5_L on qubits 0..5 + 2-CX N_b parity restore CX(1,5), CX(3,5)!
    ops.extend(load_txt_circ(os.path.join(WORK, f"iso5_L_{ncL}{suffix}.txt"), 0))
    ops.append(("CX", 1, 5))
    ops.append(("CX", 3, 5))
    # 5. V5_R on qubits 6..11 + 2-CX N_b parity restore CX(7,11), CX(9,11)!
    ops.extend(load_txt_circ(os.path.join(WORK, f"iso5_R_{ncR}{suffix}.txt"), 6))
    ops.append(("CX", 7, 11))
    ops.append(("CX", 9, 11))
    # 6. Exact Phase 3+4 tail from 5302!
    for g in tail:
        if g[0] == "CX": ops.append(("CX", g[1], g[2]))
        else:
            t = float(g[2])
            if abs(t) > 1e-6: ops.append((g[0], g[1], t * math.pi))

    ncx = sum(1 for o in ops if o[0] == "CX")
    with open(out_txt, "w") as f:
        for o in ops:
            if o[0] == "CX": f.write(f"CX {o[1]} {o[2]}\n")
            else: f.write(f"{o[0]} {o[1]} {o[2]:.17g}\n")
    print(f"Stitched ncL={ncL} ncR={ncR} -> TOTAL CX = {ncx} (ops={len(ops)}) saved to {out_txt}")

def txt_to_verified_json(txt_path, json_path):
    gates = []
    with open(txt_path) as f:
        for line in f:
            p = line.split()
            if not p: continue
            if p[0] == "CX": gates.append(["CX", int(p[1]), int(p[2])])
            else:
                q = int(p[1]); phi = float(p[2])
                t = math.remainder(phi / math.pi, 2.0)
                if t > 1.0: t -= 2.0
                if t < -1.0: t += 2.0
                if abs(t) < 1e-9: continue
                s = f"{t:.12f}".rstrip("0").rstrip(".")
                if s in ("", "-0", "0"): continue
                gates.append([p[0], q, s])
    I = json.load(open(os.path.join(WORK, "verifiers/chemcx/qarena-chemcx/instances/chemcx/h6-r150.json")))
    art = {"gates": gates}
    r = chemcx.check(I, art)
    print("OFFICIAL VERIFY:", r["status"], r.get("score"), r.get("detail", {}).get("energy_upper") or r.get("detail", {}).get("reason", "")[:120])
    if r["status"] == "accepted":
        json.dump(art, open(json_path, "w"), separators=(",", ":"))
        print("SAVED VERIFIED GOLD JSON:", json_path)
    return r

if __name__ == "__main__":
    if sys.argv[1] == "stitch":
        stitch(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "b")
    elif sys.argv[1] == "verify":
        txt_to_verified_json(sys.argv[2], sys.argv[3])
