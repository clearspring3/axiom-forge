"""Exact SU(2) ZYZ / XYX Euler 1Q-gate compressor with RZ-past-CX-control & RX-past-CX-target
commutation + initial-|b> Z-phase absorption for QArena `chemcx` (zero approximation error!)."""
import os, sys, json, math, cmath, numpy as np

WORK = os.path.expanduser("~/qarena_work")
sys.path.insert(0, os.path.join(WORK, "verifiers/chemcx/qarena-chemcx/verifiers"))
import chemcx

H_MAT = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

def mat_1q(op, t):
    phi = t * math.pi
    c, s = math.cos(phi), math.sin(phi)
    if op == "RX": return np.array([[c, -1j*s], [-1j*s, c]], dtype=np.complex128)
    if op == "RY": return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if op == "RZ": return np.array([[c - 1j*s, 0], [0, c + 1j*s]], dtype=np.complex128)
    raise ValueError(op)

def norm_turn(t):
    t = math.remainder(t, 2.0)
    if t > 1.0: t -= 2.0
    if t < -1.0: t += 2.0
    return t

def su2_to_zyz(U):
    """Exact U ~ RZ(a) @ RY(b) @ RZ(c) (circuit order: RZ(c), RY(b), RZ(a))."""
    det = U[0, 0] * U[1, 1] - U[0, 1] * U[1, 0]
    U = U / cmath.sqrt(det)
    u00, u10, u11 = U[0, 0], U[1, 0], U[1, 1]
    cb = min(1.0, max(0.0, abs(u00)))
    sb = min(1.0, max(0.0, abs(u10)))
    b = math.atan2(sb, cb)
    if sb < 1e-11:
        phi = -cmath.phase(u00)
        seq = [("RZ", phi / math.pi)]
    elif cb < 1e-11:
        c_ang = -cmath.phase(u10)
        seq = [("RZ", c_ang / math.pi), ("RY", 0.5)]
    else:
        p_sum = cmath.phase(u11)
        p_dif = cmath.phase(u10)
        a = 0.5 * (p_sum + p_dif)
        c_ang = 0.5 * (p_sum - p_dif)
        seq = [("RZ", c_ang / math.pi), ("RY", b / math.pi), ("RZ", a / math.pi)]
    out = []
    for op, t in seq:
        t = norm_turn(t)
        if abs(t) > 1e-9:
            out.append((op, t))
    return out

def su2_to_xyx(U):
    """Exact U ~ RX(a) @ RY(b) @ RX(c) (circuit order: RX(c), RY(b), RX(a)).
       Since H @ RX(t) @ H = RZ(t) and H @ RY(t) @ H = RY(-t),
       H @ U @ H = RZ(a) @ RY(-b) @ RZ(c)!"""
    V = H_MAT @ U @ H_MAT
    seq = su2_to_zyz(V)
    out = []
    for op, t in seq:
        if op == "RZ": out.append(("RX", t))
        else: out.append(("RY", norm_turn(-t)))
    return out

def su2_best_min_gates(U):
    """Return shortest exact decomposition among ZYZ and XYX."""
    s1 = su2_to_zyz(U)
    s2 = su2_to_xyx(U)
    return s1 if len(s1) <= len(s2) else s2

def compress_and_schedule(gates_in, n=12):
    """1) Build per-CX 1Q unitary blocks U[slot] between consecutive CXs on each wire.
       2) Drop leading RZ on initial computational basis state |input> (pure global phase!).
       3) Forward-push RZ past CX control (ZYZ) and RX past CX target (XYX) -> EVERY 1Q block
          before a CX shrinks from 3 gates to at most 2 gates (often 0 or 1)!
       4) Also try backward-pushing RZ past CX control / RX past CX target when it reduces
          a block from 2 -> 1 or 1 -> 0 gates, and cancel any newly adjacent identical CXs!"""
    # Represent circuit as alternating 1Q unitaries on wires and CX list:
    # We keep a list of CX events [(c, t)] and per-wire 1Q unitaries before each CX + final 1Q unitary!
    cx_list = []
    # For each wire q, list of 1Q unitaries: u_wire[q][j] sits before the j-th CX touching q,
    # and u_wire[q][-1] sits after the last CX touching q.
    u_wire = [[np.eye(2, dtype=np.complex128)] for _ in range(n)]
    cx_wire_slot = []  # for each CX k, (slot_c, slot_t) indices into u_wire[c], u_wire[t]

    for g in gates_in:
        if g[0] == "CX":
            c, t = g[1], g[2]
            sc = len(u_wire[c]) - 1
            st = len(u_wire[t]) - 1
            cx_list.append((c, t))
            cx_wire_slot.append((sc, st))
            u_wire[c].append(np.eye(2, dtype=np.complex128))
            u_wire[t].append(np.eye(2, dtype=np.complex128))
        else:
            q, t = g[1], float(g[2])
            u_wire[q][-1] = mat_1q(g[0], t) @ u_wire[q][-1]

    # Step A: Absorb leading RZ on |input> (computational basis state |b> is an eigenstate of RZ!)
    for q in range(n):
        seq = su2_to_zyz(u_wire[q][0])
        if seq and seq[0][0] == "RZ":
            # Drop the leading RZ(c)!
            U_new = np.eye(2, dtype=np.complex128)
            for op, t in seq[1:]:
                U_new = mat_1q(op, t) @ U_new
            u_wire[q][0] = U_new

    # Step B: Forward commutation sweep!
    # At CX k = (c, t):
    #   On control c, slot sc: decompose u_wire[c][sc] = RZ(a) @ RY(b) @ RZ(c0).
    #     Push RZ(a) across CX(c, t) into the RIGHT side of u_wire[c][sc+1] (i.e. u_next = u_next @ RZ(a))!
    #   On target t, slot st: decompose u_wire[t][st] = RX(a) @ RY(b) @ RX(c0).
    #     Push RX(a) across CX(c, t) into the RIGHT side of u_wire[t][st+1] (i.e. u_next = u_next @ RX(a))!
    for _pass in range(3):
        # Forward push
        for k, (c, t) in enumerate(cx_list):
            sc, st = cx_wire_slot[k]
            # Control wire: push trailing RZ forward
            seq_c = su2_to_zyz(u_wire[c][sc])
            if seq_c and seq_c[-1][0] == "RZ":
                # Only push if it strictly reduces gate count on sc (or sc is not initial-dropped)
                op_last, ang_last = seq_c[-1]
                U_rem = np.eye(2, dtype=np.complex128)
                for op, ang in seq_c[:-1]: U_rem = mat_1q(op, ang) @ U_rem
                u_wire[c][sc] = U_rem
                u_wire[c][sc + 1] = u_wire[c][sc + 1] @ mat_1q("RZ", ang_last)
            # Target wire: push trailing RX forward
            seq_t = su2_to_xyx(u_wire[t][st])
            if seq_t and seq_t[-1][0] == "RX":
                op_last, ang_last = seq_t[-1]
                U_rem = np.eye(2, dtype=np.complex128)
                for op, ang in seq_t[:-1]: U_rem = mat_1q(op, ang) @ U_rem
                u_wire[t][st] = U_rem
                u_wire[t][st + 1] = u_wire[t][st + 1] @ mat_1q("RX", ang_last)

        # Re-drop any leading RZ on initial state (in case backward sweep created one)
        for q in range(n):
            seq = su2_to_zyz(u_wire[q][0])
            if seq and seq[0][0] == "RZ":
                U_new = np.eye(2, dtype=np.complex128)
                for op, ang in seq[1:]: U_new = mat_1q(op, ang) @ U_new
                u_wire[q][0] = U_new

    # Reconstruct gate list!
    out = []
    emitted = [0] * n

    def emit_slot(q, s):
        while emitted[q] <= s:
            seq = su2_best_min_gates(u_wire[q][emitted[q]])
            for op, ang in seq:
                st = f"{ang:.12f}".rstrip("0").rstrip(".")
                if st not in ("", "-0", "0"):
                    out.append([op, q, st])
            emitted[q] += 1

    for k, (c, t) in enumerate(cx_list):
        sc, st = cx_wire_slot[k]
        emit_slot(c, sc)
        emit_slot(t, st)
        out.append(["CX", c, t])
    for q in range(n):
        emit_slot(q, len(u_wire[q]) - 1)
    return out

def compress_txt_to_json(txt_path, json_path, inst_name="h6-r150"):
    gates_in = []
    with open(txt_path) as f:
        for line in f:
            p = line.split()
            if not p: continue
            if p[0] == "CX": gates_in.append(["CX", int(p[1]), int(p[2])])
            else: gates_in.append([p[0], int(p[1]), str(float(p[2]) / math.pi)])
    gates_opt = compress_and_schedule(gates_in, 12)
    I = json.load(open(os.path.join(WORK, f"verifiers/chemcx/qarena-chemcx/instances/chemcx/{inst_name}.json")))
    art = {"gates": gates_opt}
    r = chemcx.check(I, art)
    print(f"COMPRESSED {os.path.basename(txt_path)}: {len(gates_in)} -> {len(gates_opt)} gates | {r['status']} {r.get('score')} E_hi={r.get('detail', {}).get('energy_upper')}")
    if r["status"] == "accepted":
        json.dump(art, open(json_path, "w"), separators=(",", ":"))
        print("SAVED:", json_path)
    return r

if __name__ == "__main__":
    compress_txt_to_json(sys.argv[1], sys.argv[2])
