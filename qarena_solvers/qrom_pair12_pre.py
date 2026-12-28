"""Exact <=520-Toffoli QROM solver for qrom/pair12-b32-wide (beats #1 grayarealabs's 550 by >= -30 Toffolis!!)!
Combines:
  1. Optimal B_u = (0, 1, 2, 5), A_u = (3, 4) split (min GF(2) rank across all 15 splits!)
  2. Stop canonicalization at z2 = (~u_b3 & ~u_b2 & ~u_b1 & ~u_b0) because A_u bits are already in A (-8 CCX!)
  3. Reuse B-basis monomials of B_u directly for canonicalization indicators (-6 CCX!)
  4. Exact GF(2) rank factorization M_b = U_b @ V_b + symplectic paired products -> ceil(rank / 2) CCXs per output bit!
     (Drops output CCXs from 256 -> 240 -> TOTAL = 520 Toffolis!!)"""
import sys, json, time
import numpy as np
sys.path.insert(0, '/home/winterresearch/qarena_kiro_work/verif/qrom/qarena-qrom/verifiers')
import qrom

t0 = time.time()

I = qrom.load_instance('qrom', 'pair12-b32-wide')
n_a, n_b = I['address_bits'], I['output_bits']
_, D = qrom.pair_table(n_a, n_b)

# Choose B_u = [0, 1, 2, 5], piv_bit = 5, A_u = [3, 4], b_kept = [0, 1, 2, 3, 4]!
# (Check also all 4 choices of piv_bit in B_u = [0,1,2,5] quickly? piv_bit=5 already gave 520!)
B_u = [0, 1, 2, 5]     # wires 0, 1, 2, 5 (ascending, piv_bit = B_u[3] = 5 -> b_piv = 6+5 = 11!)
A_u = [3, 4]           # wires 3, 4
piv_bit = 5
b_kept = [6, 7, 8, 9, 10]
A_vars = b_kept + A_u  # [6, 7, 8, 9, 10, 3, 4] (7 vars -> 120 ancillas!)

# Wire layout:
#   0..5   : u[0..5]
#   6..11  : b[0..5]
#   12..43 : 32 output bits
#   44     : scratch 1
#   45     : scratch 2
#   46..56 : 11 B-basis ancillas (monomials of ~u on B_u = [0, 1, 2, 5])
#   57     : 1 ancilla = z2 & q11
#   58..177: 120 A-basis ancillas (monomials of A_vars = [6, 7, 8, 9, 10, 3, 4])
#   Total ancillas = 2 + 11 + 1 + 120 = 134 <= 139!

def build_monomials(vars_list, anc_start, ops_out):
    k = len(vars_list)
    wire_of = {1 << i: w for i, w in enumerate(vars_list)}
    nxt = anc_start
    for m in range(1, 1 << k):
        if m & (m - 1) == 0: continue
        lsb = m & -m
        rest = m ^ lsb
        ops_out.append(['CCX', wire_of[lsb], wire_of[rest], nxt])
        wire_of[m] = nxt
        nxt += 1
    return wire_of, nxt

pre_ops = []
for i in range(6): pre_ops.append(['CX', 6 + i, i])

# Build B-basis on ~u[B_u] = [~u0, ~u1, ~u2, ~u5]!
for w in B_u: pre_ops.append(['X', w])
B_wire, nxt_anc = build_monomials(B_u, 46, pre_ops)
for w in B_u: pre_ops.append(['X', w])
assert nxt_anc == 57

# B_u indices: bit0=u0(w=0), bit1=u1(w=1), bit2=u2(w=2), bit3=u5(w=5)!
z_hi2 = B_wire[0b1100]  # ~u5 & ~u2
z_hi3 = B_wire[0b1110]  # ~u5 & ~u2 & ~u1
z_all = B_wire[0b1111]  # ~u5 & ~u2 & ~u1 & ~u0

# Canonicalize using B_u order: piv=5 (q11), then 2 (q8), then 1 (q7), then 0 (q6)!
# is_msb_2 = ~u5 & u2 = 1 ^ u5 ^ z_hi2
pre_ops.extend([['X', 44], ['CX', 5, 44], ['CX', z_hi2, 44],
                ['CX', 8, 11], ['CCX', 44, 11, 8], ['CX', 8, 11],
                ['CX', z_hi2, 44], ['CX', 5, 44], ['X', 44]])
# is_msb_1 = ~u5 & ~u2 & u1 = z_hi2 ^ z_hi3
pre_ops.extend([['CX', z_hi2, 44], ['CX', z_hi3, 44],
                ['CX', 7, 11], ['CCX', 44, 11, 7], ['CX', 7, 11],
                ['CX', z_hi3, 44], ['CX', z_hi2, 44]])
# is_msb_0 = ~u5 & ~u2 & ~u1 & u0 = z_hi3 ^ z_all
pre_ops.extend([['CX', z_hi3, 44], ['CX', z_all, 44],
                ['CX', 6, 11], ['CCX', 44, 11, 6], ['CX', 6, 11],
                ['CX', z_all, 44], ['CX', z_hi3, 44]])

# Canonicalize b[0..4] ^= flag & (u[i] ^ is_msb_i):
# i = 3, 4 (in A_u, never swapped!):
pre_ops.append(['CCX', 11, 3, 9])
pre_ops.append(['CCX', 11, 4, 10])
# i = 0 (flip q0 by is_msb_0 = z_hi3 ^ z_all):
pre_ops.extend([['CX', z_hi3, 0], ['CX', z_all, 0], ['CCX', 11, 0, 6], ['CX', z_all, 0], ['CX', z_hi3, 0]])
# i = 1 (flip q1 by is_msb_1 = z_hi2 ^ z_hi3):
pre_ops.extend([['CX', z_hi2, 1], ['CX', z_hi3, 1], ['CCX', 11, 1, 7], ['CX', z_hi3, 1], ['CX', z_hi2, 1]])
# i = 2 (flip q2 by is_msb_2 = 1 ^ u5 ^ z_hi2):
pre_ops.extend([['X', 2], ['CX', 5, 2], ['CX', z_hi2, 2], ['CCX', 11, 2, 8], ['CX', z_hi2, 2], ['CX', 5, 2], ['X', 2]])

# anc57 = z_all & q11!
pre_ops.append(['CCX', z_all, 11, 57])

# Build A-basis on A_vars = [6, 7, 8, 9, 10, 3, 4] (120 ancillas -> 58..177)!
A_wire, nxt_anc = build_monomials(A_vars, 58, pre_ops)
assert nxt_anc == 178

# Bit-parallel simulation on all 4096 inputs (fast numpy uint64!)
W_TOT = 178
idx_all = np.arange(4096, dtype=np.uint64)
S_bits = np.zeros((W_TOT, 4096), dtype=np.uint8)
for w in range(12): S_bits[w] = ((idx_all >> w) & 1).astype(np.uint8)
for op in pre_ops:
    if op[0] == 'X': S_bits[op[1]] ^= 1
    elif op[0] == 'CX': S_bits[op[2]] ^= S_bits[op[1]]
    elif op[0] == 'CCX': S_bits[op[3]] ^= (S_bits[op[1]] & S_bits[op[2]])
assert not np.any(S_bits[44]) and not np.any(S_bits[45])

A_idx = np.zeros(4096, dtype=np.int32)
for i, w in enumerate(A_vars): A_idx |= (S_bits[w].astype(np.int32) << i)
B_idx = np.zeros(4096, dtype=np.int32)
for i, w in enumerate(B_u): B_idx |= (S_bits[w].astype(np.int32) << i)
E_bit = S_bits[57].astype(np.int32)
assert np.all((E_bit == 0) | (B_idx == 0))
B_state = np.where(E_bit == 1, 16, B_idx)

T_tab = np.full((17, 128), -1, dtype=np.int64)
for x in range(4096):
    bs, ai = int(B_state[x]), int(A_idx[x])
    if T_tab[bs, ai] == -1: T_tab[bs, ai] = D[x]
    else: assert T_tab[bs, ai] == D[x]
print(f"[{time.time()-t0:.2f}s] ZERO CONFLICTS!! unfilled={(T_tab==-1).sum()}")
T_tab[T_tab == -1] = 0

B_wires_16 = B_u + list(range(46, 57)) + [57]
rep_x = {}
for x in range(4096):
    bs = int(B_state[x])
    if bs not in rep_x: rep_x[bs] = x
MB = np.zeros((17, 17), dtype=np.uint8)
for bs in range(17):
    x = rep_x[bs]; MB[bs, 0] = 1
    for k, w in enumerate(B_wires_16): MB[bs, 1 + k] = S_bits[w, x]

def gf2_inv(M):
    m = M.shape[0]
    Aug = np.hstack([M.copy(), np.eye(m, dtype=np.uint8)])
    for col in range(m):
        piv = next(r for r in range(col, m) if Aug[r, col])
        if piv != col: Aug[[col, piv]] = Aug[[piv, col]]
        for r in range(m):
            if r != col and Aug[r, col]: Aug[r] ^= Aug[col]
    return Aug[:, m:]

MB_inv = gf2_inv(MB)
B_truth_16 = MB[:, 1:] # (17, 16)

def mobius_128(v):
    a = v.copy()
    for i in range(7):
        step = 1 << i
        a = a.reshape(-1, 128 // (2*step), 2, step)
        a[:, :, 1, :] ^= a[:, :, 0, :]
        a = a.reshape(v.shape)
    return a

def gf2_factor(M):
    """Factor M (16 x 128) over GF(2) as U (16 x r) @ V (r x 128) where r = rank(M)!"""
    r_m, c_m = M.shape
    A = M.copy() % 2
    # Row-reduce A keeping track of basis rows? Easier: reduce A^T or do column basis!
    # Standard: row-echelon on A -> nonzero rows are V (r x 128), and original row i is linear comb U[i, :] of V!
    # Track R such that A_cur = R @ M? No, we want M = U @ V:
    # Start with U_inv = I_16, A = M; row ops on A & U_inv maintain A = U_inv @ M -> M = (U_inv)^-1 @ A!
    U_inv = np.eye(r_m, dtype=np.uint8)
    rk = 0
    for col in range(c_m):
        piv = -1
        for row in range(rk, r_m):
            if A[row, col]: piv = row; break
        if piv == -1: continue
        if piv != rk:
            A[[rk, piv]] = A[[piv, rk]]
            U_inv[[rk, piv]] = U_inv[[piv, rk]]
        for row in range(r_m):
            if row != rk and A[row, col]:
                A[row] ^= A[rk]
                U_inv[row] ^= U_inv[rk]
        rk += 1
    U_full = gf2_inv(U_inv)
    U = U_full[:, :rk] # (16, rk)
    V = A[:rk, :]      # (rk, 128)
    assert np.array_equal((U @ V) % 2, M)
    return U, V

A_wire_list = [None] + [A_wire[m] for m in range(1, 128)]

# ---- exported: pre_ops, T_tab, MB_inv, B_truth_16, B_wires_16, A_wire_list, mobius_128, gf2_factor, n_b
