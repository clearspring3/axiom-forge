import sys, json, time, random, itertools
import numpy as np
exec(open('qrom_pair12_pre.py').read())
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 1)

NA = 128
# form bit layout: bit 0 = constant (X), bits 1..127 = A monomial m, bits 128..143 = B wire k
def a_form(truth):
    anf = mobius_128(truth.astype(np.uint8))
    f = 0
    for m in np.flatnonzero(anf):
        f |= 1 << int(m)
    return f
def b_form(u):
    f = 0
    for k in np.flatnonzero(u):
        f |= 1 << (128 + int(k))
    return f
pc = lambda x: bin(x).count('1')

def min_basis(V):
    """matroid greedy: min total ANF weight basis of the row space of V (rk x 128 truth tables)."""
    rk = V.shape[0]
    # all nonzero combinations
    combos = np.zeros((1 << rk, NA), dtype=np.uint8)
    for i in range(rk):
        blk = 1 << i
        combos[blk:2 * blk] = combos[:blk] ^ V[i]
    anfs = combos.copy()
    for i in range(7):
        step = 1 << i
        a = anfs.reshape(-1, NA // (2 * step), 2, step)
        a[:, :, 1, :] ^= a[:, :, 0, :]
    w = anfs.reshape(1 << rk, NA).sum(1)
    order = np.argsort(w[1:], kind='stable') + 1
    basis_coef = []  # combination indices (bitmask over original rows)
    piv = {}
    for c in order:
        x = int(c)
        y = x
        for b in sorted(piv, reverse=True):
            if y >> b & 1:
                y ^= piv[b]
        if y:
            piv[y.bit_length() - 1] = y
            basis_coef.append(x)
            if len(basis_coef) == rk:
                break
    R = np.array([[x >> i & 1 for i in range(rk)] for x in basis_coef], dtype=np.uint8)  # rk x rk
    return R

def gf2_inv_sq(M):
    return gf2_inv(M)

items = []   # list of (target wire, formA, formB) per CCX
pure = []    # per output: CX forms into target
t1 = time.time()
for out_i in range(n_b):
    tgt = 12 + out_i
    T_b = ((T_tab >> out_i) & 1).astype(np.uint8)
    C_B = (MB_inv @ T_b) % 2
    pure_A = C_B[0].copy()
    pure_B = np.zeros(17, dtype=np.uint8)
    U, Vm = gf2_factor(C_B[1:])
    rk = Vm.shape[0]
    R = min_basis(Vm)
    Vn = (R @ Vm) % 2
    Un = (U @ gf2_inv(R)) % 2
    assert np.array_equal((Un @ Vn) % 2, (U @ Vm) % 2)
    # pairing: try random pairings, keep the one with lowest (form weights + leftover weights)
    best = None
    idx = list(range(rk))
    for trial in range(200):
        if trial:
            random.shuffle(idx)
        cost = 0; its = []; pA = pure_A.copy(); pB = pure_B.copy()
        p = 0
        while p < rk:
            if p + 1 < rk:
                i0, i1 = idx[p], idx[p + 1]
                a0, a1 = Vn[i0], Vn[i1]; u0, u1 = Un[:, i0], Un[:, i1]
                f44 = a_form(a0) | b_form(u1); f45 = a_form(a1) | b_form(u0)
                pA = pA ^ (a0 & a1)
                pB = pB ^ (((B_truth_16 @ u0) % 2) & ((B_truth_16 @ u1) % 2))
                p += 2
            else:
                i0 = idx[p]; f44 = a_form(Vn[i0]); f45 = b_form(Un[:, i0]); p += 1
            its.append((tgt, f44, f45)); cost += pc(f44) + pc(f45)
        cB = (MB_inv @ pB) % 2
        pf = a_form(pA) ^ (1 if cB[0] else 0)
        for k in range(16):
            if cB[1 + k]:
                pf ^= 1 << (128 + k)
        cost_tot = cost * 0.55 + pc(pf)   # forms are paid ~once via transitions; leftovers paid fully
        if best is None or cost_tot < best[0]:
            best = (cost_tot, its, pf)
    items += best[1]
    pure.append((tgt, best[2]))
print(f"forms built {time.time()-t1:.1f}s items {len(items)} pure CX {sum(pc(f) for _,f in pure)} raw form weight {sum(pc(a)+pc(b) for _,a,b in items)}", flush=True)


import pickle
pickle.dump((items,pure),open('items.pkl','wb'))
NREG=int(sys.argv[3]) if len(sys.argv)>3 else 2
regw=[44,45]+[178+i for i in range(NREG-2)]
def emit_delta(w, old, new, ops):
    d = old ^ new
    if d & 1: ops.append(['X', w])
    for m in range(1, 128):
        if d >> m & 1: ops.append(['CX', A_wire_list[m], w])
    for k in range(16):
        if d >> (128 + k) & 1: ops.append(['CX', B_wires_16[k], w])
def best_load(regs,i,a,excl):
    """cost and plan to set register i to form a, optionally XORing one other register j (not in excl)"""
    c0=pc(regs[i]^a); best=(c0,None)
    for j in range(NREG):
        if j==i or j in excl: continue
        c=1+pc(regs[i]^regs[j]^a)
        if c<best[0]: best=(c,j)
    return best
regs=[0]*NREG; left=set(range(len(items))); mid=[]
while left:
    best=None
    for k in left:
        _,a,b=items[k]
        for i in range(NREG):
            ci,ji=best_load(regs,i,a,())
            for j in range(NREG):
                if i==j: continue
                # after loading i, load j (may use registers other than i? i changed: allow using new i)
                r2=list(regs); r2[i]=a
                cj,jj=best_load(r2,j,b,())
                c=ci+cj
                if best is None or c<best[0]: best=(c,k,i,j,ji,jj)
    c,k,i,j,ji,jj=best; left.remove(k); tgt,a,b=items[k]
    for (reg,form,src) in ((i,a,ji),(j,b,jj)):
        if src is not None:
            mid.append(['CX',regw[src],regw[reg]]); regs[reg]^=regs[src]
        emit_delta(regw[reg],regs[reg],form,mid); regs[reg]=form
    mid.append(['CCX',regw[i],regw[j],tgt])
for i in range(NREG): emit_delta(regw[i],regs[i],0,mid)
for tgt, f in pure: emit_delta(tgt, 0, f, mid)
MXMODE = len(sys.argv)>4 and sys.argv[4]=='mx'
post=[]
if MXMODE:
    nrec=0
    for op in reversed(pre_ops):
        if op[0]=='CCX' and 46<=op[3]<=177:
            post += [['MX',op[3]], ['PCZ',op[1],op[2],[nrec],1], ['RZ',op[3]]]; nrec+=1
        else: post.append(op)
else: post=list(reversed(pre_ops))
full = pre_ops + mid + post
st = []
for op in full:
    if st and st[-1] == op: st.pop()
    else: st.append(op)
full = st
art = {"ancillas": 134+NREG-2, "ops": full}
print('NREG',NREG,'CCX', sum(1 for o in full if o[0]=='CCX'), 'gates', len(full), flush=True)
out = f'/home/winterresearch/qarena_kiro_work/qrom/pair12{"mx" if MXMODE else ""}_{len(full)}_r{NREG}.json'
json.dump(art, open(out, 'w'))
res = qrom.verify('pair12-b32-wide-mx' if MXMODE else 'pair12-b32-wide', art)
print('VERIFY', res.get('status'), res.get('score'), out)
