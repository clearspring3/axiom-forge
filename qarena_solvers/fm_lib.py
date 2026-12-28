import json, sys, copy, math, itertools
from collections import defaultdict
sys.path.insert(0, '/home/winterresearch/qarena_asm_work/qarena_verifiers/factorymove/qarena-factorymove/verifiers')
import factorymove as fm

def load_instance(name='factory-move-f3-n4'):
    I = json.load(open(f'/home/winterresearch/qarena_asm_work/qarena_verifiers/factorymove/qarena-factorymove/instances/factorymove/{name}.json'))
    g = fm.geometry(I)
    g.pickup = I['pickup_ns']
    g.deposit = I['deposit_ns']
    return I, g

def job_info(I, g, moves):
    src = [m[0] for m in moves]
    dst = [m[1] for m in moves]
    cmap, rmap = {}, {}
    for u, v in moves:
        (ux, uy), (vx, vy) = g.traps[u], g.traps[v]
        if cmap.setdefault(ux, vx) != vx: return None
        if rmap.setdefault(uy, vy) != vy: return None
    for M in (cmap, rmap):
        ks = sorted(M)
        if any(not (M[a] < M[b]) for a, b in zip(ks, ks[1:])): return None
    rows = set(rmap); srcset = set(src)
    grid = [t for ix in cmap for iy, t in g.by_x.get(ix, ()) if iy in rows and t not in srcset]
    T = max(g.move_ns(g.d2(u, v)) for u, v in moves)
    return set(src), set(dst), set(grid), I['pickup_ns'] + T + I['deposit_ns']

def split_phases(I, g, art):
    pulses = art['pulses']
    phase_starts = [I['init_ns']] + [t + I['pulse_ns'] for t in pulses]
    pj = [[] for _ in range(12)]
    for ji, j in enumerate(art['jobs']):
        p = sum(1 for t in pulses if j['start'] >= t)
        _, _, _, dur = job_info(I, g, j['moves'])
        pj[p].append({'id': ji, 'aod': j['aod'], 'off': j['start'] - phase_starts[p], 'dur': dur, 'moves': list(j['moves'])})
    return pj

def rebuild_artifact(I, pj_list, assign=None):
    t_cur = I['init_ns']
    pulses = []
    out_jobs = []
    ro = None
    for p in range(12):
        p_dur = max((x['off'] + x['dur'] for x in pj_list[p]), default=0)
        for x in pj_list[p]:
            out_jobs.append({'aod': x['aod'], 'start': t_cur + x['off'], 'moves': x['moves']})
        if p < 11:
            pulses.append(t_cur + p_dur)
            if p == 7:
                ro = t_cur + p_dur + I['pulse_ns']
            t_cur = t_cur + p_dur + I['pulse_ns']
        else:
            t_end = t_cur + p_dur
    art = {'pulses': pulses, 'readout': ro, 'jobs': out_jobs}
    if assign is not None:
        art['assign'] = assign
    return art, t_end

def simulate_until(I, g, pj_list, end_phase_exclusive):
    """Returns occ = {trap: atom_id} at start of phase `end_phase_exclusive`, plus wire_to_atom if >= 9."""
    occ = {t: a for a, t in enumerate(I['atoms'])}
    wire_to_atom = {a: a for a in range(len(I['atoms'])) if a not in set(I['fresh']) and a not in set(I['readout']['atoms'])}
    for p in range(end_phase_exclusive):
        ev = []
        for ji, x in enumerate(pj_list[p]):
            ev.append((x['off'], 1, ji, x))
            ev.append((x['off'] + x['dur'], 0, ji, x))
        ev.sort(key=lambda z: (z[0], z[1]))
        car = {}
        for _, kind, ji, x in ev:
            if kind == 1:
                car[ji] = [(occ.pop(u), v) for u, v in x['moves']]
            else:
                for a, v in car.pop(ji):
                    occ[v] = a
        if p == 8:
            pos8 = {a: t for t, a in occ.items()}
            for c, new_w in I['pulses'][8]['gates']:
                tc = pos8[wire_to_atom[c]]
                f_atom = next(occ[t2] for t2, le in g.near[tc] if le and t2 in occ)
                wire_to_atom[new_w] = f_atom
    return occ, wire_to_atom

def pack_phase_exact(I, g, job_move_lists, occ_start, n_aods=None, max_search=20000):
    """
    Exact scheduler for a set of jobs within ONE phase given initial occupancy `occ_start` (set of occupied traps).
    Handles:
      - Exact AOD assignment (tries optimal LPT / branch-and-bound / exhaustive for <= 10 jobs!)
      - Exact precedence:
          * If job B picks up a trap that is NOT in occ_start, B must wait for the job A that deposits into it (A.end <= B.start).
          * If job B deposits into a trap that IS occupied in occ_start (or by an earlier job), that occupant's pickup job A must pick up BEFORE B deposits (B.end - D >= A.start + P + 1).
          * If job B's grid-only traps contain an initially occupied trap, that trap's pickup job A must finish pickup BEFORE B starts (B.start >= A.start + P + 1).
          * Exact verifier ramp inequalities on all shared traps!
    Returns (makespan, scheduled_jobs_list) or (None, None) if infeasible.
    """
    if n_aods is None:
        n_aods = I['aods']
    n = len(job_move_lists)
    if n == 0:
        return 0, []
    P = I['pickup_ns']; D = I['deposit_ns']
    infos = []
    for i, mv in enumerate(job_move_lists):
        inf = job_info(I, g, mv)
        if inf is None:
            return None, None
        infos.append(inf)  # (src, dst, grid, dur)

    occ0 = set(occ_start)
    # Build trap -> producer/consumer maps (assuming at most 1 pickup and 1 deposit per trap per phase, or multi-hop chain!)
    src_by_trap = defaultdict(list)
    dst_by_trap = defaultdict(list)
    for i, (src, dst, grid, dur) in enumerate(infos):
        for t in src: src_by_trap[t].append(i)
        for t in dst: dst_by_trap[t].append(i)

    # Determine required ordering constraints between jobs!
    # 1) Hard end-before-start: if i picks up trap t not in occ0, then some j with t in dst must finish before i starts!
    must_after_end = [set() for _ in range(n)]
    # 2) Pickup-before-deposit: if i deposits at trap t in occ0, then the job j that picks up t must pick up before i deposits!
    #    Wait: if a trap is BOTH picked up and deposited to in the same phase AND was in occ0:
    #    j picks up at [sj, sj+P], i deposits at [ei-D, ei]. Verifier requires:
    #    either ei <= sj (impossible if t in occ0, since deposit into occupied trap fails!) OR sj + P < ei - D (strictly)!
    #    Actually verifier ramp rule on S vs D: ramp[t] has ('S', sj, sj+P) and ('D', ei-D, ei).
    #    Let's check exact verifier rule:
    #      if t in occ0: pickup event (sj) happens BEFORE deposit event (ei) -> sj < ei, AND ramp requires sj+P < ei-D (Wait: verifier checks `e0 > s1 or (e0 == s1 and not (k0 == 'D' and k1 == 'S'))`, so for k0='S', k1='D', we NEED `sj + P < ei - D`!)
    #      if t not in occ0: deposit event (ej) happens BEFORE pickup event (si) -> ej <= si (and k0='D', k1='S' allows ej == si!)
    dep_after_pick = [set() for _ in range(n)]   # i in dep_after_pick[j] means i deposits AFTER j picks up: ei - D >= sj + P + 1
    pick_after_pick = [set() for _ in range(n)]  # i's grid hits t in occ0 picked up by j -> si >= sj + P + 1
    dep_after_grid = [set() for _ in range(n)]   # i deposits at t in j's grid (t not in occ0) -> ei - D >= sj + P + 1

    for i, (src, dst, grid, dur) in enumerate(infos):
        for t in src:
            if t not in occ0:
                prods = [j for j in dst_by_trap[t] if j != i]
                if not prods:
                    return None, None
                if len(prods) == 1:
                    must_after_end[i].add(prods[0])
        for t in dst:
            if t in occ0 and t not in src:
                cons = [j for j in src_by_trap[t] if j != i]
                if not cons:
                    return None, None
                if len(cons) == 1:
                    dep_after_pick[i].add(cons[0])
        for t in grid:
            if t in occ0:
                cons = [j for j in src_by_trap[t] if j != i]
                if not cons:
                    return None, None
                if len(cons) == 1:
                    pick_after_pick[i].add(cons[0])
            else:
                for j in dst_by_trap[t]:
                    if j != i:
                        dep_after_grid[j].add(i)

    def simulate_schedule(aod_of, order):
        # Assign start times greedily in `order` (actually iterate relaxation to fixpoint so cyclic swaps work!)
        s = [0] * n
        # Build per-AOD sequence from `order`
        aod_seq = [[] for _ in range(n_aods)]
        for i in order:
            aod_seq[aod_of[i]].append(i)
        # Fixed-point relaxation of lower bounds on s[i]!
        for _ in range(4 * n + 10):
            changed = False
            # AOD non-overlap
            for seq in aod_seq:
                for k in range(len(seq) - 1):
                    u, v = seq[k], seq[k+1]
                    req = s[u] + infos[u][3]
                    if s[v] < req:
                        s[v] = req; changed = True
            # Hard precedence
            for i in range(n):
                dur_i = infos[i][3]
                for j in must_after_end[i]:
                    req = s[j] + infos[j][3]
                    if s[i] < req:
                        s[i] = req; changed = True
                for j in dep_after_pick[i]:
                    # s[i] + dur_i - D >= s[j] + P + 1
                    req = s[j] + P + 1 + D - dur_i
                    if s[i] < req:
                        s[i] = req; changed = True
                for j in pick_after_pick[i]:
                    req = s[j] + P + 1
                    if s[i] < req:
                        s[i] = req; changed = True
                for j in dep_after_grid[i]:
                    req = s[j] + P + 1 + D - dur_i
                    if s[i] < req:
                        s[i] = req; changed = True
            if not changed:
                break
        else:
            return None, None

        # Verify exact occupancy + ramp rules for this phase!
        # Check trap occupancy at events
        occ = set(occ0)
        ev = []
        for i in range(n):
            ev.append((s[i], 0, i))                 # pickup (after deposits at same t)
            ev.append((s[i] + infos[i][3], -1, i))  # deposit first
        ev.sort()
        for t_ev, kind, i in ev:
            src, dst, grid, dur = infos[i]
            if kind == -1:
                for tr in dst:
                    if tr in occ: return None, None
                    occ.add(tr)
            else:
                for tr in src:
                    if tr not in occ: return None, None
                    occ.remove(tr)
                for tr in grid:
                    if tr in occ: return None, None
        # Check ramp intervals per trap (matching factorymove.py check_ramp EXACTLY: G-G overlaps allowed!)
        ramps = defaultdict(list)
        for i in range(n):
            src, dst, grid, dur = infos[i]
            si = s[i]; ei = si + dur
            for tr in src: ramps[tr].append((si, si + P, 0, i))       # S
            for tr in grid: ramps[tr].append((si, si + P, 1, i))      # G
            for tr in dst: ramps[tr].append((ei - D, ei, 2, i))       # D
        for tr, L in ramps.items():
            if len(L) < 2: continue
            L.sort()
            end_all = end_sd = None
            starts = {x[0] for x in L}
            for w in L:
                c, kind = w[0], w[2]
                other = end_all if kind != 1 else end_sd
                if other is not None and c < other[0]:
                    return None, None
                if c - P in starts:
                    for o in L:
                        if o[0] == c - P and o[2] != 2 and o[3] != w[3] and not (o[2] == 1 and kind == 1):
                            return None, None
                if end_all is None or w[1] > end_all[0]: end_all = (w[1], w)
                if kind != 1 and (end_sd is None or w[1] > end_sd[0]): end_sd = (w[1], w)
        mk = max(s[i] + infos[i][3] for i in range(n))
        return mk, [{'aod': aod_of[i], 'off': s[i], 'dur': infos[i][3], 'moves': job_move_lists[i]} for i in range(n)]

    # Generate smart candidate orders & AOD assignments!
    # Priority order: topological on must_after_end, then longest duration first (LPT) or shortest-after-end first!
    durs = [infos[i][3] for i in range(n)]
    # Compute critical path (tail length) for each job
    tail = list(durs)
    for _ in range(n):
        for i in range(n):
            for j in must_after_end[i]:
                if tail[j] < durs[j] + tail[i]:
                    tail[j] = durs[j] + tail[i]

    # Candidate orders: sort by (-tail[i], -durs[i]), (-durs[i],), etc.
    # For each order, assign AODs greedily (earliest finish) AND for small n <= 10 try exact branch-and-bound / random local swaps!
    best_mk = 10**18
    best_res = None

    # Build topological-respecting orderings
    def topo_order(key_fn):
        indeg = [len(must_after_end[i]) for i in range(n)]
        ready = [i for i in range(n) if indeg[i] == 0]
        ord_out = []
        while ready:
            ready.sort(key=key_fn)
            u = ready.pop(0)
            ord_out.append(u)
            for v in range(n):
                if u in must_after_end[v]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        ready.append(v)
        if len(ord_out) < n:
            return list(range(n))
        return ord_out

    orders = [
        topo_order(lambda i: (-tail[i], -durs[i], i)),
        topo_order(lambda i: (-durs[i], -tail[i], i)),
        topo_order(lambda i: (len(must_after_end[i]), -durs[i], i)),
        topo_order(lambda i: (len(dep_after_pick[i]), -durs[i], i)),
        topo_order(lambda i: (-len(pick_after_pick[i]), -durs[i], i)),
        topo_order(lambda i: (durs[i], i)),
    ]

    # Exact 4-AOD partition search (modulo AOD symmetry) for n <= 11, or LPT + local search for larger n!
    if n <= 10:
        # Canonical partitions of n items into <= n_aods bins (up to symmetry -> tiny for n<=10, ~4^9/24 = 10922? Actually Stirling S(10,4)=34105, filter by lower bound!)
        # Use quick recursive branch-and-bound on pure load lower bound to find the top partitions!
        base_ord = orders[0]
        # First get LPT upper bound across all candidate orders
        for ord_c in orders:
            loads = [0] * n_aods
            aod_of = [0] * n
            for i in ord_c:
                a = min(range(n_aods), key=lambda x: loads[x])
                aod_of[i] = a
                loads[a] += durs[i]
            mk, res = simulate_schedule(aod_of, ord_c)
            if mk is not None and mk < best_mk:
                best_mk, best_res = mk, res

        # Now branch-and-bound over canonical AOD assignments (sorting items by -durs for fast pruning!)
        by_dur = sorted(range(n), key=lambda i: -durs[i])
        loads = [0] * n_aods
        aod_cur = [0] * n
        nodes = [0]

        def dfs(idx, max_used):
            nonlocal best_mk, best_res
            nodes[0] += 1
            if nodes[0] > max_search:
                return
            if idx == n:
                for ord_c in orders[:3]:
                    mk, res = simulate_schedule(aod_cur, ord_c)
                    if mk is not None and mk < best_mk:
                        best_mk, best_res = mk, res
                return
            item = by_dur[idx]
            d = durs[item]
            seen_loads = set()
            for a in range(min(n_aods, max_used + 2)):
                if loads[a] in seen_loads:
                    continue
                if loads[a] + d >= best_mk:
                    continue
                seen_loads.add(loads[a])
                loads[a] += d
                aod_cur[item] = a
                dfs(idx + 1, max(max_used, a))
                loads[a] -= d

        dfs(0, -1)
    else:
        for ord_c in orders:
            loads = [0] * n_aods
            aod_of = [0] * n
            for i in ord_c:
                a = min(range(n_aods), key=lambda x: loads[x])
                aod_of[i] = a
                loads[a] += durs[i]
            mk, res = simulate_schedule(aod_of, ord_c)
            if mk is not None and mk < best_mk:
                best_mk, best_res = mk, res

    if best_res is None:
        return None, None
    return best_mk, best_res
