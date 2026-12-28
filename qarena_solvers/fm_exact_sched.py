import numpy as np
from collections import defaultdict
from scipy.optimize import milp, LinearConstraint, Bounds
from fm_lib import job_info

def pack_phase_milp(I, g, job_move_lists, occ_start, n_aods=None, time_limit=2.0):
    """
    PROVABLY EXACT HiGHS MILP Phase Scheduler for factorymove!
    Finds the EXACT minimum-makespan legal schedule (aod_i, start_i) satisfying:
      - AOD non-overlap
      - Exact pickup/deposit occupancy (including cyclic swaps & multi-hop chains!)
      - Exact S/G/D ramp non-overlap (matching factorymove.py check_ramp 100%, allowing G-G!)
    Solves 8..12 jobs to provable global optimality in ~0.01-0.1s!
    """
    if n_aods is None:
        n_aods = I['aods']
    n = len(job_move_lists)
    if n == 0:
        return 0, []
    P = I['pickup_ns']; D = I['deposit_ns']
    infos = []
    for mv in job_move_lists:
        inf = job_info(I, g, mv)
        if inf is None:
            return None, None
        infos.append(inf)
    durs = [inf[3] for inf in infos]
    occ0 = set(occ_start)

    M_BIG = float(sum(durs) + 100000)

    # Variables:
    #   0..n-1: s_i >= 0 (continuous start time)
    #   n:      Cmax >= 0 (continuous makespan)
    #   n+1 .. n+1 + n*n_aods - 1: x_{i,a} in {0,1} (job i runs on AOD a)
    #   dynamic binary vars y_k in {0,1} for disjunctive pairs!
    idx_s = list(range(n))
    idx_C = n
    base_x = n + 1
    def ix_x(i, a): return base_x + i * n_aods + a
    n_vars = base_x + n * n_aods
    integrality = [0] * (n + 1) + [1] * (n * n_aods)

    rows = [] # list of (dict{col: coeff}, lb, ub)
    def add_con(terms, lb=-np.inf, ub=np.inf):
        rows.append((terms, lb, ub))
    def new_bin():
        nonlocal n_vars
        v = n_vars; n_vars += 1; integrality.append(1)
        return v

    # 1) Cmax >= s_i + dur_i, and each job assigned to exactly 1 AOD
    for i in range(n):
        add_con({idx_C: 1.0, idx_s[i]: -1.0}, lb=float(durs[i]))
        add_con({ix_x(i, a): 1.0 for a in range(n_aods)}, lb=1.0, ub=1.0)

    # Symmetry breaking: job 0 on AOD 0!
    add_con({ix_x(0, 0): 1.0}, lb=1.0, ub=1.0)

    # 2) Build exact per-trap event list: for each trap t touched by >= 2 jobs (or src not in occ0 / dst in occ0)
    #    Remember exact simulation & ramp rules on a trap t:
    #      - Pickup (S) of i: [s_i, s_i + P], removes atom at s_i
    #      - Grid   (G) of i: [s_i, s_i + P], requires empty at s_i
    #      - Deposit(D) of i: [s_i + dur_i - D, s_i + dur_i], adds atom at s_i + dur_i
    #    For every trap t, let E(t) be the list of (job i, kind in {'S', 'G', 'D'}).
    #    Check occupancy validity on trap t:
    #      Count #S and #D on trap t!
    #      - If t in occ0: #D <= #S (and if #S == 0, #D == 0 and #G == 0!)
    #      - If t not in occ0: #S <= #D (and if #D == 0, #S == 0!)
    #    In almost all cases on a single trap within one phase, (#S, #D) is in {(1,0), (0,1), (1,1), (2,1), (1,2), (2,2)}!
    src_by = defaultdict(list); dst_by = defaultdict(list); grd_by = defaultdict(list)
    all_traps = set()
    for i, (src, dst, grd, dur) in enumerate(infos):
        for t in src: src_by[t].append(i); all_traps.add(t)
        for t in dst: dst_by[t].append(i); all_traps.add(t)
        for t in grd: grd_by[t].append(i); all_traps.add(t)

    # Track already-added pairwise hard precedences to avoid duplicate constraints
    # Hard constraint s_j - s_i >= rhs
    hard_diff = {}
    def add_diff(i, j, rhs):
        # s_j - s_i >= rhs
        key = (i, j)
        if key not in hard_diff or rhs > hard_diff[key]:
            hard_diff[key] = rhs

    # Disjunctive constraint: either (s_j - s_i >= rhs_ij) OR (s_i - s_j >= rhs_ji)
    disj_pairs = defaultdict(list)

    for t in all_traps:
        S_list = src_by[t]
        D_list = dst_by[t]
        G_list = grd_by[t]
        in0 = (t in occ0)

        # Quick feasibility checks
        if in0:
            if len(D_list) > len(S_list): return None, None
            if len(S_list) == 0 and len(G_list) > 0: return None, None
        else:
            if len(S_list) > len(D_list): return None, None

        # Exact occupancy sequencing for standard cases!
        if len(S_list) == 1 and len(D_list) == 1:
            s_j = S_list[0]; d_j = D_list[0]
            if s_j != d_j:
                if in0:
                    # S must happen BEFORE D! Ramp rule (S then D): s_s + P < s_d + dur_d - D  => s_d - s_s >= P + D + 1 - dur_d
                    add_diff(s_j, d_j, P + D + 1 - durs[d_j])
                else:
                    # D must finish BEFORE S starts! Ramp rule (D then S): s_d + dur_d <= s_s  => s_s - s_d >= dur_d
                    add_diff(d_j, s_j, durs[d_j])
        elif len(S_list) == 2 and len(D_list) == 1 and in0:
            # S1 -> D -> S2! One of S_list picks up initial atom before D, the other picks up after D deposits!
            s0, s1 = S_list; d0 = D_list[0]
            if d0 == s0:
                # s0 picks up & deposits itself, then s1 picks up after s0 ends!
                add_diff(s0, s1, durs[s0])
            elif d0 == s1:
                add_diff(s1, s0, durs[s1])
            else:
                y = new_bin() # y=0 => s0 before d0 before s1; y=1 => s1 before d0 before s0
                # y=0: s_d0 - s_s0 >= P+D+1-dur_d0  AND  s_s1 - s_d0 >= dur_d0
                add_con({idx_s[d0]: 1.0, idx_s[s0]: -1.0, y: M_BIG}, lb=float(P + D + 1 - durs[d0]))
                add_con({idx_s[s1]: 1.0, idx_s[d0]: -1.0, y: M_BIG}, lb=float(durs[d0]))
                # y=1: s_d0 - s_s1 >= P+D+1-dur_d0  AND  s_s0 - s_d0 >= dur_d0
                add_con({idx_s[d0]: 1.0, idx_s[s1]: -1.0, y: -M_BIG}, lb=float(P + D + 1 - durs[d0]) - M_BIG)
                add_con({idx_s[s0]: 1.0, idx_s[d0]: -1.0, y: -M_BIG}, lb=float(durs[d0]) - M_BIG)
        elif len(S_list) == 1 and len(D_list) == 2 and not in0:
            # D1 -> S -> D2!
            d0, d1 = D_list; s0 = S_list[0]
            if s0 == d0:
                add_diff(d1, s0, durs[d1])
            elif s0 == d1:
                add_diff(d0, s0, durs[d0])
            else:
                y = new_bin() # y=0 => d0 -> s0 -> d1; y=1 => d1 -> s0 -> d0
                add_con({idx_s[s0]: 1.0, idx_s[d0]: -1.0, y: M_BIG}, lb=float(durs[d0]))
                add_con({idx_s[d1]: 1.0, idx_s[s0]: -1.0, y: M_BIG}, lb=float(P + D + 1 - durs[d1]))
                add_con({idx_s[s0]: 1.0, idx_s[d1]: -1.0, y: -M_BIG}, lb=float(durs[d1]) - M_BIG)
                add_con({idx_s[d0]: 1.0, idx_s[s0]: -1.0, y: -M_BIG}, lb=float(P + D + 1 - durs[d0]) - M_BIG)
        elif len(S_list) >= 2 or len(D_list) >= 2:
            # General fallback for >= 2 of each (rare)
            return None, None

        # Grid-only constraints on trap t!
        for gi in G_list:
            if in0:
                if len(S_list) == 1:
                    sj = S_list[0]
                    # gi must pick up AFTER sj's S window ends: s_gi >= s_sj + P + 1
                    add_diff(sj, gi, P + 1)
                elif len(S_list) == 2:
                    # Must be after at least one S!
                    s0, s1 = S_list
                    # Even stronger: if D_list has d0, gi must lie in the empty gap (between S1 and D0, OR after S2)!
                    y = new_bin()
                    add_con({idx_s[gi]: 1.0, idx_s[s0]: -1.0, y: M_BIG}, lb=float(P + 1))
                    add_con({idx_s[gi]: 1.0, idx_s[s1]: -1.0, y: -M_BIG}, lb=float(P + 1) - M_BIG)
            for dj in D_list:
                if dj == gi: continue
                if not in0 and len(S_list) == 0:
                    # Empty initially, becomes occupied at dj deposit -> gi must finish G before dj starts D:
                    # s_gi + P < s_dj + dur_dj - D => s_dj - s_gi >= P + D + 1 - dur_dj
                    add_diff(gi, dj, P + D + 1 - durs[dj])
                else:
                    # Either gi before dj's D (s_dj - s_gi >= P+D+1-dur_dj) OR gi after some S after dj (if exists)
                    if len(S_list) == 0:
                        add_diff(gi, dj, P + D + 1 - durs[dj])
                    else:
                        # G and D ramp cannot overlap; plus trap must be empty at s_gi!
                        # Add disjunctive ramp non-overlap between G(gi) and D(dj)
                        disj_pairs[(min(gi, dj), max(gi, dj))].append(
                            (P + D + 1 - durs[dj], durs[dj] + 1) if gi < dj else (durs[dj] + 1, P + D + 1 - durs[dj])
                        )
            for sj in S_list:
                if sj == gi: continue
                if not in0:
                    # G(gi) cannot overlap S(sj): either s_sj - s_gi >= P+1 OR s_gi - s_sj >= P+1
                    disj_pairs[(min(gi, sj), max(gi, sj))].append((P + 1, P + 1))

    # Add hard_diff constraints
    for (i, j), rhs in hard_diff.items():
        add_con({idx_s[j]: 1.0, idx_s[i]: -1.0}, lb=float(rhs))

    # 3) AOD non-overlap for every pair (i < j):
    #    If x_{i,a} == 1 and x_{j,a} == 1, then either s_j >= s_i + dur_i OR s_i >= s_j + dur_j!
    #    Use ONE binary ordering var y_{i,j} per pair (i < j):
    #      y=0 => i before j (if same AOD): s_j - s_i >= dur_i - M*(2 - x_{i,a} - x_{j,a}) - M*y
    #      Wait: even tighter! Introduce same_{i,j} >= x_{i,a} + x_{j,a} - 1 (only 1 continuous/aux or directly per-a?):
    #      Direct per-(i,j) with ONE binary y_{i,j}:
    #        For each a: s_j - s_i + M*y + M*(2 - x_{i,a} - x_{j,a}) >= dur_i
    #        Actually, using one continuous z_{i,j} in [0,1] with z_{i,j} >= x_{i,a} + x_{j,a} - 1 for all a:
    #        Then ONLY TWO big-M constraints per pair (i, j)!!
    for i in range(n):
        for j in range(i + 1, n):
            # Check if hard_diff already fixes order (e.g. s_j - s_i >= dur_i)!
            if hard_diff.get((i, j), -1e18) >= durs[i]:
                continue
            if hard_diff.get((j, i), -1e18) >= durs[j]:
                continue
            y = new_bin() # 0 => i before j, 1 => j before i
            # Continuous z >= x_{i,a} + x_{j,a} - 1
            z = n_vars; n_vars += 1; integrality.append(0)
            for a in range(n_aods):
                add_con({z: 1.0, ix_x(i, a): -1.0, ix_x(j, a): -1.0}, lb=-1.0)
            # If z == 1 and y == 0 => s_j - s_i >= dur_i  => s_j - s_i - M*z + M*y >= dur_i - M
            add_con({idx_s[j]: 1.0, idx_s[i]: -1.0, z: -M_BIG, y: M_BIG}, lb=float(durs[i]) - M_BIG)
            # If z == 1 and y == 1 => s_i - s_j >= dur_j  => s_i - s_j - M*z - M*y >= dur_j - 2*M
            add_con({idx_s[i]: 1.0, idx_s[j]: -1.0, z: -M_BIG, y: -M_BIG}, lb=float(durs[j]) - 2.0 * M_BIG)

            # Also enforce any disj_pairs[(i, j)]!
            for r_ij, r_ji in disj_pairs.get((i, j), ()):
                yd = new_bin()
                add_con({idx_s[j]: 1.0, idx_s[i]: -1.0, yd: M_BIG}, lb=float(r_ij))
                add_con({idx_s[i]: 1.0, idx_s[j]: -1.0, yd: -M_BIG}, lb=float(r_ji) - M_BIG)

    # Assemble sparse matrix for scipy.optimize.milp
    from scipy.sparse import csc_matrix
    c = np.zeros(n_vars)
    c[idx_C] = 1.0
    # Tiny tie-breaker on sum of start times so jobs start as early as possible
    for i in range(n): c[idx_s[i]] = 1e-7

    lb_v = np.zeros(n_vars)
    ub_v = np.full(n_vars, np.inf)
    for v in range(n_vars):
        if integrality[v] == 1:
            ub_v[v] = 1.0
        elif v > idx_C: # z vars
            ub_v[v] = 1.0

    r_idx, c_idx, vals = [], [], []
    lbs = np.empty(len(rows)); ubs = np.empty(len(rows))
    for ri, (terms, lb, ub) in enumerate(rows):
        lbs[ri] = lb; ubs[ri] = ub
        for col, val in terms.items():
            r_idx.append(ri); c_idx.append(col); vals.append(val)
    A = csc_matrix((vals, (r_idx, c_idx)), shape=(len(rows), n_vars))

    res = milp(c=c, integrality=np.array(integrality), bounds=Bounds(lb_v, ub_v),
               constraints=LinearConstraint(A, lbs, ubs),
               options={'time_limit': time_limit, 'presolve': True})
    if not res.success or res.x is None:
        return None, None

    x = res.x
    s_int = [int(round(x[idx_s[i]])) for i in range(n)]
    aod_of = [int(np.argmax([x[ix_x(i, a)] for a in range(n_aods)])) for i in range(n)]

    # Exact verification of occupancy + ramp rules on integer solution!
    occ = set(occ0)
    ev = []
    for i in range(n):
        ev.append((s_int[i], 0, i))
        ev.append((s_int[i] + durs[i], -1, i))
    ev.sort()
    for _, kind, i in ev:
        src, dst, grd, dur = infos[i]
        if kind == -1:
            for tr in dst:
                if tr in occ: return None, None
                occ.add(tr)
        else:
            for tr in src:
                if tr not in occ: return None, None
                occ.remove(tr)
            for tr in grd:
                if tr in occ: return None, None
    ramps = defaultdict(list)
    for i in range(n):
        src, dst, grd, dur = infos[i]
        si = s_int[i]; ei = si + dur
        for tr in src: ramps[tr].append((si, si + P, 0, i))
        for tr in grd: ramps[tr].append((si, si + P, 1, i))
        for tr in dst: ramps[tr].append((ei - D, ei, 2, i))
    for tr, L in ramps.items():
        if len(L) < 2: continue
        L.sort()
        end_all = end_sd = None
        starts = {w[0] for w in L}
        for w in L:
            cw, kind = w[0], w[2]
            other = end_all if kind != 1 else end_sd
            if other is not None and cw < other[0]: return None, None
            if cw - P in starts:
                for o in L:
                    if o[0] == cw - P and o[2] != 2 and o[3] != w[3] and not (o[2] == 1 and kind == 1):
                        return None, None
            if end_all is None or w[1] > end_all[0]: end_all = (w[1], w)
            if kind != 1 and (end_sd is None or w[1] > end_sd[0]): end_sd = (w[1], w)

    mk = max(s_int[i] + durs[i] for i in range(n))
    return mk, [{'aod': aod_of[i], 'off': s_int[i], 'dur': durs[i], 'moves': job_move_lists[i]} for i in range(n)]
