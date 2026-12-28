import json, copy, math
from collections import defaultdict
from fm_lib import load_instance, job_info, split_phases, pack_phase_exact, fm
from fm_exact_sched import pack_phase_milp

Y_P8_O  = [15, 51, 63, 87, 123, 135, 159, 195, 207]
Y_P8_T  = [17, 53, 65, 89, 125, 137, 161, 197, 209]
Y_FIN_O = [15, 51, 63, 87, 123, 135, 159, 195, 207]
Y_FIN_T = [27, 39, 75, 99, 111, 147, 171, 183, 219]
Y_4D    = [15, 63, 75, 99, 147, 159, 183, 231, 243]
P10_SLOTS = [17, 29, 41, 53, 65, 77, 87, 101, 111, 125, 135, 149, 159, 173, 185, 195, 207, 219]
ALL_FIN_Y = [15, 27, 39, 51, 63, 75, 87, 99, 111, 123, 135, 147, 159, 171, 183, 195, 207, 219]
GRP = [
    (0, 4, 5), (1, 2, 3), (2, 3, 7), (3, 7, 8), (4, 5, 6), (5, 6, 1), (6, 1, 2), (7, 8, 0), (8, 0, 4),
    (0, 2, 4), (1, 3, 5), (2, 4, 6), (3, 5, 7), (4, 6, 8), (5, 7, 0), (6, 8, 1), (7, 0, 2), (8, 1, 3)
]
GRP_OF = {}
for gi, yis in enumerate(GRP):
    kind = 0 if gi < 9 else 1
    for b in range(3):
        GRP_OF[(kind, b, yis[b])] = gi

def materialize_ccz_v2(inst_name, base_art_path, n_aods, xshift_mode, slot, s3, perm, sw, flip, out_path):
    """
    Takes ANY base artifact up to Pulse 8 (Phases 0..8) and replaces Phases 9, 10, 11
    with the exact forge_fm_ccz_v2 winning solution, verifying 100% via fm.check!
    """
    I, g = load_instance(inst_name)
    art = json.load(open(base_art_path))
    pj = split_phases(I, g, art)
    trap_by_xy = {(ix, round(g.fy[iy], 1)): t for t, (ix, iy) in enumerate(I['traps'])}
    # Also exact apex x-lines: 40 (-68.3), 42 (-54.3), 44 (-40.3); left-side CCZ x-lines: 39 (-70), 41 (-56), 43 (-42)
    BLK_X = {0: [36, 37, 38], 1: [39, 41, 43], 2: [45, 46, 47]}
    CCZ_X_MAIN = [39, 41, 43]
    CCZ_X_APEX = [40, 42, 44]
    RIGHT_X = {0: [48, 49, 50], 1: [51, 52, 53], 2: [54, 55, 56]}

    # Exact verifier replay up to Pulse 8 (end of Phase 8)!
    G = fm.geometry(I); G.pickup = I['pickup_ns']; G.deposit = I['deposit_ns']
    P, tr, jobs, assign, grouped = fm.parse(art, I)
    st = fm.check_tones(G, jobs, fm.Clock(10))
    na = len(I['atoms']); o = [-1]*len(G.traps); where = list(I['atoms'])
    for a, t in enumerate(where): o[t] = a
    fresh0 = set(I['fresh']); wire = [None if a in fresh0 else a for a in range(na)]
    holder = {a: a for a in range(na) if a not in fresh0}
    ro_atoms = I['readout']['atoms']
    ev = [(tr, 1, -1)] + [(t, 2, k) for k, t in enumerate(P)]
    for j in range(len(jobs)): ev.append((jobs[j][1], 3, j)); ev.append((st[j][3], 0, j))
    ev.sort(); car = {}
    for t, kind, j in ev:
        if kind == 3:
            src, dst, grid, _, _ = st[j]; car[j] = [(o[u], v) for u, v in zip(src, dst)]
            for u in src: q = o[u]; o[u] = -1; where[q] = -1
        elif kind == 0:
            for q, v in car.pop(j): o[v] = q; where[q] = v
        elif kind == 1:
            for a in ro_atoms: holder.pop(wire[a], None); wire[a] = None
        elif j == 8:
            for gw in I['pulses'][8]['gates']:
                A = holder[gw[0]]
                f = next(o[u] for u, le in G.near[where[A]] if o[u] >= 0 and wire[o[u]] is None)
                wire[f] = gw[1]; holder[gw[1]] = f
            occ8 = {where[a]: a for a in range(na)}
            wire8 = list(wire); holder8 = dict(holder); where8 = list(where)
            break

    # Verify all 162 CCZ atoms sit at expected (blk, col, Y_P8_O/T[yi])!
    # Build Phase 9 J44 (9m: col 0->2) & J45 (18m: col 1->0, 2->1) on yi in {1, 4, 7} (O if xshift_mode==0 else T)!
    j44_mv, j45_mv = [], []
    y_sh_src = Y_P8_O if xshift_mode == 0 else Y_P8_T
    for blk in range(3):
        xs = BLK_X[blk]
        for yi in (1, 4, 7):
            ys = float(y_sh_src[yi]); yd = float(y_sh_src[yi] - 12)
            # col 0 -> col 2
            j44_mv.append((trap_by_xy[(xs[0], ys)], trap_by_xy[(xs[2], yd)]))
            # col 1 -> col 0, col 2 -> col 1
            j45_mv.append((trap_by_xy[(xs[1], ys)], trap_by_xy[(xs[0], yd)]))
            j45_mv.append((trap_by_xy[(xs[2], ys)], trap_by_xy[(xs[1], yd)]))

    # Track post-J44/J45 occupancy!
    occ_mid9 = dict(occ8)
    for mv in (j44_mv, j45_mv):
        tmp = [(occ_mid9.pop(u), v) for u, v in mv]
        for a, v in tmp: occ_mid9[v] = a

    # Build Phase 9 bulk moves per block (18 rows x 3 cols)!
    # Also build Phase 10 target y_p10_of_fi!
    j63_fi = [3, 9, 15] if xshift_mode == 0 else [2, 8, 14]
    p10_y_of_fi = {}
    used_s = set(s3)
    for k in range(3): p10_y_of_fi[j63_fi[k]] = P10_SLOTS[s3[k]]
    sp = 0
    for fi in range(18):
        if fi in p10_y_of_fi: continue
        while sp in used_s: sp += 1
        p10_y_of_fi[fi] = P10_SLOTS[sp]; sp += 1
    p10_y_of_finy = {ALL_FIN_Y[fi]: p10_y_of_fi[fi] for fi in range(18)}

    # Pick exact 4D Pulse-10 y-targets!
    prev_y4 = -1; y4_target = {}
    for yi in range(9):
        yo = p10_y_of_finy[Y_FIN_O[yi]]
        yt = p10_y_of_finy[Y_FIN_T[yi]]
        y4 = Y_4D[yi]
        cands = [y for y in (yo, yt) if y > prev_y4]
        best_y = min(cands, key=lambda y: abs(y - y4))
        # 4D sits on the 2-um partner trap of best_y!
        # Find exact partner y of best_y on ix=36!
        t_ccz_p10 = trap_by_xy[(36, float(best_y))]
        t_partner = next(t2 for t2, le in g.near[t_ccz_p10] if le)
        y4_target[Y_4D[yi]] = round(g.fy[I['traps'][t_partner][1]], 1)
        prev_y4 = best_y

    def build_block_chains(row_moves):
        """row_moves: list of (ys, yd, moves_3cols), drops stationary! Returns list of jobs."""
        pts = [(ys, yd, mvs, job_info(I, g, mvs)[3]) for ys, yd, mvs in sorted(row_moves) if any(u != v for u, v in mvs)]
        if not pts: return []
        # Try 3 chain strategies (desc-cost, patience, rev-patience) and pick min total dur sum!
        cands = []
        # 1) patience
        ch = []
        for p in pts:
            bc, bv = -1, -1e9
            for ci, c in enumerate(ch):
                if c[-1][1] < p[1] and c[-1][1] > bv: bv = c[-1][1]; bc = ci
            if bc < 0: ch.append([p])
            else: ch[bc].append(p)
        cands.append([[m for p in c for m in p[2]] for c in ch])
        # 2) rev-patience
        ch = []
        for p in reversed(pts):
            bc, bh = -1, 1e9
            for ci, c in enumerate(ch):
                if c[-1][1] > p[1] and c[-1][1] < bh: bh = c[-1][1]; bc = ci
            if bc < 0: ch.append([p])
            else: ch[bc].append(p)
        cands.append([[m for p in reversed(c) for m in p[2]] for c in ch])
        # 3) desc-cost greedy
        ord_i = sorted(range(len(pts)), key=lambda i: -pts[i][3])
        ch = []
        for i in ord_i:
            p = pts[i]; bc, bg = -1, 1e9
            for ci, c in enumerate(ch):
                if all((j < i and pts[j][1] < p[1]) or (j > i and pts[j][1] > p[1]) for j in c):
                    gap = min(abs(pts[j][1] - p[1]) for j in c)
                    if gap < bg: bg = gap; bc = ci
            if bc < 0: ch.append([i])
            else: ch[bc].append(i)
        cands.append([[m for j in sorted(c) for m in pts[j][2]] for c in ch])
        return min(cands, key=lambda js: sum(job_info(I, g, j)[3] for j in js))

    p9_jobs = [j44_mv, j45_mv]
    p10_row_moves = {0: [], 1: [], 2: []}

    for blk in range(3):
        sl = slot[blk]
        dst_xs = CCZ_X_APEX if sl == 2 else CCZ_X_MAIN
        src_xs = BLK_X[blk]
        row_m9 = []
        for yi in range(9):
            is_sh = yi in (1, 4, 7)
            s = sw[blk][yi]
            # Orig atom row
            ys_O = Y_P8_O[yi] - (12 if (is_sh and xshift_mode == 0) else 0)
            r_O = perm[GRP_OF[(s, blk, yi)]]
            dy_O = 0 if sl == 2 else (1 if (sl ^ flip[r_O]) else -1)
            y9_O = 16 + 12 * r_O + dy_O
            m9_O = [(trap_by_xy[(src_xs[c], float(ys_O))], trap_by_xy[(dst_xs[c], float(y9_O))]) for c in range(3)]
            row_m9.append((ys_O, y9_O, m9_O))

            y10_O = p10_y_of_finy[Y_FIN_O[yi]]
            m10_O = [(trap_by_xy[(dst_xs[c], float(y9_O))], trap_by_xy[(src_xs[c], float(y10_O))]) for c in range(3)]
            p10_row_moves[blk].append((y9_O, y10_O, m10_O))

            # Twin atom row
            ys_T = Y_P8_T[yi] - (12 if (is_sh and xshift_mode == 1) else 0)
            r_T = perm[GRP_OF[(1 - s, blk, yi)]]
            dy_T = 0 if sl == 2 else (1 if (sl ^ flip[r_T]) else -1)
            y9_T = 16 + 12 * r_T + dy_T
            m9_T = [(trap_by_xy[(src_xs[c], float(ys_T))], trap_by_xy[(dst_xs[c], float(y9_T))]) for c in range(3)]
            row_m9.append((ys_T, y9_T, m9_T))

            y10_T = p10_y_of_finy[Y_FIN_T[yi]]
            m10_T = [(trap_by_xy[(dst_xs[c], float(y9_T))], trap_by_xy[(src_xs[c], float(y10_T))]) for c in range(3)]
            p10_row_moves[blk].append((y9_T, y10_T, m10_T))

        p9_jobs.extend(build_block_chains(row_m9))

    # Schedule Phase 9 using PROVABLY EXACT HiGHS MILP!
    mk9, res9 = pack_phase_milp(I, g, p9_jobs, set(occ8.keys()), n_aods=n_aods, time_limit=5.0)
    print(f"Materialized Phase 9 (MILP): mk9={mk9} ({len(p9_jobs)} jobs, durs={sorted([job_info(I,g,j)[3] for j in p9_jobs], reverse=True)})")
    if res9 is None:
        print("  ERROR: Phase 9 pack_phase_exact returned None!")
        return None

    # Replay Phase 9 to get exact occ9!
    occ9 = dict(occ8)
    ev = []
    for ji, x in enumerate(res9):
        ev.append((x['off'], 1, ji, x)); ev.append((x['off']+x['dur'], 0, ji, x))
    ev.sort(key=lambda z: (z[0], z[1]))
    car = {}
    for _, kind, ji, x in ev:
        if kind == 1: car[ji] = [(occ9.pop(u), v) for u, v in x['moves']]
        else:
            for a, v in car.pop(ji): occ9[v] = a

    # Build Phase 10: 4D flight + L, M, R unpack chains!
    # Find the 81 4D atoms (Pulse 10 target wires!) at Pulse 9!
    fin_wires = dict(I['final']['wires'])
    d4_wires = [b for a, b in I['pulses'][10]['gates']]
    d4_map_col = {18:36, 20:37, 22:38, 24:39, 26:41, 28:43, 30:45, 32:46, 34:47}
    # Map each 4D wire to its exact P10 partner trap!
    pos9 = {a: t for t, a in occ9.items()}
    j58_mv = []
    for a_w, b_w in I['pulses'][10]['gates']:
        t_4d = pos9[holder8[b_w]]
        # find final x of a_w (orig) -> maps to center x!
        xf_orig = I['traps'][fin_wires[a_w]][0]
        # right 48..56 -> center [36,37,38,39,41,43,45,46,47]
        r2c = {48:36, 49:37, 50:38, 51:39, 52:41, 53:43, 54:45, 55:46, 56:47}
        cx = r2c[xf_orig]
        yf4 = round(g.fy[I['traps'][fin_wires[b_w]][1]], 1)
        cy = y4_target[int(yf4)]
        j58_mv.append((t_4d, trap_by_xy[(cx, cy)]))

    p10_jobs = [j58_mv]
    for blk in range(3):
        p10_jobs.extend(build_block_chains(p10_row_moves[blk]))

    mk10, res10 = pack_phase_milp(I, g, p10_jobs, set(occ9.keys()), n_aods=n_aods, time_limit=5.0)
    print(f"Materialized Phase 10 (MILP): mk10={mk10} ({len(p10_jobs)} jobs, durs={sorted([job_info(I,g,j)[3] for j in p10_jobs], reverse=True)})")
    if res10 is None:
        print("  ERROR: Phase 10 pack_phase_exact returned None!")
        return None

    # Replay Phase 10 to get exact occ10!
    occ10 = dict(occ9)
    ev = []
    for ji, x in enumerate(res10):
        ev.append((x['off'], 1, ji, x)); ev.append((x['off']+x['dur'], 0, ji, x))
    ev.sort(key=lambda z: (z[0], z[1]))
    car = {}
    for _, kind, ji, x in ev:
        if kind == 1: car[ji] = [(occ10.pop(u), v) for u, v in x['moves']]
        else:
            for a, v in car.pop(ji): occ10[v] = a

    # Build Phase 11 (exact 4D return + 3D final + any remaining fresh atoms!)
    std_c = {36:48, 37:49, 38:50, 39:51, 41:52, 43:53, 45:54, 46:55, 47:56}
    d4_atoms = {holder8[b] for b in d4_wires}
    p11_buckets = defaultdict(list)
    fresh_rem = []
    fin_fresh_set = set(I['final']['fresh'])
    for t10, a in occ10.items():
        w = wire8[a]
        if w is None:
            if t10 not in fin_fresh_set:
                fresh_rem.append(t10)
        else:
            tf = fin_wires[w]
            if t10 == tf: continue
            if a in d4_atoms:
                p11_buckets['4D'].append((t10, tf))
            else:
                ux = I['traps'][t10][0]; vx = I['traps'][tf][0]
                p11_buckets[vx - std_c[ux]].append((t10, tf))
    if fresh_rem:
        # Match remaining fresh atoms to remaining empty final.fresh traps monotonically!
        emp_fin_fresh = sorted(fin_fresh_set - {t for t, a in occ10.items() if wire8[a] is None},
                               key=lambda t: (I['traps'][t][0], I['traps'][t][1]))
        fresh_rem.sort(key=lambda t: (I['traps'][t][0], I['traps'][t][1]))
        p11_buckets['fresh'] = list(zip(fresh_rem, emp_fin_fresh))

    p11_jobs = [p11_buckets[k] for k in sorted(p11_buckets.keys(), key=str)]
    # Try merging 'fresh' with bucket 0 if compatible!
    if 'fresh' in p11_buckets and 0 in p11_buckets:
        cand = p11_buckets['fresh'] + p11_buckets[0]
        if job_info(I, g, cand) is not None:
            p11_jobs = [cand] + [v for k, v in p11_buckets.items() if k not in ('fresh', 0)]

    mk11, res11 = pack_phase_exact(I, g, p11_jobs, set(occ10.keys()), n_aods=n_aods, max_search=10000)
    print(f"Materialized Phase 11: mk11={mk11} ({len(p11_jobs)} jobs, durs={[job_info(I,g,j)[3] for j in p11_jobs]})")

    pj_new = copy.deepcopy(pj)
    pj_new[9] = res9; pj_new[10] = res10; pj_new[11] = res11
    ro_off_p8 = art['readout'] - (art['pulses'][7] + I['pulse_ns'])
    t_cur = I['init_ns']; pulses = []; out_jobs = []; ro = None
    for p in range(12):
        p_dur = max((x['off'] + x['dur'] for x in pj_new[p]), default=0)
        for x in pj_new[p]:
            out_jobs.append({'aod': int(x['aod']), 'start': int(t_cur + x['off']),
                             'moves': [[int(u), int(v)] for u, v in x['moves']]})
        if p < 11:
            pulses.append(int(t_cur + p_dur))
            if p == 7: ro = int(t_cur + p_dur + I['pulse_ns'] + ro_off_p8)
            t_cur = t_cur + p_dur + I['pulse_ns']
        else: t_end = t_cur + p_dur
    out_art = {'pulses': pulses, 'readout': ro, 'jobs': out_jobs}
    if 'assign' in art: out_art['assign'] = art['assign']
    res = fm.check(I, out_art)
    print(f">>> VERIFY [{inst_name}]: status={res['status']} total={t_end:,}")
    if res['status'] != 'accepted':
        print("  FAIL:", res.get('detail'))
    else:
        open(out_path, 'w').write(json.dumps(out_art))
        print(f"  SAVED VERIFIED GOLD #1: {out_path}!")
    return out_art, t_end, res

if __name__ == '__main__':
    # Materialize K=4 best from forge_fm_ccz_v2 on ref15!
    materialize_ccz_v2(
        'factory-move-f3-n4', '/home/winterresearch/qarena_work/ref_factorymove_top.json', 4,
        xshift_mode=1, slot=(1,0,2), s3=(2,8,14),
        perm=[6,2,10,14,9,16,0,13,4,5,7,8,11,15,12,17,1,3],
        sw=[[1,1,1,1,1,0,1,1,1],[1,1,1,1,1,0,1,1,0],[1,1,0,0,1,0,1,1,0]],
        flip=[1,0,0,0,0,1,0,1,1,1,0,1,1,0,0,1,0,0],
        out_path='/home/winterresearch/qarena_work/fm_n4_cczv2.json'
    )
    # Materialize K=2 best from forge_fm_ccz_v2 on n2_top!
    materialize_ccz_v2(
        'factory-move-f3-n2', '/home/winterresearch/qarena_work/ref_factorymove_n2_top.json', 2,
        xshift_mode=1, slot=(0,1,2), s3=(2,8,14),
        perm=[9,10,12,15,16,0,3,4,6,8,11,13,14,17,1,2,5,7],
        sw=[[1,1,0,1,1,0,1,1,0],[1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1]],
        flip=[1,0,0,0,1,1,0,0,1,1,1,1,0,1,0,0,0,1],
        out_path='/home/winterresearch/qarena_work/fm_n2_cczv2.json'
    )
