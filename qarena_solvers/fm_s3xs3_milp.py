import json, copy, itertools, time
from collections import defaultdict
from fm_lib import load_instance, job_info, split_phases, pack_phase_exact, fm
from fm_exact_sched import pack_phase_milp

PERMS = list(itertools.permutations([0, 1, 2]))

def optimize_s3xs3(inst_name, ref_path, tag, n_aods, allow_only_coupled=False):
    t0 = time.time()
    I, g = load_instance(inst_name)
    art = json.load(open(ref_path))
    pj = split_phases(I, g, art)
    orig_score = fm.check(I, art)['score']['time_ns']
    orig_durs = [max((x['off'] + x['dur'] for x in pj[p]), default=0) for p in range(12)]
    print(f"\n================ S3 x S3 INDEPENDENT MITM + HiGHS MILP: {tag} ({inst_name}, orig={orig_score:,}) ================")
    print("  orig phases:", orig_durs)

    trap_by_xy = {(ix, round(g.fy[iy], 1)): t for t, (ix, iy) in enumerate(I['traps'])}
    fresh_set = set(I['fresh'])

    # Replay ref artifact to get exact atom positions at start of each phase p = 0..8
    occ_at = []
    occ = {t: a for a, t in enumerate(I['atoms'])}
    for p in range(9):
        occ_at.append(dict(occ))
        if p == 8: break
        ev = []
        for ji, x in enumerate(pj[p]):
            ev.append((x['off'], 1, ji, x)); ev.append((x['off']+x['dur'], 0, ji, x))
        ev.sort(key=lambda z: (z[0], z[1]))
        car = {}
        for _, kind, ji, x in ev:
            if kind == 1: car[ji] = [(occ.pop(u), v) for u, v in x['moves']]
            else:
                for a, v in car.pop(ji): occ[v] = a

    def apply_sigma_trap(t, sig):
        ix, iy = I['traps'][t]
        y = round(g.fy[iy], 1)
        s = int((y - 9.0) // 72.0)
        if s < 0 or s > 2: return None
        ns = sig[s]
        if ns == s: return t
        return trap_by_xy.get((ix, round(y + (ns - s) * 72.0, 1)), None)

    def apply_s43_occ(occ_d, sig4, sig3):
        out = {}
        for t, a in occ_d.items():
            x = g.fx[I['traps'][t][0]]
            if a in fresh_set or x > 0 or x < -300:
                out[t] = a
            elif x < -110:
                nt = apply_sigma_trap(t, sig4)
                if nt is None: return None
                out[nt] = a
            else:
                nt = apply_sigma_trap(t, sig3)
                if nt is None: return None
                out[nt] = a
        return out

    # Precompute valid states (si4, si3) for each phase p=0..8
    states = [(i, i) for i in range(6)] if allow_only_coupled else [(i, j) for i in range(6) for j in range(6)]
    valid_st = [set() for _ in range(9)]
    for p in range(9):
        for st in states:
            if apply_s43_occ(occ_at[p], PERMS[st[0]], PERMS[st[1]]) is not None:
                valid_st[p].add(st)

    def decompose_pure_y_smart(pure_y, occ0_set):
        if not pure_y: return [[]]
        all_srcs = {u for u, v in pure_y}
        stat_occ = occ0_set - all_srcs
        by_uy = defaultdict(list); row_vys = defaultdict(set)
        for u, v in pure_y:
            uy, vy = I['traps'][u][1], I['traps'][v][1]
            by_uy[uy].append((u, v)); row_vys[uy].add(vy)
        blocks = []
        for uy, mvs in sorted(by_uy.items()):
            if len(row_vys[uy]) == 1:
                vy = next(iter(row_vys[uy]))
                blocks.append((uy, vy, mvs, job_info(I, g, mvs)[3]))
            else:
                by_vy = defaultdict(list)
                for u, v in mvs: by_vy[I['traps'][v][1]].append((u, v))
                for vy, sm in sorted(by_vy.items()):
                    blocks.append((uy, vy, sm, job_info(I, g, sm)[3]))

        cands = []
        for mode in (0, 1, 2):
            if mode == 0:
                groups = [[b for b in blocks if b[1] > b[0]], [b for b in blocks if b[1] < b[0]]]
            elif mode == 1:
                groups = [blocks]
            else:
                groups = [sorted(blocks, key=lambda b: (-b[3], b[0]))]
            jobs = []
            for grp in groups:
                if not grp: continue
                if mode == 2:
                    chs = []
                    for b in grp:
                        placed = False
                        for ch in chs:
                            ok = all((ob[0] == b[0] and ob[1] == b[1]) or (ob[0] < b[0] and ob[1] < b[1]) or (ob[0] > b[0] and ob[1] > b[1]) for ob in ch)
                            if not ok: continue
                            cand_mv = [m for ob in ch for m in ob[2]] + b[2]
                            inf = job_info(I, g, cand_mv)
                            if inf is not None and not (inf[2] & stat_occ):
                                ch.append(b); placed = True; break
                        if not placed: chs.append([b])
                    for ch in chs: jobs.append([m for b in ch for m in b[2]])
                else:
                    chs = []
                    for b in sorted(grp, key=lambda x: (x[0], x[1])):
                        best_c, best_v = -1, -1
                        for ci, ch in enumerate(chs):
                            ok = all((ob[0] < b[0] and ob[1] < b[1]) or (ob[0] == b[0] and ob[1] == b[1]) for ob in ch)
                            if not ok: continue
                            cand_mv = [m for ob in ch for m in ob[2]] + b[2]
                            inf = job_info(I, g, cand_mv)
                            if inf is not None and not (inf[2] & stat_occ):
                                lv = max(ob[1] for ob in ch)
                                if lv > best_v: best_v = lv; best_c = ci
                        if best_c < 0: chs.append([b])
                        else: chs[best_c].append(b)
                    for ch in chs: jobs.append([m for b in ch for m in b[2]])
            cands.append(jobs)
        # Deduplicate by sorted job sizes+durs
        seen = set(); uniq = []
        for js in cands:
            sig = tuple(sorted((len(j), job_info(I, g, j)[3]) for j in js))
            if sig not in seen: seen.add(sig); uniq.append(js)
        return uniq

    def decompose_moves_cands(mvs, occ0_set):
        if not mvs: return [[]]
        pure_y = [(u, v) for u, v in mvs if I['traps'][u][0] == I['traps'][v][0]]
        has_x  = [(u, v) for u, v in mvs if I['traps'][u][0] != I['traps'][v][0]]
        py_cands = decompose_pure_y_smart(pure_y, occ0_set) if pure_y else [[]]
        hx_jobs = []
        if has_x:
            stat_occ = occ0_set - {u for u, v in mvs}
            # Try grouping by (sign_dx, dy) first — clean for x-shifts!
            rem = sorted(has_x, key=lambda m: (-g.move_ns(g.d2(m[0], m[1])), round(g.fy[I['traps'][m[1]][1]]-g.fy[I['traps'][m[0]][1]],1), I['traps'][m[0]][1], I['traps'][m[0]][0]))
            while rem:
                cur = [rem[0]]; used = {0}
                cmap = {I['traps'][rem[0][0]][0]: I['traps'][rem[0][1]][0]}
                rmap = {I['traps'][rem[0][0]][1]: I['traps'][rem[0][1]][1]}
                for i in range(1, len(rem)):
                    u, v = rem[i]
                    ux, uy = I['traps'][u]; vx, vy = I['traps'][v]
                    if ux in cmap and cmap[ux] != vx: continue
                    if uy in rmap and rmap[uy] != vy: continue
                    if ux not in cmap and any((ux < kx and not (vx < kv)) or (ux > kx and not (vx > kv)) for kx, kv in cmap.items()): continue
                    if uy not in rmap and any((uy < ky and not (vy < kv)) or (uy > ky and not (vy > kv)) for ky, kv in rmap.items()): continue
                    nc = dict(cmap); nc[ux] = vx; nr = dict(rmap); nr[uy] = vy
                    csrcs = {m[0] for m in cur} | {u}
                    hit = False
                    for ix in nc:
                        for iy, t in g.by_x.get(ix, ()):
                            if iy in nr and t not in csrcs and t in stat_occ:
                                hit = True; break
                        if hit: break
                    if hit: continue
                    cmap, rmap = nc, nr; cur.append((u, v)); used.add(i)
                hx_jobs.append(cur)
                rem = [rem[i] for i in range(len(rem)) if i not in used]
        return [py + hx_jobs for py in py_cands]

    def fast_pack(jobs, occ_set, ub_limit=10**18):
        if len(jobs) == 0: return 0, []
        durs = [job_info(I, g, j)[3] for j in jobs]
        lb = max(max(durs), (sum(durs) + n_aods - 1) // n_aods)
        if lb >= ub_limit: return None, None
        # Try fast heuristic first; if gap > 2000 or None, invoke exact HiGHS MILP!
        mk, res = pack_phase_exact(I, g, jobs, occ_set, n_aods=n_aods, max_search=2000)
        if mk is not None and mk <= lb + 2000:
            return mk, res
        mk_m, res_m = pack_phase_milp(I, g, jobs, occ_set, n_aods=n_aods, time_limit=0.6)
        if mk_m is not None and (mk is None or mk_m < mk):
            return mk_m, res_m
        return mk, res

    # Precompute clean stage boundaries for each phase p=0..7
    stage_splits = [[] for _ in range(8)]
    for p in range(8):
        ends = sorted({x['off'] + x['dur'] for x in pj[p]})
        for t_split in ends[:-1]:
            st0 = [x for x in pj[p] if x['off'] + x['dur'] <= t_split]
            st1 = [x for x in pj[p] if x['off'] >= t_split]
            if len(st0) + len(st1) == len(pj[p]) and st0 and st1:
                occ_mid_ref = dict(occ_at[p])
                ev = []
                for ji, x in enumerate(st0):
                    ev.append((x['off'], 1, ji, x)); ev.append((x['off']+x['dur'], 0, ji, x))
                ev.sort(key=lambda z: (z[0], z[1]))
                car = {}
                for _, kind, ji, x in ev:
                    if kind == 1: car[ji] = [(occ_mid_ref.pop(u), v) for u, v in x['moves']]
                    else:
                        for a, v in car.pop(ji): occ_mid_ref[v] = a
                stage_splits[p].append((st0, st1, occ_mid_ref))

    # Also detect which phases move 4D vs 3D slices (for smart pruning!)
    def eval_transition(p, st_a, st_b, best_ub=10**18):
        if st_a not in valid_st[p] or st_b not in valid_st[p+1]:
            return None, None
        if st_a == (0, 0) and st_b == (0, 0):
            return orig_durs[p], copy.deepcopy(pj[p])

        sig4_a, sig3_a = PERMS[st_a[0]], PERMS[st_a[1]]
        sig4_b, sig3_b = PERMS[st_b[0]], PERMS[st_b[1]]
        occ_start = apply_s43_occ(occ_at[p], sig4_a, sig3_a)
        occ_end   = apply_s43_occ(occ_at[p+1], sig4_b, sig3_b)
        pos_s = {a: t for t, a in occ_start.items()}
        pos_e = {a: t for t, a in occ_end.items()}
        occ0_set = set(occ_start.keys())

        # Quick lower bound: max single-atom move distance!
        fresh_jobs = []; fresh_moved = set()
        for x in pj[p]:
            if all(occ_at[p].get(u) in fresh_set for u, v in x['moves']):
                fresh_jobs.append(x['moves'])
                for u, v in x['moves']: fresh_moved.add(occ_at[p][u])

        net_mvs = [(pos_s[a], pos_e[a]) for a in pos_s if a not in fresh_moved and pos_s[a] != pos_e[a]]
        if net_mvs:
            max_d = max(I['pickup_ns'] + I['deposit_ns'] + g.move_ns(g.d2(u, v)) for u, v in net_mvs)
            # If max_d alone already exceeds orig_durs[p] + 150000, skip unless st_a != (0,0)!
            if max_d >= best_ub:
                return None, None

        best_mk = best_ub; best_res = None

        # METHOD A: Direct 1-hop decomposition
        for cj in decompose_moves_cands(net_mvs, occ0_set):
            all_j = fresh_jobs + cj
            if len(all_j) <= 10:
                mk, res = fast_pack(all_j, occ0_set, best_mk)
                if mk is not None and mk < best_mk:
                    best_mk, best_res = mk, res

        # METHOD B: Clean temporal 2-stage split (using HiGHS MILP on each stage AND jointly!)
        for st0, st1, occ_mid_ref in stage_splits[p]:
            for mid4, mid3 in {(sig4_a, sig3_a), (sig4_b, sig3_b), (sig4_a, sig3_b), (sig4_b, sig3_a)}:
                occ_mid = apply_s43_occ(occ_mid_ref, mid4, mid3)
                if occ_mid is None: continue
                pm_m = {a: t for t, a in occ_mid.items()}
                mvs0 = [(pos_s[a], pm_m[a]) for a in pos_s if a not in fresh_moved and pos_s[a] != pm_m[a]]
                mvs1 = [(pm_m[a], pos_e[a]) for a in pm_m if a not in fresh_moved and pm_m[a] != pos_e[a]]
                c0s = decompose_moves_cands(mvs0, occ0_set)
                c1s = decompose_moves_cands(mvs1, set(occ_mid.keys()))
                b_mk0, b_r0 = best_mk, None
                for j0 in c0s:
                    if len(fresh_jobs) + len(j0) > 8: continue
                    mk0, r0 = fast_pack(fresh_jobs + j0, occ0_set, b_mk0)
                    if mk0 is not None and mk0 < b_mk0: b_mk0, b_r0 = mk0, r0
                if b_r0 is None: continue
                b_mk1, b_r1 = best_mk - b_mk0, None
                for j1 in c1s:
                    if len(j1) > 8: continue
                    mk1, r1 = fast_pack(j1, set(occ_mid.keys()), b_mk1)
                    if mk1 is not None and mk1 < b_mk1: b_mk1, b_r1 = mk1, r1
                if b_r1 is not None and b_mk0 + b_mk1 < best_mk:
                    best_mk = b_mk0 + b_mk1
                    best_res = list(b_r0) + [{**x, 'off': x['off'] + b_mk0} for x in b_r1]
                # Joint MILP on best j0 + j1 if <= 8 jobs!
                if c0s and c1s and len(fresh_jobs) + len(c0s[0]) + len(c1s[0]) <= 8:
                    mk_j, res_j = fast_pack(fresh_jobs + c0s[0] + c1s[0], occ0_set, best_mk)
                    if mk_j is not None and mk_j < best_mk:
                        best_mk, best_res = mk_j, res_j

        # METHOD C: Pure conjugation when st_a == st_b!
        if st_a == st_b:
            occ_sim = dict(occ_at[p])
            ev = []
            for ji, x in enumerate(pj[p]):
                ev.append((x['off'], 1, ji, x)); ev.append((x['off']+x['dur'], 0, ji, x))
            ev.sort(key=lambda z: (z[0], z[1]))
            car = {}; job_atoms = {}
            for _, kind, ji, x in ev:
                if kind == 1:
                    mv_a = [(occ_sim.pop(u), u, v) for u, v in x['moves']]
                    car[ji] = mv_a; job_atoms[ji] = mv_a
                else:
                    for a, u, v in car.pop(ji): occ_sim[v] = a
            conj_jobs = []; ok_c = True
            for ji, x in enumerate(pj[p]):
                nmv = []
                for a, u, v in job_atoms[ji]:
                    xu = g.fx[I['traps'][u][0]]; xv = g.fx[I['traps'][v][0]]
                    nu = u if (a in fresh_set or xu > 0 or xu < -300) else apply_sigma_trap(u, sig4_a if xu < -110 else sig3_a)
                    nv = v if (a in fresh_set or xv > 0 or xv < -300) else apply_sigma_trap(v, sig4_a if xv < -110 else sig3_a)
                    if nu is None or nv is None: ok_c = False; break
                    nmv.append((nu, nv))
                if not ok_c: break
                if job_info(I, g, nmv) is not None: conj_jobs.append(nmv)
                else:
                    by_s = defaultdict(list)
                    for u, v in nmv: by_s[int((round(g.fy[I['traps'][u][1]],1) - 9.0)//72.0)].append((u, v))
                    for sm in by_s.values():
                        if job_info(I, g, sm) is None: ok_c = False; break
                        conj_jobs.append(sm)
                if not ok_c: break
            if ok_c and len(conj_jobs) <= 10:
                mk, res = fast_pack(conj_jobs, occ0_set, best_mk)
                if mk is not None and mk < best_mk:
                    best_mk, best_res = mk, res

        if best_res is None: return None, None
        return best_mk, best_res

    INF = 10**18
    dp = [defaultdict(lambda: INF) for _ in range(9)]
    parent = [{} for _ in range(9)]
    saved_jobs = {}
    dp[0][(0, 0)] = 0

    for p in range(8):
        # Beam / exact over all active states in dp[p] (prune states > min_dp + 120,000 ns!)
        min_prev = min(dp[p].values())
        active = [(st, v) for st, v in dp[p].items() if v <= min_prev + 120000]
        for st_a, va in active:
            for st_b in valid_st[p+1]:
                if p == 7 and st_b != (0, 0): continue
                # Prune transition if va alone already >= dp[p+1][st_b]!
                ub = dp[p+1][st_b] - va
                # Also cap per-phase transition at orig_durs[p] + 80000
                ub = min(ub, orig_durs[p] + 80000)
                if ub <= 0: continue
                mk, res = eval_transition(p, st_a, st_b, ub)
                if mk is None: continue
                if va + mk < dp[p+1][st_b]:
                    dp[p+1][st_b] = va + mk
                    parent[p+1][st_b] = st_a
                    saved_jobs[(p, st_a, st_b)] = (mk, res)
        best_p = min(dp[p+1].values())
        print(f"  after P{p}: best dp={best_p:,} (orig cum={sum(orig_durs[:p+1]):,}, delta={best_p-sum(orig_durs[:p+1]):+,} ns, active_next={len(dp[p+1])}, t={time.time()-t0:.1f}s)", flush=True)

    path = [(0, 0)] * 9
    cur = (0, 0)
    for p in range(8, 0, -1):
        prev = parent[p][cur]; path[p-1] = prev; cur = prev
    print("  WINNING S3xS3 PATH (4D, 3D):", [(PERMS[a], PERMS[b]) for a, b in path])

    pj_new = copy.deepcopy(pj)
    for p in range(8):
        mk, res = saved_jobs[(p, path[p], path[p+1])]
        pj_new[p] = res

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
    new_durs = [max((x['off'] + x['dur'] for x in pj_new[p]), default=0) for p in range(12)]
    print(f"  >>> RESULT [{tag}]: status={res['status']} total={t_end:,} (vs orig={orig_score:,} -> DELTA = {t_end-orig_score:+,} ns!!)")
    if res['status'] != 'accepted':
        print("  FAIL:", res.get('detail'))
    else:
        print("  new phases:", new_durs)
        out_path = f"/home/winterresearch/qarena_work/fm_s3xs3_{tag}.json"
        open(out_path, 'w').write(json.dumps(out_art))
        print(f"  SAVED VERIFIED GOLD #1: {out_path}!")
    return out_art, t_end, res

if __name__ == '__main__':
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else 'n2'
    if which == 'n2':
        optimize_s3xs3('factory-move-f3-n2', '/home/winterresearch/qarena_work/ref_factorymove_n2_top.json', 'n2_top', 2)
    elif which == 'n4_ref15':
        optimize_s3xs3('factory-move-f3-n4', '/home/winterresearch/qarena_work/ref_factorymove_top.json', 'n4_ref15', 4)
    elif which == 'n4_ref9':
        optimize_s3xs3('factory-move-f3-n4', '/home/winterresearch/qarena_work/ref_factorymove_9.json', 'n4_ref9', 4)
