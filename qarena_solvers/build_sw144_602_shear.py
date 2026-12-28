import json, os, subprocess, sys, time

sys.path.insert(0, "/home/winterresearch/qarena_work")
sys.path.insert(0, "/home/winterresearch/qarena_asm_work/qarena_verifiers/stackwire/qarena-stackwire/verifiers")
import stackwire
from build_sw144_604_shift1 import trace_2d, poly_pts

DX = {"6":1,"4":-1,"8":0,"2":0,"9":1,"7":-1,"3":1,"1":-1,"U":0,"D":0}
DY = {"6":0,"4":0,"8":1,"2":-1,"9":1,"7":1,"3":-1,"1":-1,"U":0,"D":0}
DZ = {"6":0,"4":0,"8":0,"2":0,"9":0,"7":0,"3":0,"1":0,"U":1,"D":-1}

def sx(x, y): return (x - 1) if (285 <= y <= 419) else x

def shear_bridge(rt):
    pts = [(sx(px, py), py) for px, py in trace_2d(rt)]
    out = [pts[0]]
    for nx, ny in pts[1:]:
        px, py = out[-1]
        if abs(nx - px) == 2:
            # Bridge on the shifted side (285 <= y <= 419) -> ZERO interior collisions!
            by = ny if (285 <= ny <= 419) else py
            out.append(((px + nx) // 2, by))
        out.append((nx, ny))
    return out

def main():
    with open("/home/winterresearch/qarena_asm_work/qarena_verifiers/stackwire/qarena-stackwire/instances/stackwire/sw-gross-144.json") as f:
        I = json.load(f)
    with open("/home/winterresearch/qarena_work/ref_stackwire_sw-gross-144_39.json") as f:
        ref = json.load(f)

    old_pos = ref["positions"]; ref_routes = ref["routes"]; couplers = I["couplers"]
    W, H, P, PAD, N, ML, MB = I["width"], I["height"], I["pitch"], I["pad"], I["n"], I["max_length"], I["max_bumps"]
    pos = [[sx(ox, oy), oy] for ox, oy in old_pos]

    promoted = {669, 675}
    t0_ks = [k for k in range(len(couplers)) if ref_routes[k][0] == 0 or k in promoted]
    t1_ks = [k for k in range(len(couplers)) if k not in set(t0_ks)]

    # Exact 1px micro-nudges at y=308 right (inside shear band 285..419) + y=218,488 left:
    pts646 = [(min(341, px), py) if 285 <= py <= 419 else (px, py) for px, py in shear_bridge(ref_routes[646])]
    pts169 = [(339, 306) if (px, py) == (340, 306) else (px, py) for px, py in shear_bridge(ref_routes[169])]
    p591 = shear_bridge(ref_routes[591])
    i591 = [i for i, p in enumerate(p591) if p == (336, 305)][0]
    pts591 = p591[:i591+1] + [(336, 306), (337, 307), (338, 308), (339, 308), (340, 308)]
    p164 = shear_bridge(ref_routes[164])
    i164 = [i for i, p in enumerate(p164) if p == (334, 309)][0]
    pts164 = p164[:i164+1] + [(335, 310), (336, 310), (337, 310), (338, 310), (339, 310), (340, 309)]

    # Left y=218 & y=488 (x0=14, pad=13..15 -> push 634 & 724 to x=14, 157 & 721 to x=16, freeing x=12 for 632/278!):
    pts157 = [(16, 221) if (px, py) == (14, 221) else ((16, 222) if (px, py) == (15, 222) else ((15, 220) if (px, py) == (15, 220) else (px, py))) for px, py in shear_bridge(ref_routes[157])]
    # Actually simplest: keep 634 on x>=14 at y<=223 and peel 157 & 579 around it!
    p634 = shear_bridge(ref_routes[634])
    i226 = [i for i, p in enumerate(p634) if p == (16, 226)][0]
    pts634 = p634[:i226+1] + [(15, 225), (14, 224), (14, 223), (14, 222), (14, 221), (14, 220), (14, 219)]
    # 633: keep x>=12 at y=281..290 so x=10 stays open at y=285!
    pts633 = [(max(12, px), py) if 281 <= py <= 290 else (px, py) for px, py in shear_bridge(ref_routes[633])]
    # 724: keep on x>=14 at y=482..487 and peel 721 & 723 around it!
    p724 = shear_bridge(ref_routes[724])
    i480 = [i for i, p in enumerate(p724) if p == (15, 480)][0]
    pts724 = [(14, 487), (14, 486), (14, 485), (14, 484), (14, 483), (14, 482), (14, 481)] + p724[i480:]

    # Exact fixed 278 at x=12 around y=482..487 (just like verified 604!) so 704 has x=10 wide open!
    pts278 = [(12, py) if (px == 10 and 482 <= py <= 487) or (px == 11 and py in (481, 488, 489, 490)) else (px, py) for px, py in shear_bridge(ref_routes[278])]
    # Fix 157: nudge (14, 221)->(16, 221), (15, 222)->(16, 222) -> clean dist 2 from 634 at x=14!
    p157 = shear_bridge(ref_routes[157])
    i225 = [i for i, p in enumerate(p157) if p == (18, 225)][0]
    pts157 = p157[:i225+1] + [(17, 224), (17, 223), (16, 222), (16, 221), (16, 220), (15, 219)]
    # Fix 721: push x=16 at y=484..487 -> clean dist 2 from 724 at x=14!
    p721 = shear_bridge(ref_routes[721])
    i481 = [i for i, p in enumerate(p721) if p == (17, 481)][0]
    pts721 = [(15, 487), (16, 486), (16, 485), (16, 484), (16, 483), (16, 482)] + p721[i481:]

    # Pin the 3 outermost meridians (669 at x=353, 675 at x=0/y=0/y=706, 219 at x=2)!
    fixed_pts = {
        669: poly_pts([(343, 8), (353, 8), (353, 698), (343, 698)]),
        675: poly_pts([(131, 7), (131, 0), (0, 0), (0, 706), (131, 706), (131, 699)]),
        219: poly_pts([(11, 8), (2, 8), (2, 698), (11, 698)]),
        646: pts646, 169: pts169, 591: pts591, 164: pts164,
        634: pts634, 633: pts633, 724: pts724, 157: pts157, 721: pts721, 278: pts278,
    }

    border_peel = [
        # Neighbor fixes for 157 & 721:
        579, 723,
        # Right inner -> outer:
        644, 188, 182, 662, 254, 716, 236, 661, 241, 663, 668, 242, 243,
        # Top-left & Bot-left inner -> outer:
        201, 202, 619, 199, 673,
        273, 271, 691, 217,
        # Left inner -> outer:
        632, 206, 704, 700, 208, 226, 650, 224, 679, 225, 223, 218, 680, 681,
    ]
    # ZERO colliding seam nets at y1=285, y2=419!!
    seam_peel = []
    peel_ks = []
    seen = set(fixed_pts.keys())
    for k in seam_peel + border_peel:
        if k not in seen:
            peel_ks.append(k); seen.add(k)
    peel_set = set(peel_ks)

    for k in t0_ks:
        if k in fixed_pts or k in peel_set: continue
        fixed_pts[k] = shear_bridge(ref_routes[k])

    fixed_ks = [k for k in t0_ks if k in fixed_pts]
    ordered_t0 = fixed_ks + peel_ks
    print(f"=== sw-gross-144 SHEAR-602: Tier0={len(t0_ks)} ({len(fixed_ks)} fixed + {len(peel_ks)} peel), Tier1={len(t1_ks)} => TSVs=602 (-4 vs #1!) ===")

    in_t0 = "/home/winterresearch/qarena_work/g144_602_shear_in.txt"
    out_t0 = "/home/winterresearch/qarena_work/g144_602_shear_out.txt"
    with open(in_t0, "w") as f:
        f.write(f"{W} {H} {PAD} {N} {len(ordered_t0)}\n")
        for x, y in pos: f.write(f"{x} {y}\n")
        for k in ordered_t0:
            u, v = couplers[k]
            if k in fixed_pts:
                pts = fixed_pts[k]
                f.write(f"{u} {v} 1 {len(pts)}")
                for x, y in pts: f.write(f" {x} {y}")
                f.write("\n")
            else:
                pts = [(max(0, px), py) for px, py in shear_bridge(ref_routes[k])]
                if k in (278, 704):
                    pts = [(px + 2 if 480 <= py <= 494 else px, py) for px, py in pts]
                f.write(f"{u} {v} 0 {len(pts)}")
                for x, y in pts: f.write(f" {x} {y}")
                f.write("\n")

    p = subprocess.run(["/home/winterresearch/qarena_asm_work/peel_t0", in_t0, out_t0])
    print("peel_t0 rc =", p.returncode)
    if p.returncode != 0: return

    t0_routes = {}
    with open(out_t0) as f:
        for k, line in zip(ordered_t0, f):
            parts = line.rstrip("\n").split(" ")
            t0_routes[k] = [int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), parts[4] if len(parts)>4 else ""]

    I_sub = dict(I); I_sub["couplers"] = [couplers[k] for k in t0_ks]
    res0 = stackwire.check(I_sub, {"positions": pos, "routes": [t0_routes[k] for k in t0_ks]})
    print("*** TIER-0 CHECK (563/564 edges!!):", res0["status"], res0.get("score"), res0.get("detail",{}).get("reason","OK"))
    if res0["status"] != "accepted": return

    # Tier 1: keep all non-seam-crossing Tier-1 routes warm (shifted by sx) and warm-route ONLY seam-crossing Tier-1 routes!
    in_t1 = "/home/winterresearch/qarena_work/g144_602_shear_t1_in.txt"
    out_t1 = "/home/winterresearch/qarena_work/g144_602_shear_t1_out.txt"
    warm_cnt = 0; new_cnt = 0
    with open(in_t1, "w") as f:
        f.write(f"{W} {H} {P} {PAD} {ML} {MB} {N} {len(t1_ks)}\n")
        for x, y in pos: f.write(f"{x} {y}\n")
        for k in t1_ks:
            u, v = couplers[k]
            t, z, x, y, mv = ref_routes[k]
            pts = [(z, sx(x, y), y)]
            for ch in mv:
                x += DX[ch]; y += DY[ch]; z += DZ[ch]
                pts.append((z, sx(x, y), y))
            near_seam = any(py in (284, 285, 419, 420) or px < 0 for _, px, py in pts)
            if near_seam:
                f.write(f"{u} {v} 0\n"); new_cnt += 1
            else:
                f.write(f"{u} {v} {len(pts)}")
                for zz, xx, yy in pts: f.write(f" {zz} {xx} {yy}")
                f.write("\n"); warm_cnt += 1
    print(f"Tier-1 running inc_hv_tier1_v3 (warm={warm_cnt}, new={new_cnt}) on {len(t1_ks)} nets...")
    p2 = subprocess.run(["/home/winterresearch/qarena_asm_work/inc_hv_tier1_v3", in_t1, out_t1, "160", "warm"])
    if p2.returncode != 0: return

    t1_routes = {}
    with open(out_t1) as f:
        for k, line in zip(t1_ks, f):
            parts = line.rstrip("\n").split(" ")
            t1_routes[k] = [int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), parts[4] if len(parts)>4 else ""]

    routes = [t0_routes[k] if k in t0_routes else t1_routes[k] for k in range(len(couplers))]
    art = {"positions": pos, "routes": routes}
    res = stackwire.check(I, art)
    print(f"*** OFFICIAL VERIFIER [sw-gross-144 TSVs=602]: status={res['status']} score={res.get('score')} ***")
    if res["status"] != "accepted":
        print("  DETAIL:", res.get("detail"))
    else:
        out_json = "/home/winterresearch/qarena_work/gold_stackwire_sw-gross-144_602.json"
        with open(out_json, "w") as f: json.dump(art, f)
        print(f"*** VERIFIED GOLD #1 SAVED: {out_json} | score={res['score']} (SMASHES #1=606 BY -4 TSVs!!) ***")

if __name__ == "__main__":
    main()
