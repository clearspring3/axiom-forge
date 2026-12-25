# ============================================================================
# AXIOM-FORGE-AVX2: Z3 Formal Bit-Vector Verifier & Multi-Gen SIMD Hill-Climber
# Searches DIRECTLY over 256-bit AVX2 SIMD instructions and proves every
# discovered vector algorithm 100% exact over ALL 2^128 / 2^64 inputs in Z3!
# ============================================================================
import json
import os
import random
import subprocess
import sys
import time
import z3

GOLDILOCKS_P = 0xFFFFFFFF00000001
GOLDILOCKS_EPS = 0x00000000FFFFFFFF
SIGN64 = 0x8000000000000000
MERSENNE31_P = 0x7FFFFFFF
BABYBEAR_P = 0x78000001
KOALABEAR_P = 0x7F000001


def z3_eval_vprog(ins_list, a0, a1, lane_bits):
    Z = z3.BitVecVal(0, lane_bits)
    ALL1 = z3.BitVecVal((1 << lane_bits) - 1, lane_bits)
    v = [a0, a1, Z, Z, Z, Z]
    for p in ins_list:
        op = p[0]
        d = int(p[1][1:])
        if op == "VCONST":
            val = int(p[2], 16) & ((1 << lane_bits) - 1)
            v[d] = z3.BitVecVal(val, lane_bits)
        elif op == "VPADDQ" or op == "VPADDD":
            v[d] = v[int(p[2][1:])] + v[int(p[3][1:])]
        elif op == "VPSUBQ" or op == "VPSUBD":
            v[d] = v[int(p[2][1:])] - v[int(p[3][1:])]
        elif op == "VPAND":
            v[d] = v[int(p[2][1:])] & v[int(p[3][1:])]
        elif op == "VPANDN":
            v[d] = (~v[int(p[2][1:])]) & v[int(p[3][1:])]
        elif op == "VPOR":
            v[d] = v[int(p[2][1:])] | v[int(p[3][1:])]
        elif op == "VPXOR":
            v[d] = v[int(p[2][1:])] ^ v[int(p[3][1:])]
        elif op == "VPCMPGTQ" or op == "VPCMPGTD":
            # Signed greater-than in Z3!
            v[d] = z3.If(v[int(p[2][1:])] > v[int(p[3][1:])], ALL1, Z)
        elif op == "VPCMPEQQ":
            v[d] = z3.If(v[int(p[2][1:])] == v[int(p[3][1:])], ALL1, Z)
        elif op == "VPSLLQI" or op == "VPSLLDI":
            v[d] = v[int(p[2][1:])] << int(p[3])
        elif op == "VPSRLQI" or op == "VPSRLDI":
            v[d] = z3.LShR(v[int(p[2][1:])], int(p[3]))
        elif op == "VPSRADI":
            v[d] = v[int(p[2][1:])] >> int(p[3])
        elif op == "VPMULUDQ":
            al = z3.ZeroExt(32, z3.Extract(31, 0, v[int(p[2][1:])]))
            bl = z3.ZeroExt(32, z3.Extract(31, 0, v[int(p[3][1:])]))
            bs = z3.simplify(bl)
            if z3.is_bv_value(bs) and bs.as_long() == 0xFFFFFFFF:
                v[d] = (al << 32) - al  # exact algebraic identity, avoids Wallace-tree SAT blowup!
            else:
                v[d] = al * bl
        elif op == "VPMULLD":
            v[d] = v[int(p[2][1:])] * v[int(p[3][1:])]
        elif op == "VPMINUD":
            a, b = v[int(p[2][1:])], v[int(p[3][1:])]
            v[d] = z3.If(z3.ULT(a, b), a, b)
        elif op == "VPMAXUD":
            a, b = v[int(p[2][1:])], v[int(p[3][1:])]
            v[d] = z3.If(z3.UGT(a, b), a, b)
        elif op == "VPBLEND":
            a, b, m = v[int(p[2][1:])], v[int(p[3][1:])], v[int(p[4][1:])]
            # Exact byte-wise vpblendvb semantics: bit 7 of each byte selects b vs a
            nbytes = lane_bits // 8
            blended = []
            for bi in range(nbytes):
                hi_bit = z3.Extract(bi * 8 + 7, bi * 8 + 7, m)
                ba = z3.Extract(bi * 8 + 7, bi * 8, a)
                bb = z3.Extract(bi * 8 + 7, bi * 8, b)
                blended.append(z3.If(hi_bit == 1, bb, ba))
            v[d] = z3.Concat(*reversed(blended))
        else:
            raise ValueError(f"Unknown vop {op}")
    return v[0]


def z3_gl_red128(lo, hi):
    P128 = z3.BitVecVal(GOLDILOCKS_P, 128)
    P2_128 = z3.BitVecVal(2 * GOLDILOCKS_P, 128)
    hlo = z3.ZeroExt(96, z3.Extract(31, 0, hi))
    hhi = z3.ZeroExt(96, z3.Extract(63, 32, hi))
    s = P128 + z3.ZeroExt(64, lo) + (hlo << 32) - hlo - hhi
    red = z3.If(z3.UGE(s, P2_128), s - P2_128, z3.If(z3.UGE(s, P128), s - P128, s))
    return z3.Extract(63, 0, red), []

def z3_gl_add(a, b):
    P128 = z3.BitVecVal(GOLDILOCKS_P, 128)
    s = z3.ZeroExt(64, a) + z3.ZeroExt(64, b)
    red = z3.If(z3.UGE(s, P128), s - P128, s)
    P64 = z3.BitVecVal(GOLDILOCKS_P, 64)
    return z3.Extract(63, 0, red), [z3.ULT(a, P64), z3.ULT(b, P64)]

def z3_m31_add(a, b):
    P = z3.BitVecVal(MERSENNE31_P, 32)
    s = a + b
    red = z3.If(z3.UGE(s, P), s - P, s)
    return red, [z3.ULT(a, P), z3.ULT(b, P)]

def z3_bb_add(a, b):
    P = z3.BitVecVal(BABYBEAR_P, 32)
    s = a + b
    red = z3.If(z3.UGE(s, P), s - P, s)
    return red, [z3.ULT(a, P), z3.ULT(b, P)]


VTARGETS = {
    "avx2_goldilocks_red128_nc": {
        "lanes": 64, "nargs": 2, "maxlen": 18, "mod_p": GOLDILOCKS_P,
        "ops": "VCONST VPADDQ VPSUBQ VPAND VPANDN VPOR VPXOR VPCMPGTQ VPCMPEQQ VPSLLQI VPSRLQI VPMULUDQ VPBLEND",
        "consts": [GOLDILOCKS_EPS, GOLDILOCKS_P, SIGN64, 0, 1],
        # Seed with our lo-independent AVX2 non-canonical theorem (ONLY 1 signed compare!)
        "seed": [
            "VCONST v2 00000000ffffffff",
            "VPSRLQI v3 v1 32",
            "VPSLLQI v4 v1 32",
            "VPAND v1 v1 v2",
            "VPCMPEQQ v5 v1 v5",
            "VPSUBQ v4 v4 v3",
            "VCONST v3 0000000000000000",
            "VPCMPEQQ v3 v3 v4",
            "VPANDN v3 v3 v5",
            "VPAND v3 v3 v2",
            "VPOR v1 v1 v3",
            "VCONST v5 8000000000000000",
            "VPXOR v3 v0 v5",
            "VPADDQ v0 v0 v4",
            "VPXOR v5 v0 v5",
            "VPCMPGTQ v3 v3 v5",
            "VPAND v3 v3 v2",
            "VPSUBQ v0 v0 v1",
            "VPADDQ v0 v0 v3",
        ],
        "py": lambda lo, hi: (lo + (hi << 64)) % GOLDILOCKS_P,
        "z3": z3_gl_red128,
        "domain": "gl128",
        "iters": 6000000,
    },
    "avx2_goldilocks_red128_canon": {
        "lanes": 64, "nargs": 2, "maxlen": 18,
        "ops": "VCONST VPADDQ VPSUBQ VPAND VPANDN VPOR VPXOR VPCMPGTQ VPCMPEQQ VPSLLQI VPSRLQI VPMULUDQ VPBLEND",
        "consts": [GOLDILOCKS_EPS, GOLDILOCKS_P, SIGN64, 0, 1],
        # Seed with our Phase 3 Shifted-Interval 2-Compare AVX2 theorem (using VPMULUDQ!)
        "seed": [
            "VCONST v2 00000000ffffffff",
            "VCONST v3 8000000000000000",
            "VPSRLQI v4 v1 32",
            "VPMULUDQ v5 v1 v2",
            "VPXOR v1 v4 v3",
            "VPXOR v2 v0 v3",
            "VPCMPGTQ v1 v1 v2",
            "VCONST v2 ffffffff00000001",
            "VPANDN v1 v1 v2",
            "VPSUBQ v5 v5 v1",
            "VPSUBQ v0 v0 v4",
            "VPXOR v4 v0 v3",
            "VPADDQ v0 v0 v5",
            "VPXOR v3 v0 v3",
            "VPCMPGTQ v4 v4 v3",
            "VPANDN v4 v4 v2",
            "VPADDQ v0 v0 v4",
        ],
        "py": lambda lo, hi: (lo + (hi << 64)) % GOLDILOCKS_P,
        "z3": z3_gl_red128,
        "domain": "gl128",
        "iters": 6000000,
    },
    "avx2_goldilocks_add": {
        "lanes": 64, "nargs": 2, "maxlen": 10,
        "ops": "VCONST VPADDQ VPSUBQ VPAND VPANDN VPOR VPXOR VPCMPGTQ VPBLEND",
        "consts": [GOLDILOCKS_EPS, GOLDILOCKS_P, SIGN64, GOLDILOCKS_P - 1, 0],
        "py": lambda a, b: (a + b - GOLDILOCKS_P) if (a + b >= GOLDILOCKS_P) else (a + b),
        "z3": z3_gl_add,
        "domain": "gl2",
        "iters": 4000000,
    },
    "avx2_m31_add": {
        "lanes": 32, "nargs": 2, "maxlen": 6,
        "ops": "VCONST VPADDD VPSUBD VPAND VPANDN VPOR VPXOR VPCMPGTD VPMINUD VPMAXUD VPSRLDI",
        "consts": [MERSENNE31_P, 0x80000000, 0, 1],
        "py": lambda a, b: (a + b - MERSENNE31_P) if (a + b >= MERSENNE31_P) else (a + b),
        "z3": z3_m31_add,
        "domain": "m31_2",
        "iters": 2000000,
    },
    "avx2_babybear_add": {
        "lanes": 32, "nargs": 2, "maxlen": 6,
        "ops": "VCONST VPADDD VPSUBD VPAND VPANDN VPOR VPXOR VPCMPGTD VPMINUD VPMAXUD",
        "consts": [BABYBEAR_P, 0x80000000, 0, 1],
        "py": lambda a, b: (a + b - BABYBEAR_P) if (a + b >= BABYBEAR_P) else (a + b),
        "z3": z3_bb_add,
        "domain": "bb_2",
        "iters": 2000000,
    },
}


def make_vwitnesses(name, cfg):
    rng = random.Random(20261224 + hash(name))
    dom = cfg["domain"]
    pairs = []
    if dom == "gl128":
        vals = [0, 1, 0xFFFFFFFE, 0xFFFFFFFF, 0x100000000, GOLDILOCKS_P - 1, GOLDILOCKS_P,
                GOLDILOCKS_P + 1, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF]
        for l in vals[:6]:
            for h in vals[:6]:
                pairs.append((l, h))
        while len(pairs) < 64:
            pairs.append((rng.getrandbits(64), rng.getrandbits(64)))
    elif dom == "gl2":
        vals = [0, 1, 0xFFFFFFFF, GOLDILOCKS_P - 1, GOLDILOCKS_P - 2, 0x8000000000000000]
        for a in vals:
            for b in vals:
                pairs.append((a, b))
        while len(pairs) < 64:
            pairs.append((rng.randrange(GOLDILOCKS_P), rng.randrange(GOLDILOCKS_P)))
    elif dom == "m31_2":
        vals = [0, 1, MERSENNE31_P - 1, MERSENNE31_P - 2, 0x40000000, 0x3FFFFFFF]
        for a in vals:
            for b in vals:
                pairs.append((a, b))
        while len(pairs) < 64:
            pairs.append((rng.randrange(MERSENNE31_P), rng.randrange(MERSENNE31_P)))
    elif dom == "bb_2":
        vals = [0, 1, BABYBEAR_P - 1, BABYBEAR_P - 2, 0x40000000, 0x3C000000]
        for a in vals:
            for b in vals:
                pairs.append((a, b))
        while len(pairs) < 64:
            pairs.append((rng.randrange(BABYBEAR_P), rng.randrange(BABYBEAR_P)))
    return [(a, b, cfg["py"](a, b)) for a, b in pairs[:64]]


def run_avx2_hillclimb(name, gens=3, threads=4):
    cfg = dict(VTARGETS[name])
    witnesses = make_vwitnesses(name, cfg)
    task_path = os.path.join(os.path.dirname(__file__), f"vtask_{name}.txt")
    exe = os.path.join(os.path.dirname(__file__), "forge_avx2.exe")

    print(f"\n{'='*78}", flush=True)
    print(f"AVX2 SIMD HILL-CLIMB: {name}  (lanes={cfg['lanes']}b, gens={gens}, threads={threads})", flush=True)
    print(f"{'='*78}", flush=True)

    best = None
    best_cost = 10**9

    for gen in range(1, gens + 1):
        for rnd in range(1, 5):
            # Ensure witness count is multiple of 8 (pad from front if needed)
            w_pad = list(witnesses)
            while len(w_pad) % 8 != 0:
                w_pad.append(w_pad[0])
            w_pad = w_pad[:64]

            with open(task_path, "w") as f:
                f.write(f"LANES {cfg['lanes']}\n")
                f.write(f"NARGS {cfg['nargs']}\n")
                f.write(f"MAXLEN {cfg['maxlen']}\n")
                if cfg.get("mod_p"):
                    f.write(f"MODP {cfg['mod_p']:016x}\n")
                f.write(f"OPS {cfg['ops']}\n")
                for c in cfg["consts"]:
                    f.write(f"CONST {c:016x}\n")
                for s_ins in cfg.get("seed", []):
                    f.write(f"SEED {s_ins}\n")
                for a0, a1, exp in w_pad:
                    f.write(f"W {a0:016x} {a1:016x} {exp:016x}\n")

            proc = subprocess.run([exe, task_path, str(cfg["iters"]), str(threads)],
                                  capture_output=True, text=True, check=True)
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            stats = next((l for l in lines if l.startswith("STATS")), "")
            status = next((l for l in lines if l.startswith("STATUS")), "")
            if "STATUS FOUND" not in status:
                print(f"  [Gen {gen}.{rnd}] {stats} | {status}", flush=True)
                break

            ins_list = []
            meta_cost = 10**9
            in_p = False
            for l in lines:
                if l.startswith("VPROG_BEGIN"):
                    in_p = True
                    meta_cost = int(l.split()[2])
                elif l == "VPROG_END":
                    in_p = False
                elif in_p and l.startswith("VINS "):
                    ins_list.append(l.split()[1:])

            # Formal Z3 proof over ALL 2^128 / 2^64 inputs!
            t0 = time.perf_counter()
            a0, a1 = z3.BitVecs("a0 a1", cfg["lanes"])
            spec_expr, preconds = cfg["z3"](a0, a1)
            cand_expr = z3_eval_vprog(ins_list, a0, a1, cfg["lanes"])
            s = z3.Solver()
            s.set("timeout", 25000)
            for pc in preconds:
                s.add(pc)
            if cfg.get("mod_p"):
                Pm = z3.BitVecVal(cfg["mod_p"], cfg["lanes"])
                cand_norm = z3.If(z3.UGE(cand_expr, Pm), cand_expr - Pm, cand_expr)
                s.add(cand_norm != spec_expr)
            else:
                s.add(cand_expr != spec_expr)
            res = s.check()
            dt = time.perf_counter() - t0

            if res == z3.unsat:
                improved = (meta_cost < best_cost) or (best is None)
                tag = "NEW AVX2 RECORD!" if improved else "PROVEN (tied)"
                print(f"  [Gen {gen}.{rnd}] {tag} {len(ins_list)} vops, cost={meta_cost}, Z3={dt:.3f}s | {stats}", flush=True)
                if improved:
                    best_cost = meta_cost
                    best = {
                        "target": name,
                        "gen": gen,
                        "vops": len(ins_list),
                        "cost": meta_cost,
                        "z3_sec": round(dt, 4),
                        "instructions": [" ".join(i) for i in ins_list],
                    }
                    for ins in ins_list:
                        print(f"      {' '.join(ins)}", flush=True)
                    # Tighten seed for next generation!
                    new_seed = []
                    for ins in ins_list:
                        if ins[0] == "VCONST":
                            new_seed.append(f"VCONST {ins[1]} {int(ins[2], 16):016x}")
                        else:
                            new_seed.append(" ".join(ins))
                    cfg["seed"] = new_seed
                    cfg["maxlen"] = max(len(ins_list), 4)
                break
            elif res == z3.sat:
                m = s.model()
                c0 = m.eval(a0, model_completion=True).as_long()
                c1 = m.eval(a1, model_completion=True).as_long()
                exp = cfg["py"](c0, c1)
                print(f"  [Gen {gen}.{rnd}] Z3 CE in {dt:.3f}s: a0=0x{c0:x} a1=0x{c1:x} -> injecting!", flush=True)
                # Replace last random witness with counterexample so we stay at 64
                witnesses.insert(0, (c0, c1, exp))
                witnesses = witnesses[:64]
            else:
                print(f"  [Gen {gen}.{rnd}] Z3 {res} after {dt:.3f}s", flush=True)
                break

    return best


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(VTARGETS.keys())
    results = []
    for t in targets:
        r = run_avx2_hillclimb(t, gens=3, threads=4)
        if r:
            results.append(r)

    with open(os.path.join(os.path.dirname(__file__), "avx2_discoveries.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*78}", flush=True)
    print("AVX2 SIMD FORMAL SUPEROPTIMIZER SUMMARY", flush=True)
    print(f"{'='*78}", flush=True)
    for r in results:
        print(f"  [PROVEN] {r['target']:28s} | {r['vops']:2d} vops | cost={r['cost']:3d} | Z3 {r['z3_sec']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
