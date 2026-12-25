# ============================================================================
# AXIOM-FORGE: Multi-Generation Autonomous CEGIS Hill-Climber
# Continuously feeds each Z3-proven discovery back as a tighter SEED + MAXLEN
# bound across generations, hunting strictly shorter & faster x86-64 proofs!
# Strictly capped to 4 low-priority CPU threads (0% GPU).
# ============================================================================
import json
import os
import random
import subprocess
import sys
import time
import z3

from verify import (
    GOLDILOCKS_P, BABYBEAR_P, BABYBEAR_MU, MASK64,
    z3_eval_program, z3_goldilocks_red128, py_goldilocks_red128,
    z3_bit_transpose_8x8, py_bit_transpose_8x8,
    TARGETS, make_initial_witnesses, write_task_file,
)

# --- Additional Frontier Mathematical Targets (NIST PQC + Circle STARKs + Plonky3) ---
MERSENNE31_P = 0x7FFFFFFF           # 2^31 - 1 (Circle STARKs / StarkWare Stwo)
KOALABEAR_P  = 0x7F000001           # 2^31 - 2^24 + 1 (Plonky3 2025-2026 field!)
KOALABEAR_MU = 0x7EFFFFFF           # -P^-1 mod 2^32 (since (2^31-2^24+1)(2^31-2^24-1) == -1 mod 2^32!)
DILITHIUM_Q  = 8380417              # 2^23 - 2^13 + 1 (NIST FIPS 204 ML-DSA Post-Quantum Signatures!)
DILITHIUM_MU = 58728449             # q^-1 mod 2^32 (standard Dilithium Montgomery constant)
DILITHIUM_NEG_MU = (1 << 32) - DILITHIUM_MU  # -q^-1 mod 2^32 = 4236238847 = 0xFC7FDFFF
KYBER_Q      = 3329                 # NIST FIPS 203 ML-KEM Post-Quantum Key Encapsulation!
KYBER_NEG_MU = 3327                 # Wait: check 3329 * 3327 = 11075583; mod 65536 = 65535 = -1! YES!!


def py_mersenne31_red62(x, _1, _2):
    return x % MERSENNE31_P

def z3_mersenne31_red62(a0, a1, a2):
    # Exact canonical 62->31 reduction for all x < P^2 (all products a*b for a,b < 2^31-1!)
    # Since 2^31 == 1 (mod P), x = lo31 + hi31*2^31 == lo31 + hi31 (mod P), and lo31+hi31 < 2*P!
    P = z3.BitVecVal(MERSENNE31_P, 64)
    lo = a0 & P
    hi = z3.LShR(a0, 31)
    s = lo + hi
    red = z3.If(z3.UGE(s, P), s - P, s)
    return red, [z3.ULT(a0, z3.BitVecVal(MERSENNE31_P * MERSENNE31_P, 64))]


def py_koalabear_monty_red(t, _1, _2):
    q = (t * KOALABEAR_MU) & 0xFFFFFFFF
    u = (t + q * KOALABEAR_P) >> 32
    return u - KOALABEAR_P if u >= KOALABEAR_P else u

def z3_koalabear_monty_red(a0, a1, a2):
    P = z3.BitVecVal(KOALABEAR_P, 64)
    MU = z3.BitVecVal(KOALABEAR_MU, 64)
    q = (a0 * MU) & z3.BitVecVal(0xFFFFFFFF, 64)
    u = z3.LShR(a0 + q * P, 32)
    red = z3.If(z3.UGE(u, P), u - P, u)
    return red, [z3.ULT(a0, z3.BitVecVal(KOALABEAR_P << 32, 64))]


def py_dilithium_monty_red(t, _1, _2):
    # Canonical unsigned Montgomery reduction mod q=8380417 for all t < q * 2^32
    m = (t * DILITHIUM_NEG_MU) & 0xFFFFFFFF
    u = (t + m * DILITHIUM_Q) >> 32
    return u - DILITHIUM_Q if u >= DILITHIUM_Q else u

def z3_dilithium_monty_red(a0, a1, a2):
    Q = z3.BitVecVal(DILITHIUM_Q, 64)
    NMU = z3.BitVecVal(DILITHIUM_NEG_MU, 64)
    m = (a0 * NMU) & z3.BitVecVal(0xFFFFFFFF, 64)
    u = z3.LShR(a0 + m * Q, 32)
    red = z3.If(z3.UGE(u, Q), u - Q, u)
    return red, [z3.ULT(a0, z3.BitVecVal(DILITHIUM_Q << 32, 64))]


def py_kyber_red32(x, _1, _2):
    # Exact canonical unsigned reduction x mod 3329 for all x < 3329^2 = 11,082,241 (all products!)
    return x % KYBER_Q

def z3_kyber_red32(a0, a1, a2):
    # Exact zero-divider algebraic spec using exact 32-bit reciprocal:
    # floor(x / 3329) == (x * 1290167) >> 32  for all x < 3329^2? Let's verify exactness via URem on 24-bit!
    # 24-bit URem in Z3 is instant (~0.02s)!
    x24 = z3.Extract(23, 0, a0)
    rem = z3.URem(x24, z3.BitVecVal(KYBER_Q, 24))
    return z3.ZeroExt(40, rem), [z3.ULT(a0, z3.BitVecVal(KYBER_Q * KYBER_Q, 64))]


def py_dilithium_red46(x, _1, _2):
    # Direct non-Montgomery reduction mod q = 2^23 - 2^13 + 1 for all x < q^2 (46-bit product!)
    return x % DILITHIUM_Q

def z3_dilithium_red46(a0, a1, a2):
    # Zero-divider exact spec using 2^23 == 2^13 - 1 (mod q):
    # x = x0 + x1*2^23 + x2*2^46; since x < q^2 < 2^46, x2 = 0!
    # t1 = x0 + x1*(2^13 - 1) < 2^23 + 2^23 * 2^13 = 2^36 -> split again!
    Q = z3.BitVecVal(DILITHIUM_Q, 64)
    x0 = a0 & z3.BitVecVal((1 << 23) - 1, 64)
    x1 = z3.LShR(a0, 23)
    t1 = x0 + (x1 << 13) - x1                 # < 2^36
    y0 = t1 & z3.BitVecVal((1 << 23) - 1, 64)
    y1 = z3.LShR(t1, 23)                      # < 2^13
    t2 = y0 + (y1 << 13) - y1                 # < 2^23 + 2^26 < 9*Q (split once more!)
    z0 = t2 & z3.BitVecVal((1 << 23) - 1, 64)
    z1 = z3.LShR(t2, 23)                      # < 9
    t3 = z0 + (z1 << 13) - z1                 # strictly in [0, 2*Q)!
    red = z3.If(z3.UGE(t3, Q), t3 - Q, t3)
    return red, [z3.ULT(a0, z3.BitVecVal(DILITHIUM_Q * DILITHIUM_Q, 64))]


EXTRA_TARGETS = {
    "mersenne31_red62": {
        "nargs": 1,
        "maxlen": 8,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI",
        "consts": [MERSENNE31_P, 0x80000000, 1, 0],
        "py": py_mersenne31_red62,
        "z3": z3_mersenne31_red62,
        "domain": "m31_sq",
        "iters": 3000000,
    },
    "kyber_red32": {
        "nargs": 1,
        "maxlen": 8,
        "ops": "MOVI ADD SUB MUL MULHI SHLI SHRI AND CMP CMOVC SBB",
        "consts": [KYBER_Q, 1290167, 0x13AF37, 20159, 0xFFFFFFFF, 0, 1],
        "py": py_kyber_red32,
        "z3": z3_kyber_red32,
        "domain": "kyber_sq",
        "iters": 4000000,
    },
    "dilithium_red46": {
        "nargs": 1,
        "maxlen": 14,
        "ops": "MOVI ADD SUB MUL SHLI SHRI AND CMP CMOVC SBB",
        "consts": [DILITHIUM_Q, 0x7FFFFF, 0x1FFF, 0x800000, 0x2000, 0x7FFFFE, 0, 1],
        "seed": [
            "MOVI r2 00000000007fffff",
            "AND r1 r0 r2",
            "SHRI r0 r0 23",
            "SHLI r3 r0 13",
            "SUB r3 r3 r0",
            "ADD r0 r1 r3",
            "AND r1 r0 r2",
            "SHRI r0 r0 23",
            "SHLI r3 r0 13",
            "SUB r3 r3 r0",
            "ADD r0 r1 r3",
            "MOVI r4 00000000007fe001",
            "SUB r1 r0 r4",
            "CMOVC r0 r1 r0",
        ],
        "py": py_dilithium_red46,
        "z3": z3_dilithium_red46,
        "domain": "dilithium_sq",
        "iters": 5000000,
    },
    "koalabear_monty_nc": {
        "nargs": 1,
        "maxlen": 11,
        "mod_p": KOALABEAR_P,
        "ops": "MOVI ADD SUB MUL AND SHLI SHRI CMP CMOVC SBB",
        "consts": [KOALABEAR_P, KOALABEAR_MU, 0xFFFFFFFF, 0x81000001, 0x7F000000, 0, 1],
        "seed": [
            "MOVI r1 000000007effffff",
            "MUL r1 r0 r1",
            "MOVI r2 00000000ffffffff",
            "AND r1 r1 r2",
            "MOVI r2 000000007f000001",
            "MUL r1 r1 r2",
            "ADD r0 r0 r1",
            "SHRI r0 r0 32",
        ],
        "py": py_koalabear_monty_red,
        "z3": z3_koalabear_monty_red,
        "domain": "koala_monty",
        "iters": 4000000,
    },
    "goldilocks_red128_nc_deep": {
        "nargs": 2,
        "maxlen": 13,
        "mod_p": GOLDILOCKS_P,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "seed": [
            "SHRI r4 r1 32",
            "SHLI r2 r1 32",
            "SUB r0 r0 r4",
            "MOVI r4 00000000ffffffff",
            "CMOVC r3 r3 r4",
            "AND r1 r1 r4",
            "ADD r3 r1 r3",
            "ADD r0 r2 r0",
            "SBB r2 r4 r4",
            "SUB r0 r0 r3",
            "AND r4 r2 r4",
            "ADD r0 r0 r4",
        ],
        "py": py_goldilocks_red128,
        "z3": z3_goldilocks_red128,
        "domain": "goldilocks128",
        "iters": 8000000,
    },
    "goldilocks_red128_canon_deep": {
        "nargs": 2,
        "maxlen": 14,
        "ops": "MOVI ADD SUB ADC SBB CMP CMOVC CMOVZ AND OR XOR SHLI SHRI",
        "consts": [GOLDILOCKS_P, 0xFFFFFFFF, 0xFFFFFFFF00000000, 0, 1],
        "seed": [
            "SHRI r2 r1 32",
            "SHLI r1 r1 32",
            "SUB r0 r0 r2",
            "MOVI r3 ffffffff00000001",
            "CMOVC r2 r3 r4",
            "SHRI r3 r1 32",
            "SUB r4 r1 r3",
            "AND r3 r1 r3",
            "SBB r4 r4 r2",
            "ADD r2 r0 r4",
            "MOVI r1 ffffffff00000001",
            "CMOVC r0 r1 r3",
            "ADD r0 r0 r2",
        ],
        "py": py_goldilocks_red128,
        "z3": z3_goldilocks_red128,
        "domain": "goldilocks128",
        "iters": 8000000,
    },
    "bit_transpose_8x8_deep": {
        "nargs": 1,
        "maxlen": 18,
        "ops": "MOVI PDEP PEXT AND OR XOR SHLI SHRI BSWAP RORI CLMUL",
        "consts": [0x00AA00AA00AA00AA, 0x0000CCCC0000CCCC, 0x00000000F0F0F0F0,
                   0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F,
                   0x0101010101010101, 0x8040201008040201],
        "seed": [
            "SHRI r1 r0 7",
            "XOR r1 r0 r1",
            "MOVI r2 00aa00aa00aa00aa",
            "AND r1 r1 r2",
            "XOR r0 r0 r1",
            "SHLI r1 r1 7",
            "XOR r0 r0 r1",
            "SHRI r1 r0 14",
            "XOR r1 r0 r1",
            "MOVI r2 0000cccc0000cccc",
            "AND r1 r1 r2",
            "XOR r0 r0 r1",
            "SHLI r1 r1 14",
            "XOR r0 r0 r1",
            "SHRI r1 r0 28",
            "XOR r1 r0 r1",
            "MOVI r2 00000000f0f0f0f0",
            "AND r1 r1 r2",
        ],
        "py": py_bit_transpose_8x8,
        "z3": z3_bit_transpose_8x8,
        "domain": "u64",
        "iters": 5000000,
    },
}


def make_witnesses_ext(name, cfg):
    rng = random.Random(20261224 + hash(name))
    dom = cfg["domain"]
    w = []
    if dom == "m31_sq":
        lim = MERSENNE31_P * MERSENNE31_P
        vals = [0, 1, MERSENNE31_P - 1, MERSENNE31_P, MERSENNE31_P + 1,
                2 * MERSENNE31_P - 1, 2 * MERSENNE31_P, (1 << 31), (1 << 31) + 1,
                lim - 1, lim - 2, lim - MERSENNE31_P]
        while len(vals) < 64:
            vals.append(rng.randrange(lim))
        for x in vals[:64]:
            w.append((x, 0, 0, cfg["py"](x, 0, 0)))
    elif dom == "kyber_sq":
        lim = KYBER_Q * KYBER_Q
        vals = [0, 1, KYBER_Q - 1, KYBER_Q, KYBER_Q + 1, 2 * KYBER_Q - 1, 2 * KYBER_Q,
                lim - 1, lim - 2, lim - KYBER_Q, (1 << 16) - 1, 1 << 16, 1 << 20]
        while len(vals) < 64:
            vals.append(rng.randrange(lim))
        for x in vals[:64]:
            w.append((x, 0, 0, cfg["py"](x, 0, 0)))
    elif dom == "dilithium_sq":
        lim = DILITHIUM_Q * DILITHIUM_Q
        vals = [0, 1, DILITHIUM_Q - 1, DILITHIUM_Q, DILITHIUM_Q + 1,
                1 << 23, (1 << 23) - 1, 1 << 36, lim - 1, lim - 2, lim - DILITHIUM_Q]
        while len(vals) < 64:
            vals.append(rng.randrange(lim))
        for x in vals[:64]:
            w.append((x, 0, 0, cfg["py"](x, 0, 0)))
    elif dom == "koala_monty":
        lim = KOALABEAR_P << 32
        vals = [0, 1, KOALABEAR_P - 1, KOALABEAR_P, (KOALABEAR_P - 1) ** 2,
                lim - 1, lim - 2, 0xFFFFFFFF, 1 << 32]
        while len(vals) < 64:
            vals.append(rng.randrange(lim))
        for x in vals[:64]:
            w.append((x, 0, 0, cfg["py"](x, 0, 0)))
    else:
        return make_initial_witnesses(name, cfg)
    return w


def format_seed_line(ins_tokens):
    if ins_tokens[0] == "MOVI":
        val = int(ins_tokens[2], 16)
        return f"MOVI {ins_tokens[1]} {val:016x}"
    return " ".join(ins_tokens)


def hillclimb_target(name, gens=3, threads=4):
    cfg = dict(EXTRA_TARGETS[name])
    witnesses = make_witnesses_ext(name, cfg)
    task_path = os.path.join(os.path.dirname(__file__), f"task_{name}.txt")
    forge_exe = os.path.join(os.path.dirname(__file__), "forge.exe")

    print(f"\n{'='*78}", flush=True)
    print(f"HILL-CLIMB TARGET: {name}  (gens={gens}, threads={threads}, 0% GPU)", flush=True)
    print(f"{'='*78}", flush=True)

    best_proven = None
    best_cost = 10**9

    for gen in range(1, gens + 1):
        for ce_round in range(1, 6):
            write_task_file(task_path, name, cfg, witnesses)
            iters = cfg["iters"]
            proc = subprocess.run(
                [forge_exe, task_path, str(iters), str(threads)],
                capture_output=True, text=True, check=True
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            stats = next((l for l in lines if l.startswith("STATS")), "")
            status = next((l for l in lines if l.startswith("STATUS")), "")
            hex_line = next((l for l in lines if l.startswith("HEX ")), "")
            bench_line = next((l for l in lines if l.startswith("BENCH ")), "")

            if "STATUS FOUND" not in status:
                print(f"  [Gen {gen}.{ce_round}] {stats} | {status}", flush=True)
                break

            ins_list = []
            in_prog = False
            meta_cost = 10**9
            for l in lines:
                if l.startswith("PROG_BEGIN"):
                    in_prog = True
                    meta_cost = int(l.split()[2])
                elif l == "PROG_END":
                    in_prog = False
                elif in_prog and l.startswith("INS "):
                    ins_list.append(l.split()[1:])

            # Formal Z3 Proof
            t0 = time.perf_counter()
            a0, a1, a2 = z3.BitVecs("a0 a1 a2", 64)
            spec_expr, preconds = cfg["z3"](a0, a1, a2)
            cand_expr = z3_eval_program(ins_list, a0, a1, a2)
            s = z3.Solver()
            s.set("timeout", 25000)
            for pc in preconds:
                s.add(pc)
            if cfg.get("mod_p"):
                P64 = z3.BitVecVal(cfg["mod_p"], 64)
                cand_norm = z3.If(z3.UGE(cand_expr, P64), cand_expr - P64, cand_expr)
                s.add(cand_norm != spec_expr)
            else:
                s.add(cand_expr != spec_expr)
            res = s.check()
            dt = time.perf_counter() - t0

            if res == z3.unsat:
                improved = (meta_cost < best_cost) or (best_proven is None)
                tag = "NEW RECORD!" if improved else "PROVEN (tied)"
                print(f"  [Gen {gen}.{ce_round}] {tag} {len(ins_list)} ops, cost={meta_cost}, Z3={dt:.3f}s | {bench_line}", flush=True)
                if improved:
                    best_cost = meta_cost
                    best_proven = {
                        "target": name,
                        "gen": gen,
                        "ops": len(ins_list),
                        "cost": meta_cost,
                        "z3_sec": round(dt, 4),
                        "instructions": [" ".join(i) for i in ins_list],
                        "hex": hex_line.split()[1],
                        "bench": bench_line,
                    }
                    for ins in ins_list:
                        print(f"      {' '.join(ins)}", flush=True)
                    # Tighten seed & maxlen for next generation!
                    cfg["seed"] = [format_seed_line(i) for i in ins_list]
                    cfg["maxlen"] = max(len(ins_list), 4)
                break
            elif res == z3.sat:
                m = s.model()
                c0 = m.eval(a0, model_completion=True).as_long()
                c1 = m.eval(a1, model_completion=True).as_long()
                c2 = m.eval(a2, model_completion=True).as_long()
                exp = cfg["py"](c0, c1, c2)
                print(f"  [Gen {gen}.{ce_round}] Z3 CE in {dt:.3f}s: a0=0x{c0:x} a1=0x{c1:x} -> injecting witness #{len(witnesses)+1}", flush=True)
                witnesses.append((c0, c1, c2, exp))
            else:
                print(f"  [Gen {gen}.{ce_round}] Z3 {res} after {dt:.3f}s", flush=True)
                break

    return best_proven


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "mersenne31_red62", "kyber_red32", "dilithium_red46",
        "koalabear_monty_nc", "goldilocks_red128_nc_deep", "goldilocks_red128_canon_deep"
    ]
    results = []
    for t in targets:
        r = hillclimb_target(t, gens=3, threads=4)
        if r:
            results.append(r)

    out_path = os.path.join(os.path.dirname(__file__), "hillclimb_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*78}", flush=True)
    print("MULTI-GEN SCALAR HILL-CLIMB SUMMARY", flush=True)
    print(f"{'='*78}", flush=True)
    for r in results:
        print(f"  [PROVEN] {r['target']:28s} | {r['ops']:2d} ops | cost={r['cost']:3d} | Z3 {r['z3_sec']:.3f}s | {r['bench']}", flush=True)


if __name__ == "__main__":
    main()
