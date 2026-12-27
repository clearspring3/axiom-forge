"""AXIOM-FORGE Concentric Onion C_24 x P_24 Exact 1,128-Edge Tier-0 Builder for stackwire/sw-twogross-288!
Target: 1,128 Tier-0 edges -> tsvs = 1,200 (vs grayarealabs #1 = 1,256 -> -56 TSV leap!!).
Geometry: 24x24 grid on 500x500 chip (pitch=21, pad=1, xs=ys=[8+21*i]).
  - 12 concentric shells of lengths 92, 84, 76, 68, 60, 52, 44, 36, 28, 20, 12, 4 (sum=576).
  - 24 wedges c=0..23, each summing to 24 pads across shells 0..11!
  - Shell 0 has at most 4 pads/wedge -> needs at most 3 outer tracks (fits in 0..6 margin!).
  - Between adjacent shells: pitch=21 -> 9 parallel tracks (needs at most 6!).
"""
import os, sys, json, subprocess

WORK = os.path.expanduser("~/qarena_work")
VER = os.path.join(WORK, "verifiers/stackwire/qarena-stackwire")
I = json.load(open(os.path.join(VER, "instances/stackwire/sw-twogross-288.json")))
art0 = json.load(open(os.path.join(WORK, "best_sw-twogross-288_lpf.json")))
pos0 = art0["positions"]
couplers = I["couplers"]
W, H, N, M = I["width"], I["height"], I["n"], len(couplers)

xs0 = sorted(set(p[0] for p in pos0))
ys0 = sorted(set(p[1] for p in pos0))
x2c0 = {x: i for i, x in enumerate(xs0)}
y2r0 = {y: i for i, y in enumerate(ys0)}
rc0 = [(x2c0[p[0]], y2r0[p[1]]) for p in pos0]
rc2q = {rc0[q]: q for q in range(N)}
emap = {(min(u, v), max(u, v)): k for k, (u, v) in enumerate(couplers)}

def get_shell(s):
    x0, x1 = s, 23 - s
    y0, y1 = s, 23 - s
    pts = []
    for x in range(x0, x1 + 1): pts.append((x, y0))
    for y in range(y0 + 1, y1 + 1): pts.append((x1, y))
    for x in range(x1 - 1, x0 - 1, -1): pts.append((x, y1))
    for y in range(y1 - 1, y0, -1): pts.append((x0, y))
    return pts

# Build exact shell_counts[s][c] for s=0..11 (lengths 92, 84, ..., 4), c=0..23 (each col sums to 24)!
# Notice 92 - 8*s = 24 * q + r! Put the extra +1 on wedges that keep the 4 sides symmetric and
# radially aligned! Even simpler: assign each wedge c=0..23 its angular band around the 4 sides:
# 6 wedges per side (0..5 Top, 6..11 Right, 12..17 Bottom, 18..23 Left).
# In each side of 6 wedges, the shell has (23 - 2*s) pads per side!
# Wait: 4 * (23 - 2*s) = 92 - 8*s!
# So EACH OF THE 4 SIDES gets EXACTLY (23 - 2*s) pads for its 6 wedges!!
# Sum over s=0..11 of (23 - 2*s) = 23 + 21 + 19 + ... + 1 = 144 = 6 * 24!!
# THAT IS 100% SYMMETRIC ACROSS ALL 4 SIDES!!
# Now distribute (23 - 2*s) pads across the 6 wedges (w=0..5) of one side so EVERY wedge sums to 24!
# At shell s, target = 23 - 2*s:
#   s=0 (23): [4,4,4,4,4,3] -> wait: corner wedge gets 3 (ONLY 2 outer tracks at corner!) or middle gets 4!
#   Let's keep the 6 wedges balanced by giving +1 to the wedges with smallest running sum so far!
side_sc = [[0]*6 for _ in range(12)]
tot = [0]*6
for s in range(12):
    L = 23 - 2 * s
    base = L // 6
    rem = L % 6
    # Give base to all 6; give +1 to `rem` wedges (prefer center wedges 2,3,1,4,0,5 when tied so corners stay light!)
    pref = [2, 3, 1, 4, 0, 5]
    order = sorted(range(6), key=lambda w: (tot[w], pref.index(w)))
    for w in range(6):
        side_sc[s][w] = base
    for w in order[:rem]:
        side_sc[s][w] += 1
    for w in range(6):
        tot[w] += side_sc[s][w]

print("Per-side shell counts (s=0..11):", side_sc)
print("Per-wedge totals (must be all 24):", tot)
assert all(t == 24 for t in tot)
for s in range(12):
    assert sum(side_sc[s]) == 23 - 2 * s

# Tile the 6-wedge side pattern across all 4 sides -> 24 wedges!
sc = [side_sc[s] * 4 for s in range(12)]

xs = [8 + 21 * i for i in range(24)]
ys = [8 + 21 * j for j in range(24)]
new_pos = [None] * N
used = set()

for s in range(12):
    sh = get_shell(s)
    P = len(sh)
    assert P == 4 * (23 - 2 * s)
    cur = 0
    for c in range(24):
        cnt = sc[s][c]
        prev = sum(sc[k][c] for k in range(s))
        for j in range(cnt):
            X, Y = sh[(cur + j) % P]
            # Alternating parity in BOTH c and s!
            # So every radial transition Shell s -> Shell s+1 sits at the exact same endpoint with ZERO arch crossings!
            jj = j if ((c + s) % 2 == 0) else (cnt - 1 - j)
            r = 23 - (prev + jj)  # r=23 outermost, r=0 innermost!
            q = rc2q[(c, r)]
            assert (X, Y) not in used
            used.add((X, Y))
            new_pos[q] = [xs[X], ys[Y]]
        cur += cnt

assert all(p is not None for p in new_pos) and len(used) == 576

# Build topological routing order for forge_stackwire_onion_c / forge_stackwire_t0pf:
# Phase A: Radial edges (c, r) -- (c, r+1) for c=0..23, r=0..22 (552 short edges!)
# Phase B: Concentric rings r=23 (outermost!) down to r=0 (innermost!) (576 ring edges!)
edges = []
for c in range(24):
    for r in range(23):
        u, v = rc2q[(c, r)], rc2q[(c, r + 1)]
        edges.append((emap[(min(u, v), max(u, v))], u, v, 0.0))

for r in range(23, -1, -1):
    hug = 0.06 if r >= 20 else (0.02 if r >= 12 else 0.0)
    for c in range(24):
        u, v = rc2q[(c, r)], rc2q[((c + 1) % 24, r)]
        edges.append((emap[(min(u, v), max(u, v))], u, v, hug))

assert len(edges) == 1128 and len(set(e[0] for e in edges)) == 1128

in_path = os.path.join(WORK, "sw288_onion_in.txt")
out_path = os.path.join(WORK, "sw288_onion_out.txt")
with open(in_path, "w") as f:
    f.write(f"{W} {H} {N} {M} {I['pad']} {I['pitch']} {I['max_length']} {I['max_bumps']} {I['max_tiers']}\n")
    for p in new_pos:
        f.write(f"{p[0]} {p[1]}\n")
    f.write(f"{len(edges)}\n")
    for k, u, v, hug in edges:
        f.write(f"{k} {u} {v} {hug:.4f}\n")

print(f"Wrote {in_path} with {len(edges)} Tier-0 C_24 x P_24 edges! Running forge_stackwire_onion_c...")
res = subprocess.run([os.path.join(WORK, "forge_stackwire_onion_c"), in_path, out_path],
                     capture_output=True, text=True)
print(res.stdout, res.stderr)
