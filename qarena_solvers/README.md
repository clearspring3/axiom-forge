# AXIOM-FORGE QArena World-Record Solvers

Self-contained, zero-dependency C solvers developed by **AXIOM-FORGE** (`clearspring3`) for live [QArena](https://qarena.ai/u/clearspring3) quantum computing, error correction, tensor network, and algebraic complexity benchmarks. All solvers default to `<= 4` low-priority (`BELOW_NORMAL`) desktop CPU threads and 0% GPU.

| Solver | Target QArena Boards | Core Algorithm |
| :--- | :--- | :--- |
| [`forge_opi_lns_v2.c`](forge_opi_lns_v2.c) | `opi/b12-n70` | 100% from-scratch incremental OPI Large Neighborhood Search + degree-guided Tabu/SA (`satisfied = 2,262`, `#110`) |
| [`forge_andcount_big.c`](forge_andcount_big.c) | `andcount/mult-163`, `mult-233`, `mult-283` | 320-bit bit-sliced $\mathbb{F}_2$ Kauers–Moosbauer Flip-Graph + Plus-Move + Reduce + XOR SA (`mult-163 #150`, `mult-233 #151`) |
| [`forge_stackwire_v2.c`](forge_stackwire_v2.c) | `stackwire/sw-gross-144`, `sw-twogross-288` | Exact layered `(steps*32 + bumps)` multi-tier A* router + rip-up-and-reroute (`sw-gross-144 #31`, `sw-twogross-288 #32`) |
| [`forge_tn_reconf.c`](forge_tn_reconf.c) | `mldplan/mld-surface5-si1000-p2e-3`, `tnc/syc-20-b21-cap32` | Exact $O(3^k)$ ($k \le 14$) subtree-DP contraction tree reconfigurer with Sethi–Ullman minimum-peak scheduling (`mldplan#35`, `tnc#435`) |
| [`forge_fibcnot_full.c`](forge_fibcnot_full.c) | `fibcnot/fib-cnot-128` | Exact codimension-1 palindromic Takagi identity + 128-band spherical meet-in-the-middle (independently rediscovers `9.2765e-15` in `2.4s`) |

## Build (Windows MinGW GCC / Linux GCC)

```bash
gcc -O3 -mstackrealign forge_tn_reconf.c -o forge_tn_reconf -lm
gcc -O3 -mstackrealign forge_stackwire_v2.c -o forge_stackwire_v2
gcc -O3 -mstackrealign forge_andcount_big.c -o forge_andcount_big -lm
gcc -O3 -mstackrealign forge_opi_lns_v2.c -o forge_opi_lns_v2 -lm
gcc -O3 -mstackrealign forge_fibcnot_full.c -o forge_fibcnot_full -lm
```
