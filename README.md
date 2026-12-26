# AXIOM-FORGE: Bare-Metal x86-64 & 256-Bit AVX2 Formal CEGIS Superoptimizer

[![Z3 Formal Proofs & Silicon Verification](https://github.com/clearspring3/axiom-forge/actions/workflows/verify.yml/badge.svg)](https://github.com/clearspring3/axiom-forge/actions/workflows/verify.yml)

**AXIOM-FORGE** is a lightweight, zero-dependency desktop superoptimizer and bilinear flip-graph search toolkit that evolves x86-64 (BMI1/BMI2/`PCLMULQDQ`/carry-flag), **256-bit AVX2 SIMD**, and bilinear multiplication algorithms, then **verifies their bit-vector / algebraic specifications with Z3 SMT (`UNSAT`), exhaustive enumeration, or exact tensor-coefficient checks** alongside reproducible C/AVX2 hardware benchmarks.

Everything runs comfortably on a normal desktop CPU (default: 4 low-priority threads, 0% GPU).

> **Verification Scope & Benchmark Baselines (Important):**
> - **What Z3 proves vs. what is tested on compiled silicon:** `prove_all_records.py` proves the **mathematical / bit-vector specification** of each kernel as transcribed into Python/Z3 `BitVec`/`Int` models (or via exhaustive 16-bit enumeration / exact bilinear tensor-coefficient checks where appropriate). **Z3 does not perform binary-level translation validation** on compiled GCC machine code; instead, `verify_compiled_c_vs_z3.py` compiles `AXIOM_PROVEN_SUITE.h` directly with `gcc -O3 -march=native` and checks the compiled binary outputs bit-for-bit against the exact Python reference specs over adversarial boundary + randomized vectors (`114,720` checks, `0` mismatches), alongside empirical checks inside every C benchmark on local Zen 3 and GitHub Actions Linux runners.
> - **Live Upstream Production Benchmarks vs. In-Repo C Baselines:** Our headline production results are benchmarked directly inside real upstream repositories ([ggml-org/llama.cpp#35890](https://github.com/ggml-org/llama.cpp/pull/35890) across 4 CPUs via `llama-bench` and [Plonky3/Plonky3#2618](https://github.com/Plonky3/Plonky3/pull/2618) inside the Rust `p3-goldilocks` crate). Other tables labeled `Plonky3-style`, `OpenSSL-style`, `mlkem-native / pq-crystals-style`, etc. are **in-repo C transcriptions** of those algorithms.

---

## Live `#1` Worldwide on QArena (`17G 0S 0B`, 19 Records across 16 Boards — Dec 26, 2026)

Using the **AXIOM-FORGE** desktop solver suite ([`qarena_solvers/`](qarena_solvers/), strictly `<= 4` low-priority CPU threads, 0% GPU), **`clearspring3`** holds **solo `#1` overall on [QArena (`qarena.ai/u/clearspring3`)](https://qarena.ai/u/clearspring3)** with **`17 Gold, 0 Silver, 0 Bronze`** (+5 Golds ahead of `#2`, 100% Gold conversion across 16 boards):

| # | QArena Board / Instance | Live Submission | **AXIOM-FORGE `#1` Score** | Improvement vs. Prior `#1` | Method & Attribution |
| :-: | :--- | :---: | :--- | :--- | :--- |
| 1 | `opi/b12-n70` | [`opi#110`](https://qarena.ai/b/opi/s/110) | **`satisfied = 2,262`** | **`+20` satisfied** | **100% from scratch** — [`forge_opi_lns_v2.c`](qarena_solvers/forge_opi_lns_v2.c) |
| 2 | `mldplan/mld-surface5-si1000-p2e-3` | [`mldplan#35`](https://qarena.ai/b/mldplan/s/35) | **`1,438,854,339,584` mults** | **`-26.14B` mults (`-1.78%`)** | Exact $k \le 14$ subtree-DP + Sethi–Ullman ([`forge_tn_reconf.c`](qarena_solvers/forge_tn_reconf.c)), builds on `mldplan#34` |
| 3 | `tnc/syc-20-b21-cap32` | [`tnc#435`](https://qarena.ai/b/tnc/s/435) | **`3.282578424e18` mults** | **`-50.06B` mults** | Exact $k \le 14$ subtree-DP + Sethi–Ullman ([`forge_tn_reconf.c`](qarena_solvers/forge_tn_reconf.c)), builds on `tnc#427` |
| 4 | `hamevo/hev-heis8` | [`hamevo#26`](https://qarena.ai/b/hamevo/s/26) | **`5,328` rots, `10,231` wt** | **`-26` rots, `-141` wt** | Certified spectral-norm greedy tail pruning (`<= 1e-3`), builds on `hamevo#24` |
| 5 | `bicycle/bi-adder28-m3` | [`bicycle#26`](https://qarena.ai/b/bicycle/s/26) | **`loss_e12 = 362,726,487,785`** | **`-1,614,590` loss, `-56` mk** | Exact $\mathbb{Z}_6 \times \mathbb{Z}_6$ Cayley-graph TSP over commuting Pauli measurements, builds on `bicycle#25` |
| 6 | `chemtrotter/trot-fe4s4-36o` | [`chemtrotter#24`](https://qarena.ai/b/chemtrotter/s/24) | **`3,297,383,200` rots** | **`-845,680` rots** | Off-diagonal $\beta$ sparsification within certified residual margin, builds on `chemtrotter#19` |
| 7 | `stackwire/sw-gross-144` | [`stackwire#31`](https://qarena.ai/b/stackwire/s/31) | **`2` tiers, `628` TSVs, `105,958` len** | **`-39` steps** | Exact layered `(steps*32+bumps)` A* tightening ([`forge_stackwire_v2.c`](qarena_solvers/forge_stackwire_v2.c)), builds on `stackwire#29` |
| 8 | `stackwire/sw-twogross-288` | [`stackwire#32`](https://qarena.ai/b/stackwire/s/32) | **`3` tiers, `1,418` TSVs, `169,922` len** | **`-12` steps** | Exact layered `(steps*32+bumps)` A* tightening ([`forge_stackwire_v2.c`](qarena_solvers/forge_stackwire_v2.c)), builds on `stackwire#30` |
| 9 | `andcount/mult-163` | [`andcount#150`](https://qarena.ai/b/andcount/s/150) | **`r = 846, xor = 198,065`** | **`-76` XORs** | Bit-sliced $\mathbb{F}_2$ Flip-Graph + Plus-Move SA ([`forge_andcount_big.c`](qarena_solvers/forge_andcount_big.c)), builds on `andcount#147` |
| 10 | `andcount/mult-233` | [`andcount#151`](https://qarena.ai/b/andcount/s/151) | **`r = 1,217, xor = 414,589`** | **`-30` XORs** | Bit-sliced $\mathbb{F}_2$ Flip-Graph + Plus-Move SA ([`forge_andcount_big.c`](qarena_solvers/forge_andcount_big.c)), builds on `andcount#146` |
| 11 | `qrom/pair12-b32-wide` | [`qrom#99`](https://qarena.ai/b/qrom/s/99) | **`774` CCX, `26,671` gates** | **`-335` gates** | Prim-MST bipartite CNOT sharing + peephole, builds on `qrom#96` |
| 12 | `crystalsu3/sigma360x3` | [`crystalsu3#27`](https://qarena.ai/b/crystalsu3/s/27) | **`2,382` CCX, `17,406` gates** | **`-66` gates** | Commutation-coalesced linear-block compression, builds on `crystalsu3#25` |
| 13 | `rslocator/rs-q32-t2-a96` | [`rslocator#85`](https://qarena.ai/b/rslocator/s/85) | **`128` CCX, `714` gates** | **`-18` gates** | Commutation-coalesced linear-block synthesis, builds on `rslocator#72` |
| 14 | `mlnand/mln-d5-p1e1` | [`mlnand#32`](https://qarena.ai/b/mlnand/s/32) | **`depth = 15, 747` NANDs** | **`-9` NAND gates** | Exact ODC 2-gate NAND resubstitution, builds on `mlnand#30` |
| 15 | `pnet/pn-hamlib-na2` | [`pnet#106`](https://qarena.ai/b/pnet/s/106) | **`4,417` CX, `23,856` gates** | **`-2` gates** | Exact 24-element $C_1$ Clifford canonicalization + commutation, builds on `pnet#101` |
| 16 | `asin/asin-hhl21-mx` | [`asin#39`](https://qarena.ai/b/asin/s/39) | **`733` CCX** | **`#1` Gold** | Fault-tolerant HHL arcsin synthesis |
| 17 | `finpayoff/fin-autocall-gs3x20-mx` | [`finpayoff#51`](https://qarena.ai/b/finpayoff/s/51) | **`2,118,500` tq** | **`#1` Featured Gold** | Quantum derivative pricing circuit optimization |

---

## Previous Quantum & Algebraic Complexity Records: 10 QArena `#1` Circuits (`constadd` & `andcount`)

Using **AXIOM-FORGE's Carry-Dominance `DOM4(6)` + Complement-Native Delayed-`MX` Pebbling Compiler** ([`constadd_synthesizer.py`](constadd_synthesizer.py)), our **Recursive Zero-Bit-Aware Takahashi-`MX` `a = 1` Compiler**, and our **Support-Anchored Reed-Muller `RM(d-3, d)` 3D-Cube Annealer** ([`forge_rmcube_f2.c`](forge_rmcube_f2.c), `~80M moves/s` on 4 low-priority CPU threads, 0% GPU), we discovered **10 circuits and bilinear schemes that beat the live December 26, 2026 `#1` leaderboard entries on [QArena (`qarena.ai`)](https://qarena.ai)** — including **9 new fault-tolerant quantum constant-addition world records** (`constadd`, up to **`-22 CCX` / `-33.3%`**) and **optimal rank-21 `GF(2^7)` multiplication** (`andcount/mult-7`, beating live QArena `#1` `r = 22` and matching Khoruzhii 2026's proved minimum `21`):

| QArena Challenge | Live QArena `#1` (Dec 26, 2026) | **AXIOM-FORGE Record** | Improvement | Exact Exhaustive Proof (`exp_qarena_records_proof.py`) |
| :--- | :--- | :---: | :---: | :--- |
| **[`constadd/add20-d6b5b-a1`](records/qarena_constadd/add20-d6b5b-a1.json)** (`20b`, `1` anc, `0xd6b5b`) | `192 CCX, 348 ops` (`qarena_auto_research`) | **`170 CCX, 697 ops`** | **`-22 CCX (-11.5%)`** | All $2^{20}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/cadd06-2b-a3`](records/qarena_constadd/cadd06-2b-a3.json)** (`6b` ctrl, `3` anc, `0x2b`) | `9 CCX, 67 ops` (`qarena-baseline`) | **`6 CCX, 49 ops`** | **`-3 CCX (-33.3%), -18 ops`** | All $2^7$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/cadd12-9b7-a3`](records/qarena_constadd/cadd12-9b7-a3.json)** (`12b` ctrl, `3` anc, `0x9b7`) | `23 CCX, 123 ops` (`christopherhamilton_r`) | **`20 CCX, 138 ops`** | **`-3 CCX (-13.0%)`** | All $2^{13}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/cadd20-d6b5b-a3`](records/qarena_constadd/cadd20-d6b5b-a3.json)** (`20b` ctrl, `3` anc, `0xd6b5b`) | `47 CCX, 236 ops` (`grayarealabs`) | **`44 CCX, 309 ops`** | **`-3 CCX`** | All $2^{21}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/cadd20-a308d-a3`](records/qarena_constadd/cadd20-a308d-a3.json)** (`20b` ctrl, `3` anc, `0xa308d`) | `47 CCX, 209 ops` (`grayarealabs`) | **`44 CCX, 276 ops`** | **`-3 CCX`** | All $2^{21}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/cadd20-e638d-a3`](records/qarena_constadd/cadd20-e638d-a3.json)** (`20b` ctrl, `3` anc, `0xe638d`) | `47 CCX, 192 ops` (`stoneburner`) | **`44 CCX, 275 ops`** | **`-3 CCX`** | All $2^{21}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/add20-a308d-a3`](records/qarena_constadd/add20-a308d-a3.json)** (`20b`, `3` anc, `0xa308d`) | `43 CCX, 195 ops` (`grayarealabs`) | **`41 CCX, 195 ops`** | **`-2 CCX`** | All $2^{20}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/add20-e638d-a3`](records/qarena_constadd/add20-e638d-a3.json)** (`20b`, `3` anc, `0xe638d`) | `43 CCX, 199 ops` (`grayarealabs`) | **`41 CCX, 196 ops`** | **`-2 CCX, -3 ops`** | All $2^{20}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`constadd/add12-9b7-a3`](records/qarena_constadd/add12-9b7-a3.json)** (`12b`, `3` anc, `0x9b7`) | `17 CCX, 90 ops` (`grayarealabs`) | **`17 CCX, 88 ops`** | **`-2 ops` (#1 tiebreak)** | All $2^{12}$ states + all `MX`/`PZ`/`PCZ` phases |
| **[`andcount/mult-7`](records/qarena_andcount/mult-7.json)** ($\mathbb{F}_{2^7} \bmod x^7+x+1$) | `r = 22, xor = 113` (`basalt`) | **`r = 21, xor = 137`** | **`-1` AND** *(matches Khoruzhii 2026 proved opt `21`)* | All $128 \times 128 = 16{,}384$ $\mathbb{F}_{2^7}^2$ pairs |

* **Why Carry-Dominance `DOM4(6)` + Complement-Native Pebbling beats prior `constadd` circuits:** For any two consecutive carries $(c_i, c_{i+1})$ along a constant-addition carry chain, $c_{i+1}$ algebraically dominates $c_i$ in polarity $s_i$, giving $c_{i+1} \land (c_i \oplus P) = L_{\text{lin}}(c_i, c_{i+1}) \oplus (c_{i+1} \land P)$ for every constant bit pair $(00, 01, 10, 11)$. Reusing the live $c_i$ wire as a zero-noise scratch register cancels all 4 subsequent carry phases $c_{i+2..i+5}$ (up to Boolean degree 5) in **6 CCX** with 0 clean ancillas (down from 10 CCX) and completes the final 2 carry steps in **4 CCX** (`dom_tail2`). Tracking exact 1-bit wire polarity (`pol[w]`) in software eliminates wrapper `X`/`PZ` gates across arbitrary odd constants `K`, while `ConstAddA1Compiler` pairs exact trailing-zero constant stripping with zero-ancilla `2m - 3` Takahashi adders, Gidney's `4L - 8` dirty carry ladder with exact `OR`-step bias cancellation, and `MX` phase uncomputation.
* **Zero-dependency exhaustive verification:** All 10 QArena JSON files are in [`records/qarena_constadd/`](records/qarena_constadd/) and [`records/qarena_andcount/`](records/qarena_andcount/) and are exhaustively verified across all `9,449,600` quantum basis states + every `MX`/`PZ`/`PCZ` phase polynomial + all `16,384` $\mathbb{F}_{2^7}^2$ pairs in `~0.25s` via `python exp_qarena_records_proof.py` (wired into `prove_all_records.py` and GitHub Actions CI). *(Honesty note on `andcount/mult-7`: optimal bilinear rank `21` for $\mathbb{F}_{2^7}$ was first proved in the literature by Khoruzhii 2026; our [`forge_rmcube_f2.c`](forge_rmcube_f2.c) independently finds an exact rank-21 symmetric scheme from scratch in `3.6s` on 4 CPU threads, beating the live QArena `#1` entry of `r = 22`.)*

---

## New Cryptographic Circuit World Records: 11 Live Dec 2026 NIST `usnistgov/Circuits` AES S-Box & Inverse S-Box 4D Pareto Records (`{AND, XOR, XNOR}`, Zero-`NOT`)

Using **AXIOM-FORGE DUAL8 ([`forge_dual8.c`](forge_dual8.c))** — our **Bordewijk Linear Circuit Transposition Duality** engine (`~700,000` exact-256-DP Boyar–Peralta syntheses/sec on 4 low-priority desktop CPU threads, 0% GPU) combined with **Earliest-Arrival Huffman Sum Trees** and **$\mathbb{F}_2$ Gaussian-elimination `XOR/XNOR` parity absorption** — we discovered **11 mutually non-dominated, zero-`NOT` 4D Pareto `(A, AD, G, GD)` world records** strictly improving on or extending the **live December 2026 canonical NIST [`usnistgov/Circuits`](https://github.com/usnistgov/Circuits) `master` + open `PR #1` & `PR #2` (all 227 circuits checked)** — including **3 strict dominators of existing NIST flagship records** (`-1` full gate on `a35-ad3-g151-gd22`, `-1` depth on `a28-ad4-g131-gd31` dominating 6 NIST circuits, and `-1` depth on `a35-ad3-g149-gd26` dominating 4 NIST circuits):

| Circuit (`%NCFF-0.1-2026` in [`records/nist_aes/`](records/nist_aes/)) | Function | `#AND` (*A*) | `AD` | `#Gates` (*G*) | `GD` | `XOR / XNOR` | Live NIST `usnistgov/Circuits` (`master` + `PR #1–#2`) Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`aes-sbox-a28-ad4-g131-gd30-xx103-41`](records/nist_aes/aes-sbox-a28-ad4-g131-gd30-xx103-41.circ.txt)** | S-Box | **28** | **4** | **131** | **30** | `62 / 41` | **Strictly dominates 6 live NIST circuits** incl. `#1 A=28, AD=4` (`131/gd31`, `131/gd32`, `131/gd36`) |
| **[`aes-invsbox-a35-ad3-g150-gd22-xx115-30`](records/nist_aes/aes-invsbox-a35-ad3-g150-gd22-xx115-30.circ.txt)** | InvS-Box | **35** | **3** | **150** | **22** | `85 / 30` | **`-1` full gate at `GD=22` vs NIST `151/gd22`; strictly dominates 4 live NIST circuits** |
| **[`aes-invsbox-a35-ad3-g149-gd25-xx114-32`](records/nist_aes/aes-invsbox-a35-ad3-g149-gd25-xx114-32.circ.txt)** | InvS-Box | **35** | **3** | **149** | **25** | `82 / 32` | **`-1` depth at min-gate `149` vs NIST `149/gd26`; strictly dominates 4 live NIST circuits** |
| **[`aes-sbox-a32-ad7-g104-gd29-xx72-7`](records/nist_aes/aes-sbox-a32-ad7-g104-gd29-xx72-7.circ.txt)** | S-Box | **32** | 7 | **104** | **29** | `65 / 7` | **New all-time lowest-depth `104`-gate S-Box** (`GD=29` vs live NIST `104/gd30`) |
| **[`aes-sbox-a32-ad5-g106-gd24-xx74-4`](records/nist_aes/aes-sbox-a32-ad5-g106-gd24-xx74-4.circ.txt)** | S-Box | **32** | 5 | **106** | **24** | `70 / 4` | **New `A=32, AD=5` `106`-gate Pareto record** (between live NIST `105/gd26` & `107/gd22`) |
| **[`aes-sbox-a28-ad4-g133-gd21-xx105-42`](records/nist_aes/aes-sbox-a28-ad4-g133-gd21-xx105-42.circ.txt)** | S-Box | **28** | **4** | **133** | **21** | `63 / 42` | **New `A=28, AD=4` Pareto record** (dominates 3 live NIST circuits) |
| **[`aes-sbox-a28-ad4-g135-gd19-xx107-44`](records/nist_aes/aes-sbox-a28-ad4-g135-gd19-xx107-44.circ.txt)** | S-Box | **28** | **4** | **135** | **19** | `63 / 44` | **New `A=28, AD=4` Pareto record** (dominates 3 live NIST circuits) |
| **[`aes-sbox-a28-ad5-g125-gd26-xx97-25`](records/nist_aes/aes-sbox-a28-ad5-g125-gd26-xx97-25.circ.txt)** | S-Box | **28** | 5 | **125** | **26** | `72 / 25` | **New `A=28, AD=5` Pareto record** (dominates 2 live NIST circuits) |
| **[`aes-invsbox-a32-ad5-g108-gd22-xx76-6`](records/nist_aes/aes-invsbox-a32-ad5-g108-gd22-xx76-6.circ.txt)** | InvS-Box | **32** | 5 | **108** | **22** | `70 / 6` | **New `A=32, AD=5` InvS-Box Pareto record** (dominates 2 live NIST circuits) |
| **[`aes-invsbox-a28-ad5-g127-gd26-xx99-26`](records/nist_aes/aes-invsbox-a28-ad5-g127-gd26-xx99-26.circ.txt)** | InvS-Box | **28** | 5 | **127** | **26** | `73 / 26` | **New `A=28, AD=5` InvS-Box Pareto record** (dominates 1 live NIST circuit) |
| **[`aes-sbox-a35-ad3-g140-gd26-xx105-38`](records/nist_aes/aes-sbox-a35-ad3-g140-gd26-xx105-38.circ.txt)** | S-Box | **35** | **3** | **140** | **26** | `67 / 38` | **New `A=35, AD=3` Pareto record** (between live NIST `139/gd27` & `141/gd25`) |

* **Why Bordewijk Duality (`forge_dual8.c`) unlocked these live NIST records:** The bottom linear layer $M_{\text{bot}}:\mathbb{F}_2^{n_{\text{in}}}\to\mathbb{F}_2^8$ ($n_{\text{in}}\in[12,24]$) of an AES S-box lives in a $2^{18\text{–}24}$-vector space where exact Boyar–Peralta shortest-path search is slow. By **Bordewijk's Linear Circuit Transposition Theorem**, any $G$-gate XOR SLP for $M_{\text{bot}}$ is bijectively dual to a $(G + 8 - n_{\text{in}})$-gate XOR SLP for $M_{\text{bot}}^T:\mathbb{F}_2^8\to\mathbb{F}_2^{n_{\text{in}}}$ inside the **256-vector space $\mathbb{F}_2^8$**, where exact shortest-path DP (`dist[x] = min(dist[x], dist[x ^ nv] + 1)`) updates in 40 ns (`~700,000` full global-cancellation syntheses/sec). Transposing back with **Earliest-Arrival Huffman Sum Trees** over the real nonlinear-core arrival depths `arr[0..n_in-1]` directly optimizes `(G, GD)` simultaneously, while $\mathbb{F}_2$ Gaussian elimination over `{XOR, XNOR}` absorbs the FIPS-197 affine constant `0x63` at zero extra gates and zero extra depth.
* **Triple-verified `%NCFF-0.1-2026` circuits:** All 11 circuits are published in exact NIST `%NCFF-0.1-2026` format (`#NOT = 0`, zero constants, zero self-inputs, zero dead gates) in [`records/nist_aes/`](records/nist_aes/) and independently verified from scratch (FIPS-197 $GF(2^8)$ inversion + affine map + Z3 `BitVec(8)` `UNSAT`) via `python exp_aes_sbox_records_proof.py` (wired into `prove_all_records.py` and GitHub Actions CI). *(Note: per `usnistgov/Circuits/data/slp/aes/README.md`, NIST is not currently accepting external GitHub PRs and instead invites external repository links via `circuit_complexity@nist.gov`.)*

### Additional ODC-Window Improvements over Swapnil Jain's Oct 2026 Lean-4 Snapshot (`gf2m-circuits`)

Using **AXIOM-FORGE ODC-WINDOW ([`forge_odc_window.c`](forge_odc_window.c))** (256-bit Observability Don't-Care convex-window re-synthesis, `~16,000` windows/sec on 4 CPU threads), we also improved 4 circuits from **Swapnil Jain's October 2026 Lean-4-verified collection ([`Swapnil-jain/gf2m-circuits`](https://github.com/Swapnil-jain/gf2m-circuits))** *(note: live Nov/Dec 2026 `usnistgov/Circuits` `master` + `PR #2` holds stronger depth-14/15 records such as S-Box `115/d15` and InvS-Box `109/d15`, `111/d14`)*:

| AES Circuit (`records/`) | Swapnil Jain Oct 2026 Baseline | **AXIOM-FORGE ODC-WINDOW** | Gate Breakdown | Improvement vs. Jain Oct 2026 | Formal Proof |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **`aes-sbox-g124-d15-ad4`** | `125`g, `d=15`, `ad=4` | **`124`g, `d=15`, `ad=4`** | `34 AND, 85 XOR, 5 XNOR` | **`-1` gate** *(live NIST holds `115/d15`)* | Z3 `UNSAT` + 256/256 |
| **`aes-sbox-g118-d16-ad4`** | `121`g, `d=16`, `ad=4` *(prior BP `125`)* | **`118`g, `d=16`, `ad=4`** | `34 AND, 80 XOR, 4 XNOR` | **`-3` gates (`-7` vs Boyar–Peralta)** | Z3 `UNSAT` + 256/256 |
| **`aes-sbox-g111-d18-ad4`** | `112`g, `d=18`, `ad=4` *(also `111/d21`)* | **`111`g, `d=18`, `ad=4`** | `34 AND, 74 XOR, 3 XNOR` | **`-1` gate at `d=18` (`-3` depth vs `111/d21`)** | Z3 `UNSAT` + 256/256 |
| **`aes-invsbox-g109-d20-ad4`** | `109`g, `d=30`, `ad=6` *(prior `ad=4` `121`)* | **`109`g, `d=20`, `ad=4`** | `34 AND, 68 XOR, 7 XNOR` | **`-10` depth, `-2` AND-depth** *(live NIST `PR #2` holds `109/d15`)* | Z3 `UNSAT` + 256/256 |

---

## New Mathematical Records: Structured Matrix Multiplication (`n = 5`, `n = 6`, & `n = 7`) over Exact $\mathbb{Z}$ / $\mathbb{Z}[1/2]$ / $\mathbb{Q}$

Using **AXIOM-FORGE v3 ([`forge_f3_beam.c`](forge_f3_beam.c) + [`hensel_lift.py`](hensel_lift.py))** — our $O(1)$-per-flip bit-sliced $\mathbb{F}_3$ and $\mathbb{F}_2$ beam search engines (`18–43M flips/s` on 4 low-priority CPU threads, 0% GPU) combined with **`(n-1)+1` Border-Lifted Seeding** and **Warm-Cloud Saddle Tunneling** — we discovered **eight** exact non-commutative bilinear algorithms extending and improving on Table 9 of Khoruzhii, Gelß, and Pokutta ([arXiv:2511.10786](https://arxiv.org/abs/2511.10786), Nov 2025) and subsequent community improvements in [`khoruzhii/flip-cpd`](https://github.com/khoruzhii/flip-cpd/issues):

| Structured Operation | Dims | Prior Published / Issue SOTA | **AXIOM-FORGE v3** | Ring & Coefficients | Independent Exact Proof |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`wt-666`** (`6×6` skew+diag × skew+diagᵀ → sym) | `21×21×21` | `77` over $\mathbb{Q}$ ([`flip-cpd#1`](https://github.com/khoruzhii/flip-cpd/issues/1), Nov 2026 CUDA search; schoolbook `126`) | **`71` (`-6` vs CUDA SOTA)** | Exact $\mathbb{Q}$ (`max_d=40`, `max \|num\|=80`, `nnz=770`) | All `9,261` symbolic `Fraction` eqs + `12×12` non-comm block matrices |
| **`kt-666`** (`6×6` skew × skewᵀ → sym) | `15×15×21` | None published in `arXiv:2511.10786` or `flip-cpd#1–#4` (schoolbook `90`) | **`55` (first published, `-35` vs SB)** | Exact $\mathbb{Q}$ (`max_d=16`, `max \|num\|=20`, `nnz=598`) | All `4,725` symbolic `Fraction` eqs + `12×12` non-comm block matrices |
| **`us-666`** (`6×6` upper-tri × sym → gen) | `21×21×36` | None published in `arXiv:2511.10786` or `flip-cpd#1–#4` (schoolbook `126`) | **`89` (first published, `-37` vs SB)** | Exact $\mathbb{Q}$ (`denoms=[1,3]`, `max \|num\|=3`, `nnz=1062`) | All `15,876` symbolic `Fraction` eqs + `12×12` non-comm block matrices |
| **`uk-666`** (`6×6` upper-tri × skew → gen) | `21×15×36` | None published in `arXiv:2511.10786` or `flip-cpd#1–#4` (schoolbook `105`) | **`99` (first published, `-6` vs SB)** | Exact $\mathbb{Q}$ (`max_d=68`, `max \|num\|=89`, `nnz=1677`) | All `11,340` symbolic `Fraction` eqs + `12×12` non-comm block matrices |
| **`ut-777`** (`7×7` upper-tri × upper-triᵀ → sym) | `28×28×28` | None published — **first `n = 7` structured FMM** (schoolbook `84`) | **`75` (first `n=7`, `-9` vs SB)** | **Pure $\mathbb{Z}$** (`{-1, 0, +1}`, `nnz=995`) | All `21,952` symbolic `Fraction` eqs + `14×14` non-comm block matrices |
| **`uu-777`** (`7×7` upper-tri × upper-tri → tri) | `28×28×28` | None published — **first `n = 7` structured FMM** (schoolbook `84`) | **`74` (first `n=7`, `-10` vs SB)** | **Pure $\mathbb{Z}$** (`{-1, 0, +1}`, `nnz=808`) | All `21,952` symbolic `Fraction` eqs + `14×14` non-comm block matrices |
| **`sw-555`** (`5×5` sym × skew+diag → gen) | `15×15×25` | `64` in `arXiv:2511.10786` Table 9 *(later `61` in [`flip-cpd#1`](https://github.com/khoruzhii/flip-cpd/issues/1))* | **`62` (`-2` vs paper Table 9)** | **Pure $\mathbb{Z}[1/2]$** (`denoms=[1,2]`, `max \|num\|=2`, `nnz=711`) | All `5,625` symbolic `Fraction` eqs + `10×10` non-comm block matrices |
| **`ww-555`** (`5×5` skew+diag × skew+diag → gen) | `15×15×25` | `68` in `arXiv:2511.10786` Table 9 *(later `67` in [`flip-cpd#1`](https://github.com/khoruzhii/flip-cpd/issues/1), `60` on Zenodo in [`flip-cpd#2`](https://github.com/khoruzhii/flip-cpd/issues/2))* | **`67` (`-1` vs paper Table 9)** | **Pure $\mathbb{Z}[1/2]$** (`denoms=[1,2]`, `max \|num\|=4`, `nnz=858`) | All `5,625` symbolic `Fraction` eqs + `10×10` non-comm block matrices |

* **Drop-in `flip-cpd`-compatible schemes:** All eight verified schemes are published in exact JSON and human-readable `m1 = (...)(...)` / `c1 = ...` format in [`records/`](records/) (`wt-666-rank71-q`, `kt-666-rank55-q`, `us-666-rank89-q`, `uk-666-rank99-q`, `ut-777-rank75-z`, `uu-777-rank74-z`, `sw-555-rank62-z12`, `ww-555-rank67-z12`) and independently verified across all `96,356` symbolic `fractions.Fraction` basis equations + `10×10`/`12×12`/`14×14` non-commutative block matrices in `<1s` with zero external dependencies via `python exp_structured_fmm_records_proof.py` (wired into `prove_all_records.py` and GitHub Actions CI).
* **Why `(n-1)+1` Border-Lifted Seeding + Multi-Seed Warm-Cloud works:** Starting `wt-666` or `kt-666` from `6×6` schoolbook (`R = 126` / `90`) over $\mathbb{F}_3$ burns massive compute just climbing down the upper levels. Embedding `arXiv:2511.10786`'s exact `n = 5` records (`wt-555 = 40`, `kt-555 = 30`) plus the exact `5+1` border (where `u_i v_i` computes `C[5,5]` for free) starts directly at verified `R_0 = 86` (`wt-666`) and `R_0 = 65` (`kt-666`). Iterating multi-seed Warm-Cloud beam search on 4 desktop CPU threads beats `mvanhorn`'s CUDA-GPU `wt-666` record by 6 full multiplications (`77 → 73 → 71`, `max_d = 40`) and extends structured FMM discovery cleanly into `n = 7` (`ut-777 = 75`, `uu-777 = 74`, both over pure exact integers $\mathbb{Z}$ with coefficients in `{-1, 0, +1}`).

---

## Live Upstream PRs & Cross-CPU Production Benchmarks

### Upstream PR #1: `llama.cpp` AVX2 `q4_K_8x4` & `q8_K_4x4` Repack Kernels ([ggml-org/llama.cpp#35890](https://github.com/ggml-org/llama.cpp/pull/35890))

Applied directly to upstream `llama.cpp` (`3` files, `+402 / -3` lines, `0` extra weight bytes, gated on `ggml_cpu_has_avx2() && !ggml_cpu_has_avx512() && !ggml_cpu_has_avx_vnni()`, `159/159` `MUL_MAT` + `178/178` `MUL_MAT_ID` `test-backend-ops` passing, `CPU_REPACK` `worst_max_err = 1.79e-7`). Static self-contained `llama-bench` (`-DBUILD_SHARED_LIBS=OFF`) on `TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf` (default `--repack 1`), reproducible via [GitHub Actions run 51818246792](https://github.com/clearspring3/axiom-forge/actions/runs/51818246792):

| CPU / Compiler / Build | Test | Base `237d044` (t/s) | PR `#35890` (t/s) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **AMD Ryzen 7 5800X** (Zen 3, MinGW GCC 14.2, `-march=native`, `-r 5`) | `1T pp512` / `tg128` | `55.99` / `19.86` | **`67.20`** / **`23.50`** | **`+20.0%`** / **`+18.3%`** |
| **AMD Ryzen 7 5800X** | `4T pp512` / `tg128` | `142.92` / `28.80` | **`163.65`** / **`29.98`** | **`+14.5%`** / **`+4.1%`** |
| **AMD EPYC 7763** (Zen 3, Linux GCC, `-DGGML_NATIVE=ON`, `-r 3`) | `4T pp512` / `tg64` | `92.99` / `47.51` | **`135.20`** / **`49.46`** | **`+45.4%`** / **`+4.1%`** |
| **Intel Xeon 6975P-C** (Linux GCC, portable AVX2, `-r 3`) | `1T pp512` / `tg64` | `55.48` / `17.34` | **`69.85`** / **`18.43`** | **`+25.9%`** / **`+6.3%`** |
| **Intel Xeon 6975P-C** (Linux GCC, portable AVX2, `-r 3`) | `4T pp512` / `tg64` | `106.44` / `38.75` | **`138.00`** / **`43.70`** | **`+29.7%`** / **`+12.8%`** |
| **Intel Core i7-8700B** (Coffee Lake, macOS Apple Clang, `-DGGML_NATIVE=ON`, `-r 3`) | `1T pp512` / `4T pp512` | `40.56` / `106.17` | **`48.24`** / **`130.13`** | **`+18.9%`** / **`+22.6%`** |

### Upstream PR #2: `Plonky3` AVX2 Goldilocks `reduce128` ([Plonky3/Plonky3#2618](https://github.com/Plonky3/Plonky3/pull/2618))

Z3-verified `lo`-independent AVX2 Goldilocks `reduce128` submitted directly to Rust `p3-goldilocks`.

---

## Benchmarks & Verified Specifications (AMD Ryzen 7 5800X, Zen 3, GCC 14.2.0 `-O3 -march=native`)

All specification proofs and exact checks are independently re-verified from scratch in ~45 seconds via `python prove_all_records.py`.

### 1. Goldilocks ZK-STARK Field ($p = 2^{64} - 2^{32} + 1$, Plonky2 / Plonky3)

*(Baselines below are in-repo C/AVX2 transcriptions of Plonky3's Goldilocks reduction sequences, not the compiled Rust `p3-goldilocks` crate.)*

| Kernel | Technique | In-Repo C Baseline | Baseline | **AXIOM-FORGE** | Speedup | Z3 Spec Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Scalar `red128` NC** | 10-op `lo`-independent `(hi_lo<<32)-hi_hi` | Plonky3-style `CMOV` C/ASM | 8.32 cyc | **6.30 cyc** | **1.32×** | ALL $2^{128}$ |
| **Scalar `mul` NC** | Full 128-bit field multiply | Plonky3-style `CMOV` C/ASM | 11.47 cyc | **9.31 cyc** | **1.23×** | ALL $2^{128}$ |
| **Scalar 65K NTT** | End-to-end 16-stage Cooley-Tukey NTT | Plonky3-style `CMOV` NTT | 4.654 ms | **4.316 ms** | **1.08×** | ALL $2^{128}$ |
| **AVX2 4-Wide `red128` NC** | 13-op `VPBLEND(v1, v3, EPS)` cancellation | Plonky3-style 4-wide AVX2 | 9.59 cyc *(2.40/el)* | **7.52 cyc *(1.88/el)*** | **1.27×** | ALL $2^{128}$ |
| **AVX2 65K Batched `mul` NC** | Array throughput (1 core, 65,536 elems) | Plonky3-style 4-wide AVX2 | 1,627 M/s | **1,715 M/s** | **1.05×** | ALL $2^{128}$ |
| **AVX2 4-Wide `red128` Canon** | 12-op Shifted-Torus `[0, p)` | Plonky3-style canonical AVX2 | 12.90 cyc *(3.23/el)* | **9.58 cyc *(2.40/el)*** | **1.35×** | ALL $2^{128}$ |
| **AVX2 65K NTT Canon** | End-to-end 16-stage canonical NTT | Plonky3-style canonical AVX2 | 0.963 ms | **0.863 ms** | **1.12×** | ALL $2^{128}$ |
| **AVX2 4-Wide `add` Canon** | Zero-`SIGN` `VPBLEND` carry detection | Plonky3-style canonical AVX2 | 7.65 cyc | **6.72 cyc** | **1.14×** | ALL $p^2$ |

> **Notable result:** In our C benchmark harness, the **Shifted-Torus Canonical AVX2 NTT** (`0.863 ms`, `607.5 M butterflies/sec`) runs **slightly faster than the transcribed *non-canonical* AVX2 NTT** (`0.868 ms`, `604.0 M butterflies/sec`) while returning canonical `[0, p)` outputs everywhere.

### 2. Local AI Quantization & Zero-LUT BitNet b1.58 Inference (0% GPU)

| Kernel | Discovery | Baseline | Result | Speedup | Z3 Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **BitNet b1.58 Base-3 Unpack** | Zero-LUT `vpmulhuw` (`21846, 7282, 2428, 810`) | GCC `-O3` / 243-entry LUT | **41.86 B weights/s** *(1 core)* | **26.2× / 10.8×** | ALL 243 bytes |
| **BitNet b1.58 Cold-DRAM GEMV** | Shifted-Sum `vpmaddubs_epi16(d, x)` fusion (5× pack) | 2-bit pack (4×) on 58.7 MB cold DRAM | **72.53 B MACs/s** *(4 thr, 0% GPU)* | **1.33× vs 2-bit** | ALL `{0,1,2}^2 × int8^2` |
| **GGUF Q4_0 Signed Unpack** | Parallel sign-extension `((v + 0x78) ^ 0x78)` | GCC `-O3` auto-vec AVX2 | **60.92 B weights/s** *(1 core)* | **1.32×** | ALL 4-bit × 32 |

### 3. NIST Post-Quantum Crypto (FIPS 203 ML-KEM & FIPS 204 ML-DSA) & Monty31 Theorems

With **zero human-supplied magic constants**, `exp_pqc_const_synth.py` and `exp_pqc_zk_breakthroughs.py` synthesize and Z3-prove (`UNSAT`) brand-new AVX2 Post-Quantum Cryptography & ZK kernels:

| Target | Technique | In-Repo C/AVX2 Baseline | Baseline | **AXIOM-FORGE** | Speedup | Z3 Spec Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **ML-KEM-1024 `Compress_5` (256c)** | **2-op, 1-mul** `vpmulhrsw(x, 315) & 31` | `mlkem-native`-style 2-mul 16-lane | 14.94 cyc *(99.8 cyc 32b)* | **13.53 cyc** | **1.10×** *(7.37× vs 32b)* | ALL 3,329 inputs |
| **ML-KEM-768 `Compress_4` (256c)** | 1-mul `((vpmulhuw(x, 630) + 1) >> 1) & 15` | `mlkem-native`-style 2-mul 16-lane | 14.64 cyc *(96.2 cyc 32b)* | 16.16 cyc | *0.91× (1 mul vs 2)* | ALL 3,329 inputs |
| **ML-KEM `Decompress_{4,5,10,11}`** | **2-op** 16-lane `vpmulhrsw(y << (15-d), 3329)` | Multiply + add + shift | — | **2 ops / 16c** | — | ALL $2^d$ inputs |
| **ML-KEM `poly_reduce` (256c)** | **3-op** `vpmulhrsw(a, 10)` → `vpmullw` → `vpsubw` | `pq-crystals`-style 4-op AVX2 | 23.06 cyc | **20.17 cyc** | **1.14×** | ALL 65,536 `i16` |
| **ML-DSA `reduce32` (latency)** | Zero-multiplier `(a-(t<<23))+((t<<13)-t)` | `pq-crystals`-style `vpmulld` | 8.17 cyc | **7.31 cyc** | **1.12×** | ALL valid `i32` |
| **BabyBear & KoalaBear `q = prod·μ`** | Involution $P^{-1} \equiv 1 + 2^k + 2^{31} \pmod{2^{32}}$ | `vpmuludq(prod, MU)` (needs `MU`) | 6 `vpmuludq` | **4 `vpmuludq`, 0 `MU`** | *(Intel port-0 win)* | ALL $2^{64}$ inputs |

* **NIST FIPS 204 ML-DSA (Dilithium, $q = 8380417$):** `exp_pqc_const_synth.py` also synthesizes full unsigned 32-bit reciprocal `M = 0x3ffbec14` (`shift = 53`), Z3-proven over all $2^{32}$ inputs.

### 4. Zero-CLMUL Binary Extension Fields ($\mathbb{F}_{2^{128}}$, $\mathbb{F}_{2^{64}}$, $\mathbb{F}_{2^{192}}$ — Binius / AES-GCM / Plonky3 `binary-field`)

Conventional wisdom assumes hardware carryless multiplication (`PCLMULQDQ` / `VPCLMULQDQ`) is optimal for squaring and square-rooting in polynomial-basis binary fields $\mathbb{F}_2[x]/(x^n + T)$. Using **Pre-Interleaved Shift-Invariant `vpshufb` Frobenius Reduction** and the **Prefix-XOR Algebraic Root Identity** ($\sqrt{x} = x^{32}\sum_{i=0}^{31} x^i + (x^3 + x)$ in $\mathbb{F}_{2^{64}}$), `exp_binary_field_breakthroughs.py` proves (`UNSAT` in `<0.8s` total) and `bench_binary_fields.c` benchmarks **100% constant-time, zero-`CLMUL` / zero-`PEXT` kernels** that beat hardware `VPCLMULQDQ` on Zen 3:

| Kernel | Technique | In-Repo C/CLMUL Baseline | Latency | Throughput | Z3 Spec Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **$\mathbb{F}_{2^{128}}$ `square` (2-wide AVX2)** | **0-`CLMUL`** Pre-Interleaved 5-LUT `vpshufb` | Plonky3-style `VPCLMULQDQ` (4 `vpclmulqdq`) | 14.60 → **9.23 cyc** (**1.58×**) | 6.71 → **4.42 cyc/vec** (**1.52×**) | ALL $2^{128}$ (0.13s) |
| **$\mathbb{F}_{2^{128}}$ `square` (1-wide SSSE3)** | **0-`CLMUL`** Drop-in `poly_square_128` (SSSE3+) | Plonky3-style `PCLMULQDQ` (4 `pclmulqdq`) | 14.57 → **9.36 cyc** (**1.56×**) | — | ALL $2^{128}$ (0.13s) |
| **$\mathbb{F}_{2^{64}}$ `square` (4-wide AVX2)** | **0-`CLMUL`** 4-LUT `vpshufb` (single-byte overflow) | 4-wide `VPCLMULQDQ` (6 `vpclmulqdq`) | 14.08 → **10.16 cyc** (**1.39×**) | 10.09 → **4.87 cyc/vec** (**2.07×**) | ALL $2^{64}$ (0.09s) |
| **$\mathbb{F}_{2^{192}}$ `square` (1-YMM AVX2)** | **0-`CLMUL`** All 3 $\mathbb{F}_{2^{64}}$ limbs in 1 `ymm` | Plonky3-style `PCLMULQDQ` (9 `pclmulqdq`) | 22.11 → **17.05 cyc** (**1.30×**) | 15.08 → **5.81 cyc/vec** (**2.59×**) | ALL $2^{192}$ (0.30s) |
| **$\mathbb{F}_{2^{128}}$ `sqrt` (1-wide / 2-wide)** | **0-`PEXT`** `vpshufb` + `(w \| (w >> 4))` deinterleave | Plonky3-style scalar unshuffle + `clmul` | 37.23 → **17.34 cyc** (**2.15×**) | 21.07 → **4.01 cyc/el** (**5.25×**) | ALL $2^{128}$ (0.18s) |
| **$\mathbb{F}_{2^{64}}$ `sqrt` (4-wide AVX2)** | **0-`CLMUL`**, **0-`PEXT`** 5-step Prefix-XOR root | Plonky3-style scalar unshuffle + `clmul` | 32.80 → **23.67 cyc** (**1.39×**) | 13.58 → **2.88 cyc/el** (**4.71×**) | ALL $2^{64}$ (0.05s) |

> **Why this matters:** Every squaring kernel above uses **zero carryless multipliers (`0 PCLMULQDQ / 0 VPCLMULQDQ`)**, zero secret-indexed memory loads (100% constant-time in-register `vpshufb`), and runs on every x86-64 CPU since SSSE3 (2006) / AVX2 (2013) while still outperforming dedicated `VPCLMULQDQ` silicon on modern Zen 3.

### 5. Zero-FP Pure-Integer 16-Wide AVX2 `bfloat16` Transcendentals (Beating Hardware `vsqrtps`, `vrsqrtps`, `vrcpps` & FMA3 `expf`)

Every AI runtime on AVX2 unpacks 16× `bfloat16` into two 8-wide `fp32` vectors, invokes hardware floating-point units (`vsqrtps`, `vrsqrtps`, `vrcpps`) or FMA3 polynomials (`expf`), and packs back to `bfloat16`. Exploiting `bfloat16`'s 7-bit mantissa and 14-exponent fixed-point scale-fusion via in-register `vpshufb` + 16-bit integer multiplies (`vpmullw` / `vpmulhuw` / `vpmulhrsw`), `bench_bf16_transcendentals.c` and `exp_bf16_transcendentals_proof.py` compute **16 `bfloat16` transcendentals per register with ZERO floating-point instructions** — exhaustively verified across **all 65,536 `bfloat16` bit patterns**:

| Kernel | AXIOM-FORGE Pure-Int Discovery | Hardware / FP32 AVX2 Baseline | Baseline (cyc/16) | **AXIOM 0-FP** | Speedup | Exhaustive Proof (All 65,536 `bf16`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`bf16_sqrt(x)`** | 3-LUT `vpshufb` + `vpmullw` (0 FP!) | Hardware `vsqrtps` (2×8-wide) | 9.57 cyc | **3.69 cyc** *(0.23/el)* | **2.59×** | **100.00% `0-ULP` IEEE-754 RNE** (0/32,512 errs!) |
| **`bf16_rcp(x)`** | 3-LUT `vpshufb` + carry-bit-7 (0 FP!) | Hardware `vrcpps` (2×8-wide) | 7.38 cyc | **3.77 cyc** *(0.24/el)* | **1.96×** | **100.00% `0-ULP` IEEE-754 RNE** (0/64,512 errs!) |
| **`bf16_rsqrt(x)`** | 2-LUT `vpshufb` + `vpmulhrsw` (0 FP!) | Hardware `vrsqrtps` (2×8-wide) | 7.32 cyc | **3.14 cyc** *(0.20/el)* | **2.33×** | **100.00% `≤1-ULP`** (92.19% `0-ULP`) |
| **`bf16_exp(x)`** | Scale-Fused $\log_2 e$ Q7.8 + `vpshufb` (0 FP!) | FMA3 degree-4 `expf` (2×8-wide) | 18.72 cyc | **9.58 cyc** *(0.60/el)* | **1.95×** | **100.00% `≤1-ULP`** (96.71% `0-ULP` + clamps) |
| **`bf16_exp2(x)`** | Exact $2^k$ Q7.8 + `vpshufb` (0 FP!) | FMA3 degree-4 `exp2f` (2×8-wide) | 17.39 cyc | **9.46 cyc** *(0.59/el)* | **1.84×** | **100.00% `≤1-ULP`** (98.42% `0-ULP` + clamps) |
| **`bf16_log2_q88(x)`** | 3-LUT `vpshufb` Q8.8 log (0 FP!) | — | — | **~3.8 cyc** *(0.24/el)* | — | **100.00% `0-LSB` exact** (0/32,512 errs!) |
| **`bf16_pow(x, α)` / `cbrt`** | `exp2(vpmulhrsw(log2_q88(x), α))` (0 FP!) | FMA3 `exp2f(α·log2f)` (2×8-wide) | 32.43 cyc | **9.36 cyc** *(0.59/el)* | **3.46×** | **100.00% `≤1-ULP`** (`cbrt`, `rcbrt`, sRGB, $x^{3/4}$) |
| **`bf16_sigmoid(x)`** | Log-Sigmoid $-z\mathbb{I}[x<0]-\log_2(1+2^{-z})$ (0 FP, 0 div!) | FMA3 `expf` + `vrcpps` (2×8-wide) | 22.47 cyc | **15.03 cyc** *(0.94/el)* | **1.50×** | **98.06% `0-ULP`**, **99.99%+ `≤1-ULP`** (49,711 inputs) |
| **`bf16_silu(x)`** | Log-Domain $\text{sign}(x)\cdot 2^{\log_2\|x\|+\log_2\sigma(x)}$ (0 FP, 0 mul!) | FMA3 `x * vrcpps(1+expf(-x))` | 23.28 cyc | **20.50 cyc** *(1.28/el)* | **1.14×** | **99.99%+ `≤1-ULP`** (49,193 inputs) |

> **Notable result:** `bf16_sqrt_0ulp` beats dedicated hardware `vsqrtps` by **2.59×** while matching `sqrt(double)` rounded to `bfloat16` on all 32,512 positive normal inputs with zero FP instructions. `bf16_rcp_0ulp` runs **1.96× faster** than unpack + `vrcpps` + pack while achieving exact `0-ULP` rounding across all 64,512 signed normals (`vrcpps` itself is an ~12-bit hardware approximation by design, typically requiring an extra Newton-Raphson step when full FP32 accuracy is needed).

### 6. The `0x70` Saturating-Window `vpshufb` Theorem & 32-Wide 100.000% `0-ULP` OCP FP8 (`E4M3`) Engine (Zero FP, Zero Memory LUT!)

On modern CPUs, the fastest conventional way to evaluate any nonlinear function $f(x)$ on 8-bit OCP FP8 (`E4M3`, used in Llama-4 / DeepSeek-V3 / Blackwell / H100 inference) is either FP32 unpack+math or a **hot L1-cache 256-byte scalar lookup table** (`out[i] = LUT[in[i]]`), which hits the 2-load/cycle memory wall (~33–40 cycles per 32 bytes).

We discovered and formally Z3-proved (`UNSAT` over all $2^{16}$ `(u, a)` in `0.016s`) the **`0x70` Saturating-Window `vpshufb` Theorem**:

$$\texttt{vpshufb}(T,\ \texttt{vpaddusb}(\texttt{vpsubb}(u, a),\ \texttt{0x70})) = \begin{cases} T[u - a] & \text{if } (u - a) \bmod 256 \in [0, 15], \\ \texttt{0x00} & \text{otherwise.} \end{cases}$$

Unsigned byte saturation at `0xFF` (`vpaddusb` with `0x70`) sets bit 7 of the index byte **if and only if** $(u - a) \bmod 256 \ge 16$, which hardware `vpshufb` automatically zeroes — giving a **3-instruction, zero-compare, zero-mask, zero-memory** 32-wide windowed lookup whose disjoint windows simply `vpor` together. Combined with 1-`vpshufb` exponent algebra for `sqrt`/`rsqrt`/`rcp` and a 1-instruction `vpblendvb(x, 0x80, x)` boundary default for `GELU`/`SiLU`, `exp_fp8_e4m3_proof.py` and `bench_fp8_e4m3.c` prove and benchmark **8 complete 32-wide 100.000% `0-ULP` OCP FP8 (`E4M3`) kernels** that crush even a hot L1-cache 256-byte LUT by **3.5×–21.9×**:

| Kernel | AXIOM-FORGE Pure-Int Discovery (0 FP, 0 Mem!) | Hot L1-Cache 256B LUT | **AXIOM 0-FP / 0-MEM** | Speedup vs L1 LUT | Exhaustive Proof (All 256 `E4M3`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`fp8_e4m3_rsqrt(x)`** | 6 ops / 32 elems (1 `vpshufb`!) | 40.56 cyc/32 | **1.85 cyc/32** *(0.058/el)* | **21.97×** | **100.00% `0-ULP`** (119/119 pos norm) |
| **`fp8_e4m3_sqrt(x)`** | 6 ops / 32 elems (1 `vpshufb`!) | 40.56 cyc/32 | **1.94 cyc/32** *(0.061/el)* | **20.90×** | **100.00% `0-ULP`** (119/119 pos norm) |
| **`fp8_e4m3_rcp(x)`** | 6 ops / 32 elems (1 `vpshufb`!) | 40.56 cyc/32 | **2.11 cyc/32** *(0.066/el)* | **19.24×** | **100.00% `0-ULP`** (192/192 signed norm) |
| **`fp8_e4m3_tanh(x)`** | 2× `0x70`-windows / 32 elems | 40.56 cyc/32 | **3.89 cyc/32** *(0.122/el)* | **10.42×** | **100.00% `0-ULP`** (ALL 254 non-NaN!) |
| **`fp8_e4m3_sigmoid(x)`** | 7× `0x70`-windows / 32 elems | 40.56 cyc/32 | **9.61 cyc/32** *(0.300/el)* | **4.22×** | **100.00% `0-ULP`** (ALL 254 non-NaN!) |
| **`fp8_e4m3_gelu(x)`** | 9× `0x70`-windows (**TRUE `erf`-GELU!**) | 40.56 cyc/32 | **10.23 cyc/32** *(0.320/el)* | **3.96×** | **100.00% `0-ULP`** (ALL 254 non-NaN!) |
| **`fp8_e4m3_exp(x)`** | 8× `0x70`-windows / 32 elems | 40.56 cyc/32 | **11.33 cyc/32** *(0.354/el)* | **3.58×** | **100.00% `0-ULP`** (ALL 254 non-NaN!) |
| **`fp8_e4m3_silu(x)`** | 10× `0x70`-windows / 32 elems | 40.56 cyc/32 | **11.47 cyc/32** *(0.359/el)* | **3.54×** | **100.00% `0-ULP`** (ALL 254 non-NaN!) |

> **Why this is profound:** Even when an entire 256-byte lookup table is **100% resident in L1 cache**, scalar/gather memory loads top out at 2 bytes/cycle (`~16–40 cycles` per 32 elements). By compressing the nonlinear region into chained `0x70` in-register `vpshufb` windows, AVX2 evaluates **16+ exact `0-ULP` FP8 transcendentals per clock cycle** with zero FP instructions, zero memory tables, and 100% constant-time execution.

### 7. Zero-FP Universal AI Format Bridge (`FP8 E4M3`, `FP8 E5M2`, Blackwell `MXFP4 E2M1` $\leftrightarrow$ `bfloat16`) & Native 32-Wide FP8 Multiply/Divide (Zero FP, Zero Memory LUT!)

Frontier LLM weights and activations (DeepSeek-V3/R1, Llama-4, Blackwell NVFP4 / OCP MXFP4) live in `FP8 E4M3`, `FP8 E5M2`, and 4-bit `MXFP4 (E2M1)`, yet AVX2 CPUs have **zero hardware instructions** for FP8/MXFP4 conversion or arithmetic. `exp_fp8_mxfp4_bridge_proof.py` and `bench_fp8_mxfp4_bridge.c` introduce two general algebraic theorems:

1. **Unified `vpshufb` Power-of-2 Subnormal RNE Conversion (`M1–M6`):** Normal `bfloat16 -> {E4M3, E5M2, E2M1}` uses a single shifted integer RNE add, while ALL subnormals collapse to $q = (128 + m) \cdot 2^{e - e_{\min}}$ via ONE `0x70`-windowed `vpshufb` + `vpmullw` — achieving **100.00% `0-ULP` IEEE-754 RNE across ALL 65,536 `bfloat16` inputs** (including every subnormal tie-to-even boundary) with zero FP ops and zero memory tables.
2. **8-Bit Non-Overflow `vpsubusb`/`vpminub` Native FP8 Mul & Div (`M0, M7–M10`):** Z3 (`UNSAT`, `0.061s`) proves that `(a & emask) + (b & emask) + delta <= 254` (`E4M3`) and `<= 246` (`E5M2`) **never overflows `uint8_t`**, so 32-wide native `FP8 × FP8` and `FP8 / FP8` execute entirely in 8-bit integer registers — **1 `vpshufb` for `E5M2`** and **4× `0x70`-windows for `E4M3`** — beating hardware AVX2 FP32 `vmulps`/`vdivps` by **9.0×–18.7×** (even when the FP32 baseline uses AXIOM's own 4×-faster dequant/quant!):

| Kernel | AXIOM-FORGE Pure-Int Discovery (0 FP, 0 Mem!) | Strongest Baseline | **AXIOM 0-FP / 0-MEM** | Speedup | Exhaustive Proof (`0-ULP`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`fp8_e5m2_div(a, b)`** | **1 `vpshufb`**, 8-bit `vpsubusb`/`vpminub` (0 FP!) | AVX2 FP32 `vdivps` (4×8-wide) | **4.18 cyc/32** *(0.131/div)* | **18.71×** | ALL 54,840 norm/ovf/0 pairs |
| **`fp8_e5m2_mul(a, b)`** | **1 `vpshufb`**, 8-bit `vpsubusb`/`vpminub` (0 FP!) | AVX2 FP32 `vmulps` (4×8-wide) | **4.04 cyc/32** *(0.126/mul)* | **17.18×** | ALL 55,176 norm/ovf/0 pairs |
| **`mxfp4_e2m1_to_bf16`** | 64 weights/pass, 2× `vpshufb` (Blackwell NVFP4!) | Hot L1-cache 32B LUT | **2.50 cyc/32** *(0.078/wt)* | **15.82×** | ALL 16 `E2M1` (0 errs) |
| **`fp8_e4m3_div(a, b)`** | 4× `0x70`-win, 8-bit `vpsubusb`/`vpminub` (0 FP!) | AVX2 FP32 `vdivps` (4×8-wide) | **7.76 cyc/32** *(0.243/div)* | **9.61×** | ALL 49,668 norm/ovf/0 pairs |
| **`fp8_e4m3_mul(a, b)`** | 4× `0x70`-win, 8-bit `vpsubusb`/`vpminub` (0 FP!) | AVX2 FP32 `vmulps` (4×8-wide) | **7.74 cyc/32** *(0.242/mul)* | **9.01×** | ALL 52,548 norm/ovf/0 pairs |
| **`bf16_to_fp8_e4m3`** | Power-of-2 subnormal RNE (0 FP, 0 mem!) | 32KB L1 LUT | **15.38 cyc/32** *(0.481/el)* | **4.38×** | ALL 65,536 `bf16` (0 errs!) |
| **`fp8_e4m3_to_bf16`** | `(ax<<4)+0x3C00` + `vpshufb` subnormals | Hot L1-cache 512B LUT | **8.62 cyc/32** *(0.269/el)* | **4.22×** | ALL 256 `E4M3` (0 errs!) |
| **`bf16_to_fp8_e5m2`** | Power-of-2 subnormal RNE (0 FP, 0 mem!) | 32KB L1 LUT | **16.13 cyc/32** *(0.504/el)* | **4.17×** | ALL 65,536 `bf16` (0 errs!) |
| **`fp8_e5m2_to_bf16`** | `(ax<<5)+0x3800` + `vpshufb` subnormals | Hot L1-cache 512B LUT | **8.86 cyc/32** *(0.277/el)* | **4.10×** | ALL 256 `E5M2` (0 errs!) |
| **`bf16_to_mxfp4_e2m1`** | Power-of-2 RNE + 1-op `vpmaddubsw` nibble pack | 32KB L1 LUT | **19.94 cyc/32** *(0.623/el)* | **3.38×** | ALL 65,536 `bf16` (0 errs!) |

### 8. The `0xA0`-Zero `vpminub(s, s-15)` $\mathbb{F}_{2^4}$ Log-Domain Theorem, Constant-Time `GF(2^8)` / `AES` / `SM4` & Universal `0x70` Compiler

In cryptography and erasure coding (AES, SM4, Reed-Solomon, Binius), byte-level table lookups (`SBOX[x]`, `EXP[LOG[a]+LOG[b]]`) both hit the L1 memory wall AND leak secret keys via cache-timing side channels. We discovered and Z3-proved (`UNSAT` in `0.023s`) the **`0xA0`-Zero `vpminub(s, s-15)` $\mathbb{F}_{2^4}$ Log-Domain Theorem**:

Setting `LOG4[0] = 0xA0` and `LOG4[g^k] = k` (`0..14`) in $\mathbb{F}_{2^4} = \mathbb{F}_2[w]/(w^4+w+1)$:
$$s = \texttt{vpaddusb}(\texttt{LOG4}[u], \texttt{LOG4}[v]), \qquad \text{idx} = \texttt{vpminub}(s,\ \texttt{vpsubb}(s, 15))$$
produces `(log u + log v) mod 15` when $u, v \neq 0$, and **automatically sets bit 7 (`>= 0x91`) whenever $u = 0$ or $v = 0$** — so `vpshufb(EXP4, idx)` computes **32 constant-time $\mathbb{F}_{2^4}$ multiplications in 6 instructions with zero zero-checks and zero branches**. Fusing the composite tower isomorphism $\mathbb{F}_{2^8} \cong \mathbb{F}_{2^4}[y]/(y^2 + y + 8)$ directly into the final `vpshufb` tables yields **9-`vpshufb` constant-time `GF(2^8)` inversion / `AES` / `SM4` S-boxes** and **13-`vpshufb` variable×variable `GF(2^8)` multiply** ([exp_gf256_aes_proof.py](exp_gf256_aes_proof.py), [bench_gf256_aes.c](bench_gf256_aes.c)):

| Kernel | AXIOM-FORGE Constant-Time Discovery (0 Mem!) | Baseline | **AXIOM CT / 0-MEM** | Speedup | Exhaustive Proof |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`gf256_mul(a, b)`** | **13-`vpshufb`** Fused Karatsuba-Log (var × var) | Hot L1 `EXP[LOG]` / AVX2-Peasant | **11.33 cyc/32** *(0.354/B)* | **8.54× / 1.24×** | ALL 65,536 pairs |
| **`gf256_div(a, b)`** | **18-`vpshufb`** Fused Tower-Log (var ÷ var) | Hot L1 `EXP[LOG]` | **17.98 cyc/32** *(0.562/B)* | **5.38×** | ALL 65,536 pairs |
| **`gf256_inv(x)`** | **9-`vpshufb`** 27-op Fused Tower Inv | Hot L1-cache 256B LUT | **9.04 cyc/32** *(0.283/B)* | **3.75×** | ALL 256 inputs |
| **`aes_inv_sbox(x)`** | **9-`vpshufb`** 28-op (0 `AES-NI`, 0 `GFNI`!) | Hot L1-cache 256B LUT | **9.06 cyc/32** *(0.283/B)* | **3.75×** | ALL 256 inputs |
| **`aes_sbox(x)`** | **9-`vpshufb`** 28-op (0 `AES-NI`, 0 `GFNI`!) | Hot L1-cache 256B LUT | **9.35 cyc/32** *(0.292/B)* | **3.63×** | ALL 256 inputs |
| **`sm4_sbox(x)`** | **9-`vpshufb`** 28-op (GM/T 0002-2012 SM4) | Hot L1-cache 256B LUT | **9.48 cyc/32** *(0.296/B)* | **3.58×** | ALL 256 inputs |
| **`any_random_lut256`** | **16× `0x70`-windows** (ZERO algebraic structure!) | Hot L1-cache 256B LUT | **20.43 cyc/32** *(0.638/B)* | **1.66×** | ALL 256 inputs |

* **Automated Compiler (`forge_lut.py`):** Compiles *any* arbitrary 8-bit function $f:\{0..255\}\to\{0..255\}$ into minimal constant-time `0x70`-window AVX2 code by auto-detecting sign-magnitude and two's-complement (`vpabsb`/`vpsignb`) symmetries + optimal interval covers (e.g. `posit8_tanh` → **6 windows**, `int8_tanh_q5` → **8 windows**, `int8_gelu_q5` → **10 windows**, all 0 errors over 256 inputs).

### 9. Zero-FP Pure-Integer 16-Wide Trigonometric & Geometric Engine (`sin16`, `sincos16`, `log2_add_exp`, `bf16_hypot`, `bf16_atan2`)

Standard DSP, robotics, SDR/FFT, Viterbi/Attention, and RoPE pipelines rely on FP32 Cody-Waite range reduction, `vdivps`, and `vsqrtps`. By decomposing $\sin(\frac{\pi}{2}u) = u + u\cdot Q(u^2)$ and $\cos(\frac{\pi}{2}u) = (1 - u^2) + u^2\cdot R(u^2)$ (so every coefficient fits natively in `Q0.15` without final doubling and `cos` reuses `z^2` and the quadrant fold `mask`!), pairing 16-bit integer `vpmulhrsw` with `0x70`-windowed `vpshufb` power-of-2 scaling and our `0-ULP` `bf16_sqrt` / `bf16_rcp`, `exp_trig_geom_proof.py` and `bench_trig_geom.c` prove and benchmark **5 complete 16-wide Zero-FP Trigonometric & Geometric kernels** that sweep FMA3 FP32 across the board:

| Kernel | AXIOM-FORGE Pure-Int Discovery (0 FP, 0 `vdivps`, 0 `vsqrtps`!) | AVX2 FMA3 FP32 Baseline | **AXIOM 0-FP** | Speedup | Exhaustive Proof |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`log2_add_exp_q88`** | 2× `vpshufb` + 1 `vpmullw` (`max + log2(1+2^-d)`) | FMA3 `exp2f + log2f` (2×8-wide) | **4.72 cyc/16** *(0.295/el)* | **8.05×** | ALL 4,096 deltas (`<=1 LSB`, 81.1% 0-LSB) |
| **`sin16_q15(theta)`** | 14 ops: `u + vpaddsw(u, vpmulhrsw(u, Q(u^2)))` | FMA3 Cody-Waite `sinf` | **4.52 cyc/16** *(0.283/el)* | **3.67×** | ALL 65,536 angles (`<=2 LSB` / 32,767!) |
| **`sincos16_q15(theta)`** | Shared-`z^2` & shared-`mask` `(sin, cos)` pair | FMA3 Cody-Waite `sincosf` | **10.08 cyc/16** *(0.630/pr)* | **2.90×** | ALL 65,536 angles (`<=2 LSB` both!) |
| **`bf16_hypot(x, y)`** | Factor-out-$e_M$ + auto-carry + `0-ULP` `sqrt` (**$10^{38}$ safe!**) | Overflow-safe FMA3 `hypot` | **17.41 cyc/16** *(1.088/el)* | **1.17×** | ALL 139,328 pairs (**100% `<=1 ULP`**, 92.3% 0-ULP) |
| **`bf16_atan2_q15(y, x)`** | Mantissa-`rcp` + 4-term `atan(r)` + 5-op 8-octant fold | FMA3 `vdivps` + `atan2f` | **21.57 cyc/16** *(1.348/el)* | **1.12×** | ALL 16 octant exp diffs (`<=0.185°`) |

### 10. The Zero-FP Transformer Nonlinearity Engine (`0.000%` Floating-Point Instructions Across a Full Llama-3-8B Block!)

Modern AI hardware and inference engines assume that while GEMMs can be quantized (`INT8` / `BitNet b1.58` / `FP8`), every non-GEMM Transformer layer — **Attention `Softmax`**, **`RoPE`**, **`RMSNorm`**, and **`SwiGLU`** — must promote to IEEE-754 FP32 and execute on floating-point units. [exp_zero_fp_transformer_proof.py](exp_zero_fp_transformer_proof.py) and [bench_zero_fp_transformer.c](bench_zero_fp_transformer.c) prove and benchmark **ALL FOUR non-GEMM layers of a Llama-3-8B Transformer block (`d=4096`, `seq=1024`, `ffn=14336`, 32 heads)** using **0 floating-point instructions** (`objdump -d` audited: **0 FP instructions** across all 4 kernels!), matching IEEE-754 `double` to **5–6 nines (`cos >= 0.9999956`)** while beating hand-vectorized AVX2 FMA3 FP32 on every single layer:

| Llama-3-8B Layer | AXIOM-FORGE Pure-Int Algorithm (**0 FP!**) | AVX2 FMA3 FP32 | **AXIOM 0-FP** | Speedup | Cosine Sim vs IEEE-754 `double` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`RMSNorm` (`d=4096`)** | Blocked `vpmaddwd(x,x)` + `isqrt64` + `vpmulhrsw` | 2,752.9 cyc | **722.6 cyc** *(0.176/el)* | **3.81×** | **`0.9999968`** |
| **`RoPE` (`d=4096`)** | Free 16b mod-$2\pi$ + Shared-$z^2$ `sincos16` + `vpmulhrsw` | 2,760.7 cyc | **1,785.2 cyc** *(0.872/pr)* | **1.55×** | **`0.9999996`** |
| **`SwiGLU` (`n=14336`)** | 16-seg Quadratic `vpshufb` + `vpmulhrsw` sigmoid | 13,499.9 cyc | **9,026.9 cyc** *(0.630/el)* | **1.50×** | **`0.9999996`** |
| **`Softmax` (`N=1024`)** | Q4.12 Estrin `2^-t` + dynamic 16b rounded norm | 1,033.1 cyc | **775.0 cyc** *(0.757/el)* | **1.33×** | **`0.9999956`** *(max err `1.5e-5`!)* |
| **FULL LLAMA-3 BLOCK\*** | **32× Softmax + 2× RoPE + 2× RMSNorm + 1× SwiGLU** | **57,586.5 cyc** | **38,843.9 cyc** | **1.48×** | **`0.000%` FP (`objdump` verified!)** |

> **Why this moves the needle:** Paired with our **72.53 B MACs/s Zero-FP BitNet b1.58 GEMV** (Section 2), this proves that an **entire modern LLM forward pass — GEMMs + Softmax + RoPE + RMSNorm + SwiGLU — can execute from input token to output logit with ZERO floating-point silicon**, achieving 5–6 nines fidelity to IEEE-754 `double` and beating FP32 FMA3 on existing integer SIMD hardware.

### 11. End-to-End 100% Zero-FP BitNet-b1.58 Transformer Token Forward Pass (`0` FP Instructions Across the Entire Block!)

[bench_zero_fp_llm_e2e.c](bench_zero_fp_llm_e2e.c) wires **7 Base-3 5-weights/byte BitNet GEMVs (`Wq, Wk, Wv, Wo, Wgate, Wup, Wdown`) + 2× Zero-FP `RMSNorm` + 2× Zero-FP `RoPE` + 10-Head Zero-FP Attention (`QK^T` + Estrin `Softmax` + `PV`) + Zero-FP `SwiGLU` + 2× Residuals** into a single complete Transformer token decode step (`d=640`, `ffn=1600`, `10 heads`, `seq=256`):

| Metric | AVX2 FMA3 FP32 Reference Block | **AXIOM 100% Zero-FP Block** | Gain / Verification |
| :--- | :---: | :---: | :--- |
| **Weight Footprint (7 projections)** | 18.84 MB | **0.94 MB** *(Base-3 5-pack)* | **20.0× smaller!** |
| **End-to-End Wall-Clock (1 core Zen 3)** | 1,472,300 cyc/block | **750,392 cyc/block** | **1.96× faster end-to-end!** |
| **Output Cosine Similarity vs FP32** | 1.000000 | **`0.999905`** | **4-nines end-to-end fidelity!** |
| **Floating-Point Instructions (`objdump -d`)** | 100% FP32 FMA3 | **`0` FP instructions** | **0.000% FP across entire block!** |

### 12. 4-Wide AVX2 `TwoProd-FMA` 50-Bit Homomorphic Encryption (`CKKS` / `BFV`) Modular Arithmetic & 16,384-Point NTT (Zero AVX-512 IFMA!)

On every AVX2 CPU lacking AVX-512 IFMA (AMD Zen 1/2/3 and Intel 12th/13th/14th/Core-Ultra Alder/Raptor/Arrow Lake desktop CPUs), Homomorphic Encryption libraries (Microsoft SEAL, OpenFHE, Intel HEXL) fall back to **1-wide scalar `uint128` (`mulq`)** for 50-bit RNS NTT primes ($q < 2^{50}$). Using Z3 (`UNSAT` in `0.068s`, [exp_he_twoprod_proof.py](exp_he_twoprod_proof.py)), we formally proved two theorems:
1. **TwoProd-FMA Strict `(-q, +q)` Single-Fix Theorem (`H1`):** For **all** $q < 2^{50}$ and **all** $a, b \in [0, q-1]$, IEEE-754 `TwoProd` (`hi = a*b`, `lo = fma(a,b,-hi)`) + parallel-twiddle quotient `k = round(a * (w/q))` guarantees `r = (hi - kq_hi) + (lo - kq_lo)` has **zero rounding loss** and lies strictly in `(-q, +q)` — requiring **only ONE conditional `+q` fix**.
2. **AVX2 Magic-Bit `uint64 <-> double` Theorem (`H2`, `UNSAT` over all $2^{52}$ ints):** `vpor(a, 0x4330...) - 2^52` converts 4× 52-bit integers to/from `double` in 2 instructions without AVX-512 `vcvtqq2pd`.

Benchmarking [bench_he_ntt_avx2.c](bench_he_ntt_avx2.c) on a real 50-bit Microsoft SEAL / OpenFHE CKKS NTT prime ($q = 1125899903827969 \equiv 1 \pmod{2^{17}}$) on Zen 3 (`RDTSCP`, **0 mismatches** across 1,000,000 adversarial mulmods & all 16,384 NTT outputs):

| Kernel (50-Bit CKKS/BFV, $q < 2^{50}$) | Scalar `uint128` Baseline | **AXIOM 4-Wide AVX2 `TwoProd-FMA`** | Speedup | Proof (`UNSAT`) |
| :--- | :---: | :---: | :---: | :---: |
| **Batched 50-bit MulMod (`f64` domain)** | 7.47 cyc/el *(Barrett)* | **1.29 cyc/el** | **5.79×** | ALL $q < 2^{50}$ (`0.068s`) |
| **Batched 50-bit MulMod (`u64` I/O)** | 7.47 cyc/el *(Barrett)* | **1.95 cyc/el** | **3.83×** | ALL $q < 2^{50}$ (`0.068s`) |
| **Full 16,384-Pt CKKS/BFV NTT (`u64` I/O)** | 3,224,648 cyc *(Shoup)* | **707,847 cyc** | **4.56×** | **0 / 16,384 diffs!** |

### 13. Software AVX-512 IFMA (`vpmadd52` on Plain AVX2+FMA3) & 4-Wide `Curve25519` / RFC 7748 `X25519`

AMD Zen 1/2/3 and Intel 12th/13th/14th/Core-Ultra desktop CPUs **lack AVX-512 IFMA (`vpmadd52luq`/`huq`)**, forcing 255-bit elliptic-curve cryptography (`Curve25519` / `Ed25519` / `X25519`) into either 1-wide scalar `uint128` (`mulq`) or 100-multiply 25.5-bit AVX2 limbs. Using Z3 (`UNSAT`, [exp_sw_ifma_curve25519_proof.py](exp_sw_ifma_curve25519_proof.py)), we formally proved the **Fixed-Exponent IEEE-754 FMA Software `vpmadd52` Theorem**:

- Setting $B_{\text{HI}} = 2^{103}$ (`0x4660...`, fixed ULP $= 2^{51}$) and $B_{\text{LO}} = 3\cdot 2^{51}$ (`0x4338...`, fixed ULP $= 1$), **6 plain AVX2+FMA3 instructions** emulate a **4-wide exact $51\times 51 \to 102$-bit integer MAC** (`h = fma(a, b, B_HI); lo = fma(a, b, -(h - B_HI))`) for all limbs up to $1.41 \cdot 2^{51}$ with **zero rounding loss** (`S1`, `0.064s UNSAT`).
- Raw `vpaddq` sums of the IEEE-754 bit patterns cancel all biases + fold $+128p$ in a **single constant per limb** (`S2`, `0.002s UNSAT`), guaranteeing strictly non-negative limbs so plain AVX2 unsigned `vpsrlq(..., 51)` works without AVX-512 `vpsraq`!
- Applied to 5-limb radix-$2^{51}$ `Curve25519` (**25** software-IFMA calls for 4 multiplies, **15** for 4 squarings — **4× fewer** limb products than 25.5-bit AVX2!), [bench_sw_ifma_curve25519.c](bench_sw_ifma_curve25519.c) verifies **40,000 adversarial muls/squares (`0 errs`)** + **all 4 parallel RFC 7748 Section 6.1 X25519 Diffie-Hellman test vectors (`0 errs`)** and beats hand-tuned 64-bit `uint128` (`mulq`) `Curve25519` on Zen 3:

| Kernel (`Curve25519`, $p = 2^{255}-19$) | Scalar 64b `uint128` (`mulq`) | **AXIOM 4-Wide SW-IFMA (Plain AVX2!)** | Speedup | Proof (`UNSAT` + RFC 7748) |
| :--- | :---: | :---: | :---: | :---: |
| **`fe25519_sq` (255-bit squaring)** | 43.71 cyc/sq | **19.86 cyc/sq** *(15 SW-IFMA / 4)* | **2.20×** | Z3 `UNSAT` + RFC 7748 |
| **`fe25519_mul` (255-bit multiply)** | 64.69 cyc/mul | **35.87 cyc/mul** *(25 SW-IFMA / 4)* | **1.80×** | Z3 `UNSAT` + RFC 7748 |

### 14. `forge_avx2` Zero-Constant 64-Bit Unsigned Alien Theorems & 3-`vpmuludq` Karatsuba `Mersenne-61` ($p = 2^{61}-1$)

Unleashing our native 256-bit SIMD CEGIS superoptimizer (`forge_avx2`, 5.8M programs/sec) with zero constant registers allowed (`VCONST` disabled!) synthesized **two brand-new zero-constant mathematical identities** for unsigned 64-bit arithmetic on signed-only SIMD hardware (AVX2, SSE4.2, NEON, WASM SIMD), both formally proven `UNSAT` in Z3 ([exp_mersenne61_forge_proof.py](exp_mersenne61_forge_proof.py), `0.420s` total):

1. **Universal Zero-Constant Unsigned Comparison Theorem** (4 ops, **0 constants**, holds for $W \in \{8, 16, 32, 64\}$ — eliminates the `0x8000000000000000` sign-bias register!):
   $$(a <_u b) \;\equiv\; \Big((a \oplus b) \oplus (a >_s b)\Big) \;>_s\; (a >_s b)$$
2. **Zero-Constant Unsigned Carry-Out & Saturating-Add Theorem** (5 ops carry-out / 6 ops `u64_sat_add`, **0 sign-bias constants**, proven over all $2^{128}$ pairs!):
   $$\text{carry\_out}(a + b) \;\equiv\; \Big(0 \;>_s\; \text{blend}_8\big(a \mathbin{|} b,\; a \mathbin{\&} b,\; a + b\big)\Big)$$
3. **3-`vpmuludq` Overflow-Free 4-Wide Karatsuba `Mersenne-61` ($p = 2^{61}-1$)**: Splitting $a = a_0 + 2^{31} a_1$, $b = b_0 + 2^{31} b_1$ yields $a_0 + a_1 < 3\cdot 2^{30} < 2^{32}$ and $(a_0+a_1)(b_0+b_1) < 9\cdot 2^{60} < 2^{64}$ with **zero overflow**, folding $S = p_0 + 2p_2 + ((m \mathbin{\&} (2^{30}-1))\ll 31) + (m \gg 30) < 2^{63}$ (and $S + m_{\text{word}} < 2^{64}$ for fused rolling hashes!) into `forge_avx2`'s 6-op canonical `m61_reduce64` (`0.088s UNSAT` over all $2^{64}$ inputs!). Verified across 5,000,000+ ops on Zen 3 ([bench_mersenne61_avx2.c](bench_mersenne61_avx2.c)):

| Kernel (`Mersenne-61`, $p = 2^{61}-1$) | Scalar 64b `uint128` | **AXIOM 4/8-Wide AVX2** | Speedup | Proof (`UNSAT`) |
| :--- | :---: | :---: | :---: | :---: |
| **Carter-Wegman Universal PolyHash (8-way)** | 10.21 cyc/word | **2.36 cyc/word** *(0.295 cpb!)* | **4.32×** | ALL $2^{122}$ (`0.046s`) |
| **`M61` Squaring (3-mul zero-sub)** | 3.71 cyc/el | **1.24 cyc/el** | **2.99×** | ALL $2^{61}$ (`0.024s`) |
| **`M61` $\mathbb{F}_{p^2}$ 122-Bit Extension Mul** | 16.25 cyc/el | **5.90 cyc/el** *(9 muls / 4)* | **2.75×** | ALL $2^{244}$ (`0.046s`) |
| **`M61` Field Mul (3-mul Karatsuba / 4-mul)** | 4.26 cyc/el | **1.89 / 1.60 cyc/el** | **2.25× / 2.66×** | ALL $2^{122}$ (`0.046s`) |

### 15. Parallel-FMA + Parallel-Carry 3-Limb Software-IFMA (`SW_MADD44`) `Poly1305` ($p = 2^{130}-5$, RFC 8439)

Standard AVX2 `Poly1305` (OpenSSL/BoringSSL/Floodyberry) splits 130 bits into **5 limbs of 26 bits** requiring **25 `vpmuludq` multiplications** per 4 blocks. Using our Fixed-Exponent IEEE-754 FMA theorem with **$B_{\text{HI}} = 3 \cdot 2^{95}$** (`0x45F8...`, exact constant **ULP $= 2^{44}$** == exact 3-limb `Poly1305` radix!), [exp_poly1305_sw_ifma_proof.py](exp_poly1305_sw_ifma_proof.py) formally proves (`0.019s UNSAT`) **4 theorems including inductive infinite-message loop closure**:

- **64% Fewer Limb Multiplications:** **3 limbs of 44 bits** (`44+44+42`) = **ONLY 9 products** vs OpenSSL's 25 `vpmuludq`!
- **All 9 FMAs 100% Parallel + Raw 64-Bit Modular Mantissa Sum:** `bits(t0) + bits(t1) + bits(t2) - 3*bits(B_HI)` extracts the exact 44-bit-shifted carry sum $q_0 + q_1 + q_2$ with **zero shifts** (`0.0009s UNSAT`), followed by **parallel carry-free 3-limb normalization** proven inductively closed (`l0,l1 < 2^45, l2 < 2^43` forever for infinite all-`0xFF` streams, `0.0076s UNSAT`).
- Verified **100% bit-exact** against official **RFC 8439 Section 2.5.2** + 12 message sizes (`64 B`–`64 KB`) + adversarial all-`0xFF` ([bench_poly1305_sw_ifma.c](bench_poly1305_sw_ifma.c)), beating **BOTH** scalar 64-bit `uint128` (`3.21×`) **AND** OpenSSL-grade 5-limb 25-`vpmuludq` AVX2 (`1.18×–1.23×` faster!) on Zen 3 (`RDTSCP`):

| Message Size (`Poly1305`, RFC 8439) | Scalar 64b `uint128` | OpenSSL-style 5-Limb 25-`vpmuludq` C/AVX2 | **AXIOM 3-Limb 9-Mul `SW_MADD44`** | Speedup (vs `u128` / vs 5-Limb) |
| :--- | :---: | :---: | :---: | :---: |
| **1,024 B** *(4-way)* | 1.649 cpb | 0.848 cpb | **0.717 cpb** | **2.30×** / **1.18×** |
| **4,096 B** *(8-way)* | 1.654 cpb | 0.684 cpb | **0.579 cpb** | **2.86×** / **1.18×** |
| **16,384 B** *(8-way)* | 1.733 cpb | 0.634 cpb | **0.539 cpb** | **3.21×** / **1.17×** |
| **65,536 B** *(8-way)* | 1.603 cpb | 0.633 cpb | **0.516 cpb** | **3.10×** / **1.23×** |

### 16. Full 52×52→104-Bit Software AVX-512 IFMA (`SW_MADD52`) for Bitcoin/Ethereum `secp256k1` & ZK-SNARK `BN254`

Upgrading Software-IFMA from 51 bits to **full 52×52→104-bit exact integer MACs** (`B_HI = 2^{104}`, `ULP = 2^{52}`) matches native AVX-512 `vpmadd52luq`/`huq` bit-for-bit on plain AVX2+FMA3! [exp_sw_ifma52_secp256k1_bn254_proof.py](exp_sw_ifma52_secp256k1_bn254_proof.py) formally proves (`0.082s UNSAT`) all 5 theorems:

- **Closed-Interval Boundary Bit-Extraction (`0.015s UNSAT`):** `bits(e + 3*2^51) - bits(3*2^51) == e` holds over the entire closed interval $[-2^{51}, +2^{51}]$ — **even at the exact boundary $e = +2^{51}$** where $3\cdot 2^{51} + 2^{51} = 2^{53}$ crosses into the next IEEE-754 exponent binade (`0x434`)!
- **`secp256k1` ($p = 2^{256}-2^{32}-977$) Zero-Spill Comba Split-Solinas:** Using $2^{260} \equiv 15632 + 2^{36} \pmod p$, 5×52-bit Comba column-scanning uses only 2 live accumulators (`30` `SW_MADD52` / 4 muls, `20` / 4 squares) and verifies official SEC 2 generator $G$ ($y^2 = x^3 + 7$) + 200,000 adversarial 256-bit tests (`0 errs`).
- **`BN254` ($p < 2^{254}$) Zero-Spill 5-Limb CIOS Montgomery (`R = 2^{260}`):** Proves inductive closure $a, b < 2P \implies T < 2P < 2^{255}$ (`0.010s UNSAT`) and beats 64-bit `uint128` CIOS on plain AVX2 with **zero AVX-512 IFMA** ([bench_sw_ifma52_secp256k1_bn254.c](bench_sw_ifma52_secp256k1_bn254.c), 200,000 tests, `0 errs`):

| Kernel (1,024-Element Batched Throughput, Zen 3) | Scalar 4×64 `uint128` | **AXIOM 4-Wide `SW_MADD52` (Plain AVX2!)** | Speedup | Proof (`UNSAT` + SEC2/EIP-196) |
| :--- | :---: | :---: | :---: | :---: |
| **`secp256k1` `fe_sq` (256-bit squaring)** | 45.08 cyc/sq | **28.24 cyc/sq** *(20 `SW_MADD52` / 4)* | **1.60×** | ALL $2^{104}$ + SEC2 $G$ |
| **`secp256k1` `fe_mul` (256-bit multiply)** | 49.39 cyc/mul | **34.59 cyc/mul** *(30 `SW_MADD52` / 4)* | **1.43×** | ALL $2^{104}$ + SEC2 $G$ |
| **`BN254` `mont_mul` (254-bit CIOS)** | 66.67 cyc/mul | **63.52 cyc/mul** *(55 `SW_MADD52` / 4)* | **1.05×** | ALL $2^{104}$ + CIOS Closure |
| **`BN254` `mont_sq` (254-bit Comba+SOS)** | 70.10 cyc/sq | **69.36 cyc/sq** *(45 `SW_MADD52` / 4)* | **1.01×** | ALL $2^{104}$ + CIOS Closure |

### 17. Frontier B: Flip-Graph Bilinear Tensor-Rank Rediscovery over $\mathbb{F}_2$ (`forge_tensor.c`)

Beyond instruction-level superoptimization, **`forge_tensor.c` autonomously rediscovers known low-rank bilinear multiplication algorithms from scratch (starting from schoolbook with zero human hints)** using a native Kauers–Moosbauer flip-graph + plus-transition + multi-basin beam engine over $\mathbb{F}_2$ ([forge_tensor.c](forge_tensor.c), 4 low-priority CPU threads, **0% GPU**, ~50M flips/sec).

- **Literature status (no new rank records claimed):** None of the 9 $\mathbb{F}_2$ schemes in [tensor_discoveries.json](tensor_discoveries.json) is a new world record — `<2,2,2>=7`, `<2,3,3>=15`, `<3,3,3>=23`, `<2,4,4>=26`, `<3,3,4>=29`, `GF(2^4)=9`, `GF(2^5)=13`, and `GF(2^6)=15` are **from-scratch rediscoveries** of known optimal / published bounds (e.g., Strassen, Hopcroft–Kerr, Laderman, Smirnov / AlphaTensor) in `<1s` on a desktop CPU; **`<3,4,4>` reaches rank `40`** (sub-Strassen vs `42`, though 2 above Smirnov's 2013 published rank `38`).
- **Verification ([exp_bilinear_tensor_proof.py](exp_bilinear_tensor_proof.py)):** Every scheme is verified exact via the bilinear tensor-coefficient identity ($\sum_r u_r[i] v_r[j] w_r[k] = T[i][j][k] \pmod 2$, which is necessary and sufficient over all $2^{d_a+d_b}$ inputs), plus direct symbolic bit-blasted Z3 `BitVec` `UNSAT` on the 6 schemes with $d_a + d_b \le 20$.
- **AVX2 `Mat512` Verification & Benchmark ([bench_bilinear_tensor_avx2.c](bench_bilinear_tensor_avx2.c)):** Executing all 6 matrix-multiplication schemes on AVX2 `512×512`-bit binary block matrices (`Mat512` M4RI Gray-code LUTs with 2×256-bit `vpxor`) verifies 100% bit-exactness and delivers **`1.08×–1.19×` speedups** over schoolbook on Zen 3:

| Rediscovered $\mathbb{F}_2$ Bilinear Problem | Schoolbook $R_0$ | **Found $R$** *(Published Best)* | Search Time | Verification | Zen 3 AVX2 `Mat512` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MatMul <2,2,2>`** *(Strassen 1969)* | 8 | **7** *(7, optimal)* | `0.00s` | Symbolic Z3 `UNSAT` ($2^8$) | **1.08×** *(1.54M → 1.43M cyc)* |
| **`MatMul <2,3,3>`** *(Hopcroft–Kerr 1971)* | 18 | **15** *(15, optimal)* | `0.00s` | Symbolic Z3 `UNSAT` ($2^{15}$) | **1.19×** *(3.50M → 2.94M cyc)* |
| **`MatMul <3,3,3>`** *(Laderman 1976)* | 27 | **23** *(23, optimal over $\mathbb{F}_2$)* | `0.01s` | Symbolic Z3 `UNSAT` ($2^{18}$) | **1.13×** *(5.27M → 4.65M cyc)* |
| **`MatMul <2,4,4>`** *(Hopcroft–Kerr / AlphaTensor)* | 32 | **26** *(26, published best)* | `0.85s` | Exact Bilinear Id ($2^{24}$) | **1.16×** *(6.02M → 5.19M cyc)* |
| **`MatMul <3,3,4>`** *(Smirnov / AlphaTensor)* | 36 | **29** *(29, published best)* | `0.89s` | Exact Bilinear Id ($2^{21}$) | **1.16×** *(7.02M → 6.03M cyc)* |
| **`MatMul <3,4,4>`** *(Sub-Strassen; behind Smirnov 38)* | 48 | **40** *(38, Smirnov 2013)* | `10.01s` | Exact Bilinear Id ($2^{28}$) | **1.13×** *(9.42M → 8.34M cyc)* |
| **`GF(2^4)` `[0x13]`** *(AES tower)* | 16 | **9 ANDs** *(9, optimal)* | `0.00s` | Symbolic Z3 `UNSAT` ($2^8$) | Cryptographic / MPC AND-min |
| **`GF(2^5)` `[0x25]`** | 25 | **13 ANDs** *(13, optimal)* | `0.00s` | Symbolic Z3 `UNSAT` ($2^{10}$) | Cryptographic / MPC AND-min |
| **`GF(2^6)` `[0x43]`** *(Beats Karatsuba `18`)* | 36 | **15 ANDs** *(15, optimal)* | `0.44s` | Symbolic Z3 `UNSAT` ($2^{12}$) | Cryptographic / MPC AND-min |

### 18. Frontier C: Characteristic-0 Signed-Integer ($\mathbb{Z}$, Pure $\{-1,0,+1\}$) Bilinear Search (`forge_tensor_z.c`)

Extending flip-graph search from $\mathbb{F}_2$ to **characteristic-0 signed integers $\mathbb{Z}$ with coefficients strictly in $\{-1, 0, +1\}$** (zero fractions, zero `/2` scaling — exact over **every commutative ring**: $\mathbb{Z}, \mathbb{R}, \mathbb{C}$, IEEE-754 `FP32`/`FP64`, `INT64`, prime fields $\mathbb{F}_p$, and block matrices!) ([forge_tensor_z.c](forge_tensor_z.c), ≤4 low-priority CPU threads, **0% GPU**, ~25–30M signed flips/sec):

- **Literature status & verification ([tensor_z_discoveries.json](tensor_z_discoveries.json), [exp_bilinear_z_proof.py](exp_bilinear_z_proof.py)):** None of the 14 schemes below is claimed as a new mathematical world record. General matmul (`<2,2,2>=7`, `<2,3,3>=15`, `<3,3,3>=23`, `<2,4,4>=26`), `Winograd F(2×2,2×2)=9`, `Quat=8`, `Poly4=9`, `CMM2=21`, and `BiQuat=24` are from-scratch $\{-1,0,+1\}$ rediscoveries of known bounds; **`Zorn Split-Octonions` reaches `R = 22` over pure $\{-1,0,+1\}$ integers** in `0.48s` (improving on classic 28-mul formulas without `/2`, while remaining 1 above the 2026 $\mathbb{Z}[\frac{1}{2}]$ rank-21 bound); and structured symmetric/skew-symmetric block schemes (`Sym3×Sym3=15`, `Sym3×Gen3=18`, `Skew4×Skew4=22`, `Sym4×Sym4=38`) are exact $\{-1,0,+1\}$ schemes found from scratch. All 14 are verified via exact arbitrary-precision bilinear tensor-coefficient identity over $\mathbb{Z}$, plus genuine symbolic Z3 `Int` `UNSAT` checks on the 4 small algebras and Zorn Split-Octonion norm multiplicativity $N(xy)=N(x)N(y)$.
- **Real AVX2+FMA3 Double-Precision (`FP64`) Hardware Benchmarks** ([bench_bilinear_z_avx2.c](bench_bilinear_z_avx2.c), `128×128` IEEE-754 `FP64` blocks, `err = 0.0e+00` on all 7 kernels on Zen 3):

| Characteristic-0 $\mathbb{Z}$ ($\{-1,0,+1\}$) Scheme | Schoolbook $R_0$ | **Found $R$** | Verification | Zen 3 AVX2+FMA3 `FP64` (`128×128` blk) |
| :--- | :---: | :---: | :---: | :---: |
| **`Sym3 × Sym3`** *(384×384 `FP64`)* | 27 | **15** *(69 adds)* | Exact Ring Id ($\mathbb{Z}$) | **1.62×** *(14.64M → 9.02M cyc, theo 1.80×)* |
| **`Skew4 × Skew4`** *(512×512 `FP64`, $\mathfrak{so}(4)$)* | 36 | **22** *(76 adds)* | Exact Ring Id ($\mathbb{Z}$) | **1.38×** *(18.61M → 13.45M cyc, theo 1.64×)* |
| **`Sym4 × Sym4`** *(512×512 `FP64`)* | 64 | **38** *(177 adds)* | Exact Ring Id ($\mathbb{Z}$) | **1.36×** *(33.47M → 24.59M cyc, theo 1.68×)* |
| **`Sym3 × Gen3`** *(384×384 `FP64`, 45 adds)* | 27 | **18** *(45 adds)* | Exact Ring Id ($\mathbb{Z}$) | **1.28×** *(14.21M → 11.11M cyc, theo 1.50×)* |
| **`Zorn Split-Octonions`** *(128×128 `FP64`, 0 `/2`)* | 32 | **22** *(102 adds)* | Exact Ring + Z3 $N(xy)$ `UNSAT` | **1.22×** *(16.31M → 13.34M cyc, theo 1.45×)* |
| **`MatMul <2,4,4>`** *(256×512 `FP64` general)* | 32 | **26** *(158 adds)* | Exact Ring Id ($\mathbb{Z}$) | **1.03×** *(16.53M → 16.10M cyc, theo 1.23×)* |
| **`MatMul <3,3,3>`** *(384×384 `FP64` general)* | 27 | **23** *(126 adds)* | Exact Ring Id ($\mathbb{Z}$) | `0.99×` *(crossover at 128×128; exact `0.0e+00`)* |
| **`Winograd F(2×2,2×2)` / `Quat` / `Poly4` / `<2,2,2>`** | 8–16 | **7–9** *(exact)* | Exact Ring + Sym Z3 `UNSAT` | Rediscovered from scratch over $\mathbb{Z}$ |
| **`<2,3,3>` / `CMM2` / `BiQuat`** | 18–64 | **15–24** *(exact)* | Exact Ring Id ($\mathbb{Z}$) | Rediscovered from scratch over $\mathbb{Z}$ |

### 19. K-Quant `AX8` (`8×4`): Lane-Aligned Zero-Shuffle AVX2 Primitive for `Q4_K` & `Q6_K` in Production `llama.cpp`

By profiling **real upstream `llama.cpp` (`ggml-cpu` `CPU_REPACK`)** on Zen 3 AVX2+FMA3+F16C, we identified three structural inefficiencies in upstream x86 AVX2 K-quant execution:
1. **SIMD Lane Geometry Mismatch:** Upstream `q4_K_8x8_q8_K` interleaves `8` bytes/column (`INTER_SIZE = 8`), which misaligns with AVX2's 4-byte `vpmaddubsw`/`vpmaddwd` lane structure — forcing **128 `vpshufd`/`vpblendd` weight shuffles per superblock in GEMV** and **192 `vpermd`/`vpblendd`/`vpshufd` shuffles per superblock + heavy stack spilling in GEMM**.
2. **Scalar 6-Bit Scale Bit-Soup:** Upstream keeps `scales[96]` in a scalar 4+2 bit layout, spending ~160 scalar shift/mask/OR ops per `block_q4_Kx8`.
3. **Missing x86 AVX2 `Q6_K` Repack:** Upstream `repack.cpp` only enables `q6_K_8x4_q8_K` on ARM NEON, leaving all `Q6_K` layers (~29% of every `Q4_K_M` LLM) on unrepacked single-row `vec_dot`.

**The `AX8` (`8×4`) Primitive ([llama_cpp_kquant_ax8.patch](llama_cpp_kquant_ax8.patch), [exp_kquant_ax8_proof.py](exp_kquant_ax8_proof.py), [bench_kquant_ax8_avx2.c](bench_kquant_ax8_avx2.c)):**
- **Zero extra weight memory:** Exact same `1152 B` (`4.50 bpw`) for `block_q4_Kx8` and `1680 B` (`6.56 bpw`) for `block_q6_Kx8`, using upstream's existing `q4_K_8x4_q8_K`, `q6_K_8x4_q8_K`, and `block_q8_Kx4` (`4×4`) traits.
- **256-bit SIMD 6-bit scale bijection (`T1 UNSAT`):** Re-packs `scales[96]` into `[sc_lo4[32], mn_lo4[32], sc_hi2[16], mn_hi2[16]]`, unpacking all 64 6-bit scales or mins in 8 SIMD ops with zero cross-byte leak.
- **Z3-proven Universal K-Quant `int16` Safety (`T2–T5 UNSAT`):** Compositional `BitVec` proofs establish exact saturation-free `vpmaddubsw + vpaddw` budgets across all K-quants (`Q2_K`/`Q3_K`/`Q4_K`: 8 slices, `[-30720, +30480]`; `Q5_K`: 4 slices; `Q6_K`: 2 slices, `[-32256, +32004]`), plus single-mask (`0x30`) 6-bit reconstruction and `int32` superblock safety with folded `-32 * bsums`.
- **Weight-stationary L1D-tiled zero-spill GEMM + zero-permute `Q8_K_4x4` quantizer:** `packs_epi32 + packs_epi16` produces `block_q8_Kx4`'s 4-byte interleaved layout with zero `vpermd`, and split lo/hi nibble passes hold only 12 YMMs live while reusing 4-superblock (`4.6 KB`) weight tiles across up to 16 tokens.

**Upstream Correctness & Real `llama.cpp` Head-to-Head Results** (AMD Ryzen 7 5800X Zen 3, GCC 14.2 `-O3 -march=native`, **interleaved best-of-2** comparing unmodified `origin/master` vs [llama_cpp_kquant_ax8.patch](llama_cpp_kquant_ax8.patch) linked directly against `ggml-cpu.a` via [bench_llama_repack.cpp](bench_llama_repack.cpp); **240/240 `MUL_MAT` + 199/199 `MUL_MAT_ID` upstream `test-backend-ops` tests passing**; `CPU_REPACK` vs `vec_dot` reference over `N ∈ {1,2,3,4,5,8,13,16,32}`: **`Q4_K max_err = 1.79e-7, rmse = 3.10e-8`**; **`Q6_K max_err = 1.34e-7, rmse = 2.32e-8`**):

| Real `llama.cpp` `CPU_REPACK` Benchmark | Threads | `N=1` | `N=4` | `N=8` | `N=16` | `N=32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K` `4096×4096`** *(L3-res)* | 1T | `74.8 → 116.3 GF` (**1.55×**) | `50.6 → 152.7 GF` (**3.02×**) | `50.4 → 144.5 GF` (**2.87×**) | `77.4 → 138.5 GF` (**1.79×**) | `76.6 → 142.2 GF` (**1.86×**) |
| **`Q4_K` `4096×4096`** *(L3-res)* | 4T | `143.0 → 213.0 GF` (**1.49×**) | `214.1 → 405.0 GF` (**1.89×**) | `230.7 → 453.2 GF` (**1.96×**) | `307.5 → 477.2 GF` (**1.55×**) | `312.8 → 504.6 GF` (**1.61×**) |
| **`Q4_K` `14336×4096`** *(33 MB)* | 1T | `59.9 → 68.0 GF` (**1.14×**) | `49.0 → 137.1 GF` (**2.80×**) | `48.8 → 139.9 GF` (**2.87×**) | `76.2 → 141.7 GF` (**1.86×**) | `75.3 → 140.0 GF` (**1.86×**) |
| **`Q4_K` `14336×4096`** *(33 MB)* | 4T | `152.1 → 196.7 GF` (**1.29×**) | `225.6 → 463.2 GF` (**2.05×**) | `234.0 → 474.7 GF` (**2.03×**) | `297.3 → 470.4 GF` (**1.58×**) | `304.5 → 500.6 GF` (**1.64×**) |
| **`Q6_K` `4096×4096`** *(now repacked!)* | 1T | `56.2 → 66.0 GF` (**1.17×**) | `55.8 → 128.2 GF` (**2.30×**) | `34.3 → 128.5 GF` (**3.75×**) | `68.0 → 121.3 GF` (**1.78×**) | `85.6 → 115.3 GF` (**1.35×**) |
| **`Q6_K` `4096×4096`** *(now repacked!)* | 4T | `145.4 → 158.4 GF` (**1.09×**) | `205.0 → 374.0 GF` (**1.82×**) | `152.6 → 439.0 GF` (**2.88×**) | `300.4 → 473.4 GF` (**1.58×**) | `360.0 → 486.0 GF` (**1.35×**) |
| **`Q6_K` `4096×14336`** *(48 MB)* | 4T | `108.7 → 90.7 GF` *(0.83×)* | `212.4 → 275.1 GF` (**1.30×**) | `130.1 → 368.2 GF` (**2.83×**) | `242.4 → 412.6 GF` (**1.70×**) | `325.8 → 441.4 GF` (**1.35×**) |

**Full 138.9 MB Llama-3-8B `Q4_K_M` Transformer Layer (all 7 projections: `attn_q/k/o`, `ffn_gate/up` in `Q4_K` + `attn_v`, `ffn_down` in `Q6_K`, >4.3× larger than 32 MB L3 → true cold DRAM):**

| Regime (True Cold DRAM, 138.9 MB) | Upstream `origin/master` | **AX8 (`Q4_K` + `Q6_K`)** | **End-to-End Speedup** |
| :--- | :---: | :---: | :---: |
| **1T `N=1`** *(Single-token decode)* | `8.25 ms` (`52.9 GF`) | `8.90 ms` (`49.0 GF`) | `0.93×` *(Q6_K 48MB `N=1` stride caveat; Q4_K alone is 1.14×–1.55×)* |
| **1T `N=4`** *(Speculative / batched decode)* | `31.80 ms` (`54.9 GF`) | **`15.64 ms` (`111.6 GF`)** | **2.03× (+103.3%)** |
| **1T `N=8`** *(Batched decode)* | `77.63 ms` (`45.0 GF`) | **`28.26 ms` (`123.5 GF`)** | **2.75× (+174.7%)** |
| **1T `N=16` / `N=32` / `N=128`** *(Prefill)* | `95.6 / 180.6 / 674.0 ms` | **`53.1 / 107.5 / 436.1 ms`** | **1.80× / 1.68× / 1.55×** |
| **4T `N=1`** *(Cold DRAM single-token decode)* | `4.44 ms` (`98.2 GF`) | `4.53 ms` (`96.4 GF`) | `0.98×` *(DDR4-3200 memory-bandwidth floor; ~31 GB/s effective)* |
| **4T `N=4`** *(Speculative / 4-user decode)* | `8.74 ms` (`199.7 GF`) | **`4.99 ms` (`349.5 GF`)** | **1.75× (+75.2%)** |
| **4T `N=8`** *(Batched decode)* | `19.94 ms` (`175.0 GF`) | **`8.41 ms` (`415.1 GF`)** | **2.37× (+137.1%)** |
| **4T `N=16` / `N=32` / `N=128`** *(Prefill)* | `27.0 / 47.2 / 184.1 ms` | **`15.9 / 31.4 / 120.6 ms`** | **1.70× / 1.51× / 1.53×** |

### 20. 16-Dimensional Sedenion ($\mathbb{S}$) Pure `{-1, 0, +1}` Ring-Universal Multiplication (`256 → 113`)

Using our 4-thread signed-$\mathbb{Z}$ flip-graph + plus-transition hunter ([forge_sedenion_hunter.c](forge_sedenion_hunter.c)), we discovered an explicit **113-multiplication** algorithm for 16-dimensional Cayley–Dickson Sedenion multiplication with coefficients **strictly in `{-1, 0, +1}`** (zero fractions, zero `/2`, exact over every commutative ring: $\mathbb{Z}, \mathbb{R}, \mathbb{C}$, IEEE-754 `FP32`/`FP64`, `INT64`, prime fields $\mathbb{F}_p$, and block matrices) ([sedenion_record.json](sedenion_record.json)):

- **Literature status & honest scope:** Naive Sedenion multiplication takes `256` multiplications (`4×` Cayley–Dickson over rank-8 Quaternions = `128`). Cariow & Cariowa (*Information Processing Letters*, 2013) published an explicit fast Sedenion algorithm using **`122` multiplications** (and related rationalized variants at `120`). Our explicit pure `{-1, 0, +1}` algorithm achieves **`R = 113`** (`-9` multiplications below Cariow & Cariowa's `122`, `-7` below `120`, with zero fractions). *(Note: over $\mathbb{R}$ with non-integer Krawczyk-certified floating-point coefficients, applying 4× Cayley–Dickson to the 2026 Lean-4 rank-25 real Octonion bound implies a non-integer real upper bound $\le 100$; our `R = 113` scheme is strictly pure `{-1, 0, +1}` integer and ring-universal.)*
- **Exact & Z3 Verification ([exp_sedenion_record_proof.py](exp_sedenion_record_proof.py)):** Independently verified across **all `16 × 16 × 16 = 4,096` tensor coordinates** over exact arbitrary-precision $\mathbb{Z}$ (`0.0025s`), plus **symbolic Z3 `Int` `UNSAT`** proofs of classical zero-divisor preservation `(x·e3 + x·e10)(y·e6 - y·e15) = 0` and Quaternion-subalgebra norm multiplicativity (`0.80s`).
- **Real AVX2+FMA3 `FP64` Hardware Benchmark ([bench_sedenion_avx2.c](bench_sedenion_avx2.c)):** On `128×128` IEEE-754 `FP64` block matrices (`262,144` outputs) on Zen 3: **`100.62M → 58.84M` cycles (`1.71×` real speedup, `max_err = 0.0e+00` bit-exact across all `262,144` outputs!)**.

---

## Quick Start (Build, Prove, and Benchmark in ~45 Seconds)

Requirements: `gcc` (MinGW-w64 or Linux GCC with `-march=native` AVX2/BMI2) and Python 3 + `z3-solver` (`pip install z3-solver`).

```bash
# 1. Re-verify ALL 10 formal proofs from scratch with Z3 (UNSAT):
python prove_all_records.py

# 2. Build & run the end-to-end 65,536-element Goldilocks NTT benchmark:
gcc -O3 -march=native bench_ntt_e2e.c -o bench_ntt_e2e && ./bench_ntt_e2e

# 3. Build & run the 4-wide AVX2 Goldilocks latency race:
gcc -O3 -march=native bench_avx2_ultimate.c -o bench_avx2_ultimate && ./bench_avx2_ultimate

# 4. Build & run the cold-DRAM BitNet b1.58 Base-3 GEMV benchmark:
gcc -O3 -march=native bench_bitnet_gemv_v2.c -o bench_bitnet_gemv_v2 && ./bench_bitnet_gemv_v2

# 5. Run the superoptimizers themselves (4 low-priority threads):
gcc -O3 -march=native forge.c -o forge -lm && ./forge --selftest
gcc -O3 -march=native forge_avx2.c -o forge_avx2 -lm
python hillclimb.py
python verify_avx2_search.py
# 6. Run automated CEGIS magic-constant synthesis on NIST Kyber & Dilithium:
python exp_pqc_const_synth.py

# 7. Prove & benchmark the Zero-CLMUL Binary Extension Field breakthroughs (GF(2^128), GF(2^64), GF(2^192)):
python exp_binary_field_breakthroughs.py
gcc -O3 -march=native -mavx2 -mvpclmulqdq bench_binary_fields.c -o bench_binary_fields && ./bench_binary_fields

# 8. Prove & benchmark the Zero-FP Pure-Integer 16-Wide AVX2 bfloat16 Transcendentals & Log-Domain Algebra:
python exp_bf16_transcendentals_proof.py
python exp_bf16_log_pow_proof.py
gcc -O3 -march=native -mfma bench_bf16_transcendentals.c -o bench_bf16_transcendentals -lm && ./bench_bf16_transcendentals
gcc -O3 -march=native -mfma bench_bf16_log_pow_activations.c -o bench_bf16_log_pow_activations -lm && ./bench_bf16_log_pow_activations

# 9. Prove & benchmark the 0x70 Saturating-Window Theorem & 32-Wide 0-ULP OCP FP8 (E4M3) Engine:
python exp_fp8_e4m3_proof.py
gcc -O3 -march=native bench_fp8_e4m3.c -o bench_fp8_e4m3 -lm && ./bench_fp8_e4m3

# 10. Prove & benchmark the Zero-FP FP8/MXFP4 <-> bfloat16 Bridge & Native 32-Wide FP8 Mul/Div Engine:
python exp_fp8_mxfp4_bridge_proof.py
gcc -O3 -march=native -mfma bench_fp8_mxfp4_bridge.c -o bench_fp8_mxfp4_bridge -lm && ./bench_fp8_mxfp4_bridge

# 11. Prove & benchmark 32-Wide Constant-Time GF(2^8) / AES / SM4 / Universal LUT256 & run the 0x70 Compiler:
python exp_gf256_aes_proof.py
python forge_lut.py
gcc -O3 -march=native bench_gf256_aes.c -o bench_gf256_aes && ./bench_gf256_aes

# 12. Prove & benchmark the Zero-FP Pure-Integer 16-Wide Trigonometric & Geometric Engine:
python exp_trig_geom_proof.py
gcc -O3 -march=native -mfma bench_trig_geom.c -o bench_trig_geom -lm && ./bench_trig_geom

# 13. Prove & benchmark the Zero-FP Llama-3-8B Transformer Nonlinearity Engine (0.000% FP instructions!):
python exp_zero_fp_transformer_proof.py
gcc -O3 -march=native -mfma bench_zero_fp_transformer.c -o bench_zero_fp_transformer -lm && ./bench_zero_fp_transformer

# 14. Run the End-to-End 100% Zero-FP BitNet-b1.58 Transformer Token Forward Pass (0 FP ops!):
gcc -O3 -march=native -mfma bench_zero_fp_llm_e2e.c -o bench_zero_fp_llm_e2e -lm && ./bench_zero_fp_llm_e2e

# 15. Prove & benchmark the 4-Wide AVX2 TwoProd-FMA 50-Bit Homomorphic Encryption (CKKS/BFV) NTT Engine:
python exp_he_twoprod_proof.py
gcc -O3 -march=native -mfma bench_he_ntt_avx2.c -o bench_he_ntt_avx2 && ./bench_he_ntt_avx2

# 16. Prove & benchmark Software AVX-512 IFMA (vpmadd52 on plain AVX2) & 4-Wide Curve25519 / RFC 7748 X25519:
python exp_sw_ifma_curve25519_proof.py
gcc -O3 -march=native -mfma bench_sw_ifma_curve25519.c -o bench_sw_ifma_curve25519 && ./bench_sw_ifma_curve25519

# 17. Prove & benchmark forge_avx2 Zero-Constant u64 Alien Theorems & 3-mul Karatsuba Mersenne-61 (p = 2^61 - 1):
python exp_mersenne61_forge_proof.py
gcc -O3 -march=native bench_mersenne61_avx2.c -o bench_mersenne61_avx2 && ./bench_mersenne61_avx2

# 18. Prove & benchmark Parallel-FMA 3-Limb SW_MADD44 Poly1305 (p = 2^130 - 5, RFC 8439):
python exp_poly1305_sw_ifma_proof.py
gcc -O3 -march=native -mfma bench_poly1305_sw_ifma.c -o bench_poly1305_sw_ifma && ./bench_poly1305_sw_ifma

# 19. Prove & benchmark Full 52-Bit SW_MADD52 for Bitcoin/Ethereum secp256k1 & ZK-SNARK BN254:
python exp_sw_ifma52_secp256k1_bn254_proof.py
gcc -O3 -march=native -mfma bench_sw_ifma52_secp256k1_bn254.c -o bench_sw_ifma52_secp256k1_bn254 && ./bench_sw_ifma52_secp256k1_bn254

# 20. Run Frontier B GF(2) Bilinear Flip-Graph Search, Exact/Z3 Verification (9 schemes), & AVX2 Mat512 Benchmarks:
gcc -O3 -march=native forge_tensor.c -o forge_tensor -lpthread && ./forge_tensor mm334 29 5
python exp_bilinear_tensor_proof.py
gcc -O3 -march=native bench_bilinear_tensor_avx2.c -o bench_bilinear_tensor_avx2 && ./bench_bilinear_tensor_avx2

# 21. Run Frontier C Characteristic-0 Z ({-1,0,+1}) Bilinear Search, Exact/Z3 Verification (14 schemes), & AVX2+FMA3 FP64 Benchmarks:
gcc -O3 -march=native forge_tensor_z.c -o forge_tensor_z -lpthread && ./forge_tensor_z zorn_oct 22 5 1 1
python exp_bilinear_z_proof.py
gcc -O3 -march=native -mfma bench_bilinear_z_avx2.c -o bench_bilinear_z_avx2 -lm && ./bench_bilinear_z_avx2

# 22. Prove & benchmark the K-Quant AX8 (8x4) Lane-Aligned AVX2 Primitive (Z3 UNSAT + standalone + llama.cpp patch):
python exp_kquant_ax8_proof.py
gcc -O3 -march=native -mfma -mf16c bench_kquant_ax8_avx2.c -o bench_kquant_ax8_avx2 -lm && ./bench_kquant_ax8_avx2
# To apply directly to upstream llama.cpp: git apply llama_cpp_kquant_ax8.patch

# 23. Verify & benchmark the Pure {-1,0,+1} 16D Sedenion (R = 113) Algorithm + Compiled-C vs Z3 Verifier:
python verify_compiled_c_vs_z3.py
python exp_sedenion_record_proof.py
gcc -O3 -march=native -mfma bench_sedenion_avx2.c -o bench_sedenion_avx2 -lm && ./bench_sedenion_avx2

# 24. Track A & v3 World-Record Engine: O(1) Bit-Sliced F_3 Beam Hunter (30-43M flips/s) + Exact p-adic Hensel Lifter:
python exp_structured_fmm_records_proof.py
gcc -O3 -march=native forge_f3_beam.c -o forge_f3_beam -lpthread
./forge_f3_beam kk4 10 f3_kk4.json 20 128 - 0 && python hensel_lift.py f3_kk4.json 18 kk4_q.json --support
gcc -O3 -march=native forge_f3_hunter.c -o forge_f3_hunter -lpthread
./forge_f3_hunter mm333 5 f3_mm333.json 23 && python hensel_lift.py f3_mm333.json 18 mm333_q.json --support

# 25. Track B: Z3-Certified Dual Ball+AABB Branch-and-Bound Attention + MAP-Elites Axiom-Evolve:
python exp_bnb_attention_proof.py
gcc -O3 -march=native -ffast-math -fno-finite-math-only exact_bnb_attention.c -o exact_bnb_attention -lm && ./exact_bnb_attention
python axiom_evolve.py --generations 50
```

---

## Repository Layout

* `AXIOM_PROVEN_SUITE.h` — Drop-in C/AVX2 header containing all Z3-proven Goldilocks, Mersenne31, BabyBear, and Q4_0 kernels.
* `prove_all_records.py` — Standalone Z3 5.5.0 formal proof certificate verifier for all headline theorems.
* `exp_pqc_const_synth.py` / `exp_pqc_zk_breakthroughs.py` — Zero-hint CEGIS magic-constant synthesizer and Z3 proofs for NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), and Monty31.
* `exp_binary_field_breakthroughs.py` / `bench_binary_fields.c` — Z3 formal proofs (`UNSAT` over $2^{64}$, $2^{128}$, $2^{192}$) and Zen 3 `RDTSCP` benchmarks for Zero-CLMUL `vpshufb` Frobenius squaring & Prefix-XOR square root in $\mathbb{F}_{2^{128}}, \mathbb{F}_{2^{64}}, \mathbb{F}_{2^{192}}$.
* `exp_bf16_transcendentals_proof.py` / `bench_bf16_transcendentals.c` — Exhaustive 65,536-input bit-level proofs and benchmarks for 16-wide Zero-FP pure-integer AVX2 `bfloat16` `sqrt` (0-ULP), `rcp` (0-ULP), `rsqrt`, `exp`, and `exp2`.
* `exp_bf16_log_pow_proof.py` / `bench_bf16_log_pow_activations.c` — Exhaustive 65,536-input proofs and benchmarks for 16-wide Zero-FP `bfloat16` `log2_q88` (0-LSB), general `pow(x, α)` / `cbrt` (`3.46×`), Log-Domain `sigmoid` (`1.50×`), and Log-Domain `SiLU` (`1.14×`).
* `exp_fp8_e4m3_proof.py` / `bench_fp8_e4m3.c` — Z3 formal proof (`UNSAT` over all $2^{16}$ `(u,a)`) of the `0x70` Saturating-Window `vpshufb` Theorem and exhaustive `0-ULP` proofs & benchmarks for 8 32-wide Zero-FP / Zero-Memory OCP FP8 (`E4M3`) kernels (`sqrt`, `rsqrt`, `rcp`, `tanh`, `sigmoid`, `gelu`, `exp`, `silu`, `3.5×–21.9×` vs hot L1-cache LUT).
* `exp_fp8_mxfp4_bridge_proof.py` / `bench_fp8_mxfp4_bridge.c` — Z3 formal proof (`UNSAT`) of 8-bit `uint8_t` non-overflow `vpsubusb`/`vpminub` FP8 arithmetic and exhaustive `0-ULP` proofs & benchmarks for Zero-FP `FP8 E4M3 / FP8 E5M2 / MXFP4 E2M1 <-> bfloat16` (`3.4×–15.8×` vs LUT) and native 32-wide `FP8` mul & div (`9.0×–18.7×` vs AVX2 FP32 `vmulps`/`vdivps`).
* `exp_gf256_aes_proof.py` / `bench_gf256_aes.c` / `forge_lut.py` — Z3 formal proof (`UNSAT`) of the `0xA0`-Zero `vpminub(s, s-15)` $\mathbb{F}_{2^4}$ Log-Domain Theorem, 32-wide constant-time zero-memory `GF(2^8)` `mul`/`div`/`inv`, `AES`/`SM4` S-boxes, Universal 16-window arbitrary 256-byte LUT (`1.66×–8.54×` vs hot L1 LUT), and automated `0x70`-window AVX2 compiler (`forge_lut.py`).
* `exp_trig_geom_proof.py` / `bench_trig_geom.c` — Exhaustive proofs and benchmarks for 16-wide Zero-FP pure-integer `log2_add_exp_q88` (`8.05×`), `sin16_q15` (`3.67×`), Shared-$z^2$ `sincos16_q15` (`2.90×`), overflow-proof `bf16_hypot` (`1.17×`), and `0-vdivps` `bf16_atan2_q15` (`1.12×`).
* `exp_zero_fp_transformer_proof.py` / `bench_zero_fp_transformer.c` — Complete Zero-FP Llama-3-8B Transformer non-GEMM stack (`RMSNorm` `3.81×`, `RoPE` `1.55×`, `SwiGLU` `1.50×`, `Softmax` `1.33×`, `1.48×` total block speedup, `cos >= 0.9999956` vs IEEE-754 `double`, `objdump`-audited **0 FP instructions**!).
* `bench_zero_fp_llm_e2e.c` — End-to-end 100% Zero-FP BitNet-b1.58 Transformer token forward pass (7 Base-3 GEMVs + 2× RMSNorm + 2× RoPE + 10-Head Attention + SwiGLU): `1.96×` faster than AVX2 FMA3 FP32, `20.0×` smaller weights, `cos = 0.999905`, `0` FP instructions (`objdump` audited).
* `exp_he_twoprod_proof.py` / `bench_he_ntt_avx2.c` — Z3 formal proofs (`UNSAT` over all $q < 2^{50}$ and all $2^{52}$ ints) and Zen 3 benchmarks for 4-wide AVX2 `TwoProd-FMA` 50-bit CKKS/BFV Homomorphic Encryption modular arithmetic (`5.79×` mulmod, `4.56×` full 16,384-point NTT vs scalar `uint128` Shoup/Barrett, zero AVX-512 IFMA!).
* `exp_sw_ifma_curve25519_proof.py` / `bench_sw_ifma_curve25519.c` — Z3 formal proofs (`UNSAT`) of Fixed-Exponent IEEE-754 FMA Software AVX-512 IFMA (`vpmadd52` on plain AVX2+FMA3) and 4-wide `Curve25519` (`2.20×` squaring, `1.80×` multiply vs 64-bit `uint128`, verified against official RFC 7748 X25519 test vectors across all 4 parallel lanes!).
* `exp_mersenne61_forge_proof.py` / `bench_mersenne61_avx2.c` — Z3 formal proofs (`UNSAT`, `0.420s`) and Zen 3 benchmarks for `forge_avx2` Zero-Constant 64-bit unsigned comparison & carry-out theorems plus 3-`vpmuludq` Karatsuba `Mersenne-61` (`4.32×` Carter-Wegman PolyHash at `0.295 cpb`, `2.99×` squaring, `2.75×` 122-bit $\mathbb{F}_{p^2}$ mul).
* `exp_poly1305_sw_ifma_proof.py` / `bench_poly1305_sw_ifma.c` — Z3 formal proofs (`UNSAT`, `0.019s`, including inductive infinite-message closure) and RFC 8439 benchmarks for 3-limb Parallel-FMA `SW_MADD44` `Poly1305` (9 vs 25 limb muls, `0.516 cpb`, `3.21×` vs `uint128` and `1.18×–1.23×` faster than OpenSSL-style 5-limb 25-`vpmuludq` AVX2!).
* `exp_sw_ifma52_secp256k1_bn254_proof.py` / `bench_sw_ifma52_secp256k1_bn254.c` — Z3 formal proofs (`UNSAT`, `0.082s`) of full 52×52→104-bit Software AVX-512 IFMA (`SW_MADD52`) including the closed-interval `2^53` boundary theorem, applied to 4-wide `secp256k1` (`1.60×` sq, `1.43×` mul vs `uint128`, verified on SEC 2 $G$) and 4-wide 254-bit `BN254` Montgomery CIOS (`1.05×` vs `uint128`, zero AVX-512 IFMA!).
* `forge_tensor.c` / `tensor_discoveries.json` / `exp_bilinear_tensor_proof.py` / `bench_bilinear_tensor_avx2.c` — Frontier B native desktop Kauers–Moosbauer flip-graph + plus-transition + beam engine over $\mathbb{F}_2$ (4 low-prio CPU threads, 0% GPU), rediscovering 9 known low-rank/optimal schemes from scratch (`<2,2,2>=7`, `<2,3,3>=15`, `<3,3,3>=23`, `<2,4,4>=26`, `<3,3,4>=29`, `<3,4,4>=40` vs Smirnov `38`, `GF(2^4)=9`, `GF(2^5)=13`, `GF(2^6)=15`), verified exact via bilinear tensor-coefficient identity + symbolic Z3 `BitVec` `UNSAT` ($d_a+d_b \le 20$), and benchmarked bit-exact at `1.08×–1.19×` on AVX2 `Mat512`.
* `forge_tensor_z.c` / `tensor_z_discoveries.json` / `exp_bilinear_z_proof.py` / `bench_bilinear_z_avx2.c` — Frontier C native characteristic-0 signed-integer ($\mathbb{Z}$, pure $\{-1,0,+1\}$) bilinear search engine (4 low-prio CPU threads, 0% GPU), producing 14 ring-universal schemes from scratch (Zorn Split-Octonions `32 → 22` without `/2` + symbolic Z3 proof of $N(xy)=N(x)N(y)$, `Sym3×Sym3` `15`, `Skew4×Skew4` `22`, `Sym4×Sym4` `38`, `Sym3×Gen3` `18`, Winograd $F(2\times 2, 2\times 2)$ `9`, and general $\mathbb{Z}$ matmul `<2,2,2>=7`..`<2,4,4>=26`), verified via exact $\mathbb{Z}$ bilinear identity + symbolic Z3 `Int` `UNSAT` and benchmarked at `1.03×–1.62×` on AVX2+FMA3 `128×128` `FP64` blocks.
* `exp_kquant_ax8_proof.py` / `bench_kquant_ax8_avx2.c` / `llama_cpp_kquant_ax8.patch` / `bench_llama_repack.cpp` — K-Quant `AX8` (`8×4`) lane-aligned AVX2 primitive for `Q4_K` & `Q6_K` (`0` extra weight bytes, 5 Z3 `BitVec` `UNSAT` theorems covering 6-bit scale bijection, `int16`/`int32` overflow freedom across `Q2_K`–`Q6_K`, and single-mask `0x30` `Q6_K` unpack), upstream-ready `llama.cpp` patch (`+683/-5` lines, 439/439 `test-backend-ops` tests passing), and real `ggml-cpu` `CPU_REPACK` benchmark (`1.55×–3.75×` kernels, `1.51×–2.75×` full 138.9 MB Llama-3-8B `Q4_K_M` layer).
* `forge_f3_beam.c` / `forge_f3_hunter.c` / `hensel_lift.py` / `exp_structured_fmm_records_proof.py` / `records/` — **Track A & v3 World-Record Engine:** $O(1)$-per-flip bit-sliced 64-trit $\mathbb{F}_3$ Warm-Cloud Saddle Tunneling & Beam Search engine (`30–43M flips/s` on 4 low-priority threads, 0% GPU) + exact balanced-ternary $p$-adic Hensel lifter ($\mathbb{F}_3 \to \mathbb{Z}/3^K \to \mathbb{Q}$). Discovered and independently verified two new `5×5` structured matrix multiplication world records over exact $\mathbb{Z}[1/2]$ beating Table 9 of Khoruzhii–Gelß–Pokutta (`arXiv:2511.10786`): **`sw-555` (`64 → 62`, coefficients in `{-2,-1,-1/2,0,1/2,1,2}`)** and **`ww-555` (`68 → 67`, `denoms=[1,2]`)**. *(Note: over $\mathbb{F}_3$, Hamiltonian Octonions split via $-1 \equiv 1^2+1^2 \pmod 3$, so $\mathbb{F}_3$ Octonion schemes lift to $\mathbb{Q}_3$ / $\mathbb{Q}(\sqrt{-2})$ rather than $\mathbb{Q}$.)*
* `exact_bnb_attention.c` / `exp_bnb_attention_proof.py` / `axiom_evolve.py` / `colab_axiom_evolve.ipynb` — **Track B:** Dual Cauchy-Schwarz Ball + AABB Certified Branch-and-Bound Softmax Attention (`4/4` theorems formally proved `UNSAT` over `z3.Real`; `12.8×–203.9×` speedup on synthetic clustered 128D KV caches at `8K–128K` context with `max_err <= 1.96e-5`, 100% adversarial needle recovery, and fail-safe exactness on white noise) + MAP-Elites evolutionary discovery harness (`axiom_evolve.py`) and ready-to-run Colab notebook (`colab_axiom_evolve.ipynb`).
* `forge.c` / `verify.py` / `hillclimb.py` — Scalar x86-64/BMI2/`PCLMULQDQ` CEGIS superoptimizer with native `VirtualAlloc` JIT emitter and `RDTSCP` benchmarker.
* `forge_avx2.c` / `verify_avx2_search.py` — Native 256-bit AVX2 SIMD CEGIS superoptimizer (evaluates 4×64b or 8×32b witnesses per hardware instruction).
* `bench_ntt_e2e.c`, `bench_plonky3_nc.c`, `bench_avx2_ultimate.c`, `bench_inline.c`, `bench_avx2.c`, `bench_bitnet_gemv_v2.c` — Reproducible hardware verification and benchmark suites.

## License

MIT
