# AXIOM-FORGE: Bare-Metal x86-64 & 256-Bit AVX2 Formal CEGIS Superoptimizer

**AXIOM-FORGE** is a lightweight, zero-dependency desktop superoptimizer that evolves raw x86-64 (BMI1/BMI2/`PCLMULQDQ`/carry-flag) and **256-bit AVX2 SIMD** algorithms directly on silicon and **mathematically proves every discovery 100% exact over its entire input domain ($2^{64}$, $2^{96}$, $2^{128}$) using Z3 bit-vector SMT (`UNSAT`)**.

Everything runs comfortably on a normal desktop CPU (default: 4 low-priority threads, 0% GPU).

---

## Headline Formally Proven Discoveries (AMD Ryzen 7 5800X, Zen 3, GCC 14.2.0 `-O3 -march=native`)

All 10 theorems are independently re-verified from scratch in ~30 seconds via `python prove_all_records.py`.

### 1. Goldilocks ZK-STARK Field ($p = 2^{64} - 2^{32} + 1$, Plonky2 / Plonky3)

| Kernel | Discovery | Baseline | Baseline | **AXIOM-FORGE** | Speedup | Z3 Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Scalar `red128` NC** | 10-op `lo`-independent `(hi_lo<<32)-hi_hi` | Plonky3 fastest `CMOV` ASM | 8.32 cyc | **6.30 cyc** | **1.32×** | ALL $2^{128}$ |
| **Scalar `mul` NC** | Full 128-bit field multiply | Plonky3 fastest `CMOV` ASM | 11.47 cyc | **9.31 cyc** | **1.23×** | ALL $2^{128}$ |
| **Scalar 65K NTT** | End-to-end 16-stage Cooley-Tukey NTT | Plonky3 `CMOV` ASM NTT | 4.654 ms | **4.316 ms** | **1.08×** | ALL $2^{128}$ |
| **AVX2 4-Wide `red128` NC** | 13-op `VPBLEND(v1, v3, EPS)` cancellation | Plonky3 prod 4-wide AVX2 | 9.59 cyc *(2.40/el)* | **7.52 cyc *(1.88/el)*** | **1.27×** | ALL $2^{128}$ |
| **AVX2 65K Batched `mul` NC** | Array throughput (1 core, 65,536 elems) | Plonky3 prod 4-wide AVX2 | 1,627 M/s | **1,715 M/s** | **1.05×** | ALL $2^{128}$ |
| **AVX2 4-Wide `red128` Canon** | 12-op Shifted-Torus `[0, p)` | Plonky3 canonical AVX2 | 12.90 cyc *(3.23/el)* | **9.58 cyc *(2.40/el)*** | **1.35×** | ALL $2^{128}$ |
| **AVX2 65K NTT Canon** | End-to-end 16-stage canonical NTT | Plonky3 canonical AVX2 | 0.963 ms | **0.863 ms** | **1.12×** | ALL $2^{128}$ |
| **AVX2 4-Wide `add` Canon** | Zero-`SIGN` `VPBLEND` carry detection | Plonky3 canonical AVX2 | 7.65 cyc | **6.72 cyc** | **1.14×** | ALL $p^2$ |

> **Notable result:** Our Z3-proven **Shifted-Torus Canonical AVX2 NTT** (`0.863 ms`, `607.5 M butterflies/sec`) runs **faster than Plonky3's *non-canonical* AVX2 NTT** (`0.868 ms`, `604.0 M butterflies/sec`) while returning 100% canonical `[0, p)` outputs everywhere.

### 2. Local AI Quantization & Zero-LUT BitNet b1.58 Inference (0% GPU)

| Kernel | Discovery | Baseline | Result | Speedup | Z3 Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **BitNet b1.58 Base-3 Unpack** | Zero-LUT `vpmulhuw` (`21846, 7282, 2428, 810`) | GCC `-O3` / 243-entry LUT | **41.86 B weights/s** *(1 core)* | **26.2× / 10.8×** | ALL 243 bytes |
| **BitNet b1.58 Cold-DRAM GEMV** | Shifted-Sum `vpmaddubs_epi16(d, x)` fusion (5× pack) | 2-bit pack (4×) on 58.7 MB cold DRAM | **72.53 B MACs/s** *(4 thr, 0% GPU)* | **1.33× vs 2-bit** | ALL `{0,1,2}^2 × int8^2` |
| **GGUF Q4_0 Signed Unpack** | Parallel sign-extension `((v + 0x78) ^ 0x78)` | GCC `-O3` auto-vec AVX2 | **60.92 B weights/s** *(1 core)* | **1.32×** | ALL 4-bit × 32 |

### 3. NIST Post-Quantum Crypto (FIPS 203 ML-KEM & FIPS 204 ML-DSA) & Monty31 Theorems

With **zero human-supplied magic constants**, `exp_pqc_const_synth.py` and `exp_pqc_zk_breakthroughs.py` synthesize and Z3-prove (`UNSAT`) brand-new AVX2 Post-Quantum Cryptography & ZK kernels:

| Target | Discovery | Baseline | Baseline | **AXIOM-FORGE** | Speedup | Z3 Proof (`UNSAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **ML-KEM-1024 `Compress_5` (256c)** | **2-op** 16-lane `vpmulhrsw(x, 315) & 31` | 32-bit AVX2 reciprocal | 95.15 cyc | **13.31 cyc** | **7.15×** | ALL 3,329 inputs |
| **ML-KEM-768 `Compress_4` (256c)** | 16-lane `(vpmulhuw(x, 630) + 1) >> 1 & 15` | 32-bit AVX2 reciprocal | 94.36 cyc | **16.06 cyc** | **5.87×** | ALL 3,329 inputs |
| **ML-KEM `Decompress_{4,5,10,11}`** | **2-op** 16-lane `vpmulhrsw(y << (15-d), 3329)` | Multiply + add + shift | — | **2 ops / 16c** | — | ALL $2^d$ inputs |
| **ML-KEM `poly_reduce` (256c)** | **3-op** `vpmulhrsw(a, 10)` → `vpmullw` → `vpsubw` | Official `pq-crystals` 4-op AVX2 | 23.06 cyc | **20.17 cyc** | **1.14×** | ALL 65,536 `i16` |
| **ML-DSA `reduce32` (latency)** | Zero-multiplier `(a-(t<<23))+((t<<13)-t)` | Official `pq-crystals` `vpmulld` | 8.17 cyc | **7.31 cyc** | **1.12×** | ALL valid `i32` |
| **BabyBear & KoalaBear `q = prod·μ`** | Involution $P^{-1} \equiv 1 + 2^k + 2^{31} \pmod{2^{32}}$ | `vpmuludq(prod, MU)` (needs `MU`) | 6 `vpmuludq` | **4 `vpmuludq`, 0 `MU`** | *(Intel port-0 win)* | ALL $2^{64}$ inputs |

* **NIST FIPS 204 ML-DSA (Dilithium, $q = 8380417$):** `exp_pqc_const_synth.py` also synthesizes full unsigned 32-bit reciprocal `M = 0x3ffbec14` (`shift = 53`), Z3-proven over all $2^{32}$ inputs.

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
```

---

## Repository Layout

* `AXIOM_PROVEN_SUITE.h` — Drop-in C/AVX2 header containing all Z3-proven Goldilocks, Mersenne31, BabyBear, and Q4_0 kernels.
* `prove_all_records.py` — Standalone Z3 5.5.0 formal proof certificate verifier for all headline theorems.
* `exp_pqc_const_synth.py` — Zero-hint CEGIS magic-constant synthesizer for NIST FIPS 203 (ML-KEM Kyber) & FIPS 204 (ML-DSA Dilithium).
* `forge.c` / `verify.py` / `hillclimb.py` — Scalar x86-64/BMI2/`PCLMULQDQ` CEGIS superoptimizer with native `VirtualAlloc` JIT emitter and `RDTSCP` benchmarker.
* `forge_avx2.c` / `verify_avx2_search.py` — Native 256-bit AVX2 SIMD CEGIS superoptimizer (evaluates 4×64b or 8×32b witnesses per hardware instruction).
* `bench_ntt_e2e.c`, `bench_plonky3_nc.c`, `bench_avx2_ultimate.c`, `bench_inline.c`, `bench_avx2.c`, `bench_bitnet_gemv_v2.c` — Reproducible hardware verification and benchmark suites.

## License

MIT
