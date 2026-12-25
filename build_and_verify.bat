@echo off
echo === 1. Running Z3 Formal Proof Certificate Suite ===
python -u prove_all_records.py
if errorlevel 1 exit /b 1

echo.
echo === 2. Compiling & Running End-to-End 65K Goldilocks NTT Benchmark ===
gcc -O3 -march=native bench_ntt_e2e.c -o bench_ntt_e2e.exe
if errorlevel 1 exit /b 1
bench_ntt_e2e.exe

echo.
echo === 3. Compiling & Running 4-Wide AVX2 Goldilocks Latency Race ===
gcc -O3 -march=native bench_avx2_ultimate.c -o bench_avx2_ultimate.exe
if errorlevel 1 exit /b 1
bench_avx2_ultimate.exe

echo.
echo === 4. Compiling & Running Cold-DRAM BitNet b1.58 Base-3 GEMV Benchmark ===
gcc -O3 -march=native bench_bitnet_gemv_v2.c -o bench_bitnet_gemv_v2.exe
if errorlevel 1 exit /b 1
bench_bitnet_gemv_v2.exe
