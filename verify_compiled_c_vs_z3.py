"""
verify_compiled_c_vs_z3.py — Compiled-C Machine Code vs Mathematical Reference Verifier

Compiles every kernel in AXIOM_PROVEN_SUITE.h directly with `gcc -O3 -march=native`
and checks the actual compiled x86-64 / AVX2 machine-code outputs bit-for-bit against
the exact Python reference specifications from prove_all_records.py over exhaustive
boundary patterns + randomized stress vectors.

This directly bridges the gap between Z3 SMT proofs of the specification and the
actual GCC-compiled C/inline-ASM/AVX2 binary executed on silicon.
"""
import os
import random
import struct
import subprocess
import tempfile
import time

P_GL  = 0xFFFFFFFF00000001
M31_P = 0x7FFFFFFF
BB_P  = 0x78000001

HARNESS_C = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#include "AXIOM_PROVEN_SUITE.h"

int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    uint64_t hdr[2];
    if (fread(hdr, sizeof(uint64_t), 2, stdin) != 2) return 1;
    uint64_t n_gl = hdr[0];
    uint64_t n_32 = hdr[1];

    uint64_t *lo = (uint64_t *)malloc(n_gl * sizeof(uint64_t));
    uint64_t *hi = (uint64_t *)malloc(n_gl * sizeof(uint64_t));
    uint64_t *ga = (uint64_t *)malloc(n_gl * sizeof(uint64_t));
    uint64_t *gb = (uint64_t *)malloc(n_gl * sizeof(uint64_t));
    uint32_t *a32 = (uint32_t *)malloc(n_32 * sizeof(uint32_t));
    uint32_t *b32 = (uint32_t *)malloc(n_32 * sizeof(uint32_t));
    if (!lo || !hi || !ga || !gb || !a32 || !b32) return 2;

    if (fread(lo, 8, n_gl, stdin) != n_gl) return 3;
    if (fread(hi, 8, n_gl, stdin) != n_gl) return 4;
    if (fread(ga, 8, n_gl, stdin) != n_gl) return 5;
    if (fread(gb, 8, n_gl, stdin) != n_gl) return 6;
    if (fread(a32, 4, n_32, stdin) != n_32) return 7;
    if (fread(b32, 4, n_32, stdin) != n_32) return 8;

    uint64_t *o_s_nc   = (uint64_t *)malloc(n_gl * 8);
    uint64_t *o_s_can  = (uint64_t *)malloc(n_gl * 8);
    uint64_t *o_v_nc   = (uint64_t *)malloc(n_gl * 8);
    uint64_t *o_v_can  = (uint64_t *)malloc(n_gl * 8);
    uint64_t *o_v_add  = (uint64_t *)malloc(n_gl * 8);
    uint32_t *o_m31    = (uint32_t *)malloc(n_32 * 4);
    uint32_t *o_bb     = (uint32_t *)malloc(n_32 * 4);
    int8_t    q4_in[32], q4_out[32];

    for (uint64_t i = 0; i < n_gl; i++) {
        o_s_nc[i]  = axiom_goldilocks_red128_nc(lo[i], hi[i]);
        o_s_can[i] = axiom_goldilocks_red128_canon(lo[i], hi[i]);
    }
    for (uint64_t i = 0; i < n_gl; i += 4) {
        __m256i vlo = _mm256_loadu_si256((const __m256i *)(lo + i));
        __m256i vhi = _mm256_loadu_si256((const __m256i *)(hi + i));
        __m256i vga = _mm256_loadu_si256((const __m256i *)(ga + i));
        __m256i vgb = _mm256_loadu_si256((const __m256i *)(gb + i));
        _mm256_storeu_si256((__m256i *)(o_v_nc  + i), axiom_avx2_goldilocks_red128_nc(vlo, vhi));
        _mm256_storeu_si256((__m256i *)(o_v_can + i), axiom_avx2_goldilocks_red128_canon(vlo, vhi));
        _mm256_storeu_si256((__m256i *)(o_v_add + i), axiom_avx2_goldilocks_add(vga, vgb));
    }
    for (uint64_t i = 0; i < n_32; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a32 + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b32 + i));
        _mm256_storeu_si256((__m256i *)(o_m31 + i), axiom_avx2_m31_add(va, vb));
        _mm256_storeu_si256((__m256i *)(o_bb  + i), axiom_avx2_babybear_add(va, vb));
    }
    for (int i = 0; i < 32; i++) q4_in[i] = (int8_t)(i & 15);
    _mm256_storeu_si256((__m256i *)q4_out, axiom_avx2_q4_signext(_mm256_loadu_si256((const __m256i *)q4_in)));

    fwrite(o_s_nc,  8, n_gl, stdout);
    fwrite(o_s_can, 8, n_gl, stdout);
    fwrite(o_v_nc,  8, n_gl, stdout);
    fwrite(o_v_can, 8, n_gl, stdout);
    fwrite(o_v_add, 8, n_gl, stdout);
    fwrite(o_m31,   4, n_32, stdout);
    fwrite(o_bb,    4, n_32, stdout);
    fwrite(q4_out,  1, 32,   stdout);
    return 0;
}
"""


def main():
    t0 = time.perf_counter()
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    rng = random.Random(20261225)

    # Adversarial Goldilocks boundary values + randomized corpus (16,384 cases)
    edges64 = [
        0, 1, 2, 0xFFFFFFFE, 0xFFFFFFFF, 0x100000000, 0x100000001,
        0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x8000000000000001,
        P_GL - 2, P_GL - 1, P_GL, P_GL + 1, 0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF,
    ]
    lo_list, hi_list = [], []
    for a in edges64:
        for b in edges64:
            lo_list.append(a)
            hi_list.append(b)
    while len(lo_list) < 16384:
        lo_list.append(rng.getrandbits(64))
        hi_list.append(rng.getrandbits(64))
    n_gl = len(lo_list)

    edges_p = [x % P_GL for x in edges64] + [0, 1, P_GL - 1, P_GL - 2, 0x8000000000000000]
    ga_list, gb_list = [], []
    for a in edges_p:
        for b in edges_p:
            if len(ga_list) < n_gl:
                ga_list.append(a)
                gb_list.append(b)
    while len(ga_list) < n_gl:
        ga_list.append(rng.randrange(P_GL))
        gb_list.append(rng.randrange(P_GL))

    n_32 = 16384
    a32 = [rng.randrange(BB_P) for _ in range(n_32)]
    b32 = [rng.randrange(BB_P) for _ in range(n_32)]
    a32[0], b32[0] = 0, 0
    a32[1], b32[1] = BB_P - 1, BB_P - 1
    a32[2], b32[2] = BB_P - 1, 1
    a32[3], b32[3] = 0x3C000000, 0x3C000001

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "harness.c")
        exe = os.path.join(td, "harness.exe" if os.name == "nt" else "harness")
        with open(src, "w", encoding="utf-8") as f:
            f.write(HARNESS_C)
        cmd = ["gcc", "-O3", "-march=native", f"-I{repo_dir}", src, "-o", exe]
        subprocess.run(cmd, check=True)

        inp = bytearray()
        inp += struct.pack("<2Q", n_gl, n_32)
        inp += struct.pack(f"<{n_gl}Q", *lo_list)
        inp += struct.pack(f"<{n_gl}Q", *hi_list)
        inp += struct.pack(f"<{n_gl}Q", *ga_list)
        inp += struct.pack(f"<{n_gl}Q", *gb_list)
        inp += struct.pack(f"<{n_32}I", *a32)
        inp += struct.pack(f"<{n_32}I", *b32)

        proc = subprocess.run([exe], input=bytes(inp), stdout=subprocess.PIPE, check=True)
        out = proc.stdout

    off = 0
    def take(fmt, cnt):
        nonlocal off
        sz = struct.calcsize(fmt) * cnt
        vals = struct.unpack_from(f"<{cnt}{fmt}", out, off)
        off += sz
        return vals

    o_s_nc  = take("Q", n_gl)
    o_s_can = take("Q", n_gl)
    o_v_nc  = take("Q", n_gl)
    o_v_can = take("Q", n_gl)
    o_v_add = take("Q", n_gl)
    o_m31   = take("I", n_32)
    o_bb    = take("I", n_32)
    q4_out  = take("b", 32)

    for i in range(n_gl):
        ref = ((hi_list[i] << 64) | lo_list[i]) % P_GL
        assert o_s_nc[i] % P_GL == ref, f"scalar red128_nc mismatch at {i}"
        assert o_s_can[i] == ref, f"scalar red128_canon mismatch at {i}"
        assert o_v_nc[i] % P_GL == ref, f"avx2 red128_nc mismatch at {i}"
        assert o_v_can[i] == ref, f"avx2 red128_canon mismatch at {i}"
        ref_add = (ga_list[i] + gb_list[i]) % P_GL
        assert o_v_add[i] == ref_add, f"avx2 goldilocks_add mismatch at {i}"

    for i in range(n_32):
        assert o_m31[i] == (a32[i] + b32[i]) % M31_P, f"m31_add mismatch at {i}"
        assert o_bb[i] == (a32[i] + b32[i]) % BB_P, f"babybear_add mismatch at {i}"

    for i in range(32):
        v = i & 15
        expected = v - 16 if v >= 8 else v
        assert q4_out[i] == expected, f"q4_signext mismatch at {i}: got {q4_out[i]}, exp {expected}"

    dt = time.perf_counter() - t0
    print("=" * 94)
    print(f"COMPILED C (AXIOM_PROVEN_SUITE.h) vs EXACT SPEC VERIFIER: ALL 8 KERNELS PASSED ({dt:.2f}s)")
    print(f"  Goldilocks (scalar+AVX2 NC/Canon/Add): {n_gl} cases x 5 kernels = {n_gl*5:,} checks | 0 mismatches")
    print(f"  Mersenne31 + BabyBear AVX2 Add:        {n_32} cases x 2 kernels = {n_32*2:,} checks | 0 mismatches")
    print(f"  GGUF Q4_0 AVX2 Sign-Extend:            32 lanes (exhaustive 0..15)           | 0 mismatches")
    print("=" * 94)


if __name__ == "__main__":
    main()
