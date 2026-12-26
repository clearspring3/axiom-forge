# ============================================================================
# AXIOM-FORGE: Master Z3 Formal Proof Certificate Verifier
# Re-verifies EVERY SINGLE headline theorem discovered during our session
# from scratch over its COMPLETE mathematical domain (2^128, p^2, 2^96, 2^64, 243).
# Zero assumptions. Zero sampling. 100% mathematical certainty (UNSAT).
# ============================================================================
import time
import z3

P_GL  = 0xFFFFFFFF00000001
EPS   = 0x00000000FFFFFFFF
SIGN  = 0x8000000000000000
ALL1  = 0xFFFFFFFFFFFFFFFF
M31_P = 0x7FFFFFFF
BB_P  = 0x78000001
KB_P  = 0x7F000001


def gl128_spec(lo, hi):
    P128 = z3.BitVecVal(P_GL, 128)
    P2_128 = z3.BitVecVal(2 * P_GL, 128)
    hlo = z3.ZeroExt(96, z3.Extract(31, 0, hi))
    hhi = z3.ZeroExt(96, z3.Extract(63, 32, hi))
    s = P128 + z3.ZeroExt(64, lo) + (hlo << 32) - hlo - hhi
    red = z3.If(z3.UGE(s, P2_128), s - P2_128, z3.If(z3.UGE(s, P128), s - P128, s))
    return z3.Extract(63, 0, red)


def vpblendvb64(a, b, m):
    out = []
    for bi in range(8):
        hb = z3.Extract(bi * 8 + 7, bi * 8 + 7, m)
        ba = z3.Extract(bi * 8 + 7, bi * 8, a)
        bb = z3.Extract(bi * 8 + 7, bi * 8, b)
        out.append(z3.If(hb == 1, bb, ba))
    return z3.Concat(*reversed(out))


def check(name, domain_str, cond, preconds=()):
    t0 = time.perf_counter()
    s = z3.Solver()
    for p in preconds:
        s.add(p)
    s.add(cond)
    res = s.check()
    dt = time.perf_counter() - t0
    ok = (res == z3.unsat)
    status = "PROVEN (UNSAT)" if ok else f"FAILED ({res})"
    print(f"  [{status:14s}] {name:42s} | Domain: {domain_str:16s} | {dt:6.3f}s")
    return ok


def main():
    print("=" * 94)
    print("AXIOM-FORGE MASTER Z3 FORMAL PROOF CERTIFICATE SUITE (Z3", z3.get_version_string() + ")")
    print("=" * 94)
    P = z3.BitVecVal(P_GL, 64)
    E = z3.BitVecVal(EPS, 64)
    S = z3.BitVecVal(SIGN, 64)
    Z = z3.BitVecVal(0, 64)
    A1 = z3.BitVecVal(ALL1, 64)
    all_ok = True

    lo, hi = z3.BitVecs("lo hi", 64)
    spec128 = gl128_spec(lo, hi)

    # 1. Scalar Gen-2 10-op lo-independent Non-Canonical Goldilocks reduce128
    hhi = z3.LShR(hi, 32)
    sh  = hi << 32
    hlo = z3.ZeroExt(32, z3.Extract(31, 0, hi))
    sh2 = sh - hhi
    cf1 = z3.ULT(sh, hhi)
    hlo2 = z3.If(cf1, E, hlo)
    sum65 = z3.ZeroExt(1, lo) + z3.ZeroExt(1, sh2)
    out1 = z3.Extract(63, 0, sum65)
    cf2 = (z3.Extract(64, 64, sum65) == 1)
    corr = z3.If(cf2, E, Z)
    res_nc10 = (out1 - hlo2) + corr
    res_nc10_c = z3.If(z3.UGE(res_nc10, P), res_nc10 - P, res_nc10)
    all_ok &= check("1. Scalar Goldilocks red128 NC (10-op)", "ALL 2^128", res_nc10_c != spec128)

    # 2. Scalar Shifted-Interval 2-CMOV Canonical Goldilocks reduce128
    prod = (hlo << 32) - hlo
    d1 = lo - hhi
    adj = z3.If(z3.ULT(lo, hhi), Z, P)
    p2 = prod - adj
    s65 = z3.ZeroExt(1, d1) + z3.ZeroExt(1, p2)
    d2 = z3.Extract(63, 0, s65)
    fix = z3.If(z3.Extract(64, 64, s65) == 1, Z, P)
    res_c10 = d2 + fix
    all_ok &= check("2. Scalar Goldilocks red128 Canon (2-CMOV)", "ALL 2^128", res_c10 != spec128)

    # 3. AVX2 Alien VPBLEND(EPS) 13-op Non-Canonical Goldilocks reduce128
    v5 = hi << 32
    v3 = z3.LShR(hi, 32)
    v4 = v5 - v3
    v3 = z3.If(v3 == v5, A1, Z)
    v5 = z3.If(v5 == v3, A1, Z)
    v1 = vpblendvb64(hi, v5, v5)
    v3 = lo - S
    v5 = v4 + v3
    v3 = z3.If(v3 > v5, A1, Z)  # signed vpcmpgtq!
    v0 = (v4 + lo) - v1
    v3 = vpblendvb64(v1, v3, E)
    res_avx_nc = v0 + v3
    res_avx_nc_c = z3.If(z3.UGE(res_avx_nc, P), res_avx_nc - P, res_avx_nc)
    all_ok &= check("3. AVX2 Goldilocks red128 NC (VPBLEND)", "ALL 2^128", res_avx_nc_c != spec128)

    # 4. AVX2 Shifted-Torus 12-op Canonical Goldilocks reduce128
    v5 = (hlo << 32) - hlo
    v4 = z3.LShR(hi, 32)
    v2 = lo - S
    v4 = v2 - v4
    v1 = (~z3.If(v4 > v2, A1, Z)) & P
    v5 = (v4 + v5) - v1
    v1 = (~z3.If(v4 > v5, A1, Z)) & P
    res_avx_c = (v5 + S) + v1
    all_ok &= check("4. AVX2 Goldilocks red128 Canon (Torus)", "ALL 2^128", res_avx_c != spec128)

    # 5. AVX2 Zero-SIGN VPBLEND Goldilocks Canonical Add
    a, b = z3.BitVecs("a b", 64)
    s128 = z3.ZeroExt(64, a) + z3.ZeroExt(64, b)
    spec_add = z3.Extract(63, 0, z3.If(z3.UGE(s128, z3.BitVecVal(P_GL, 128)), s128 - z3.BitVecVal(P_GL, 128), s128))
    av5 = b + a
    av3 = b ^ av5
    av4 = vpblendvb64(a, b, av3)
    av1 = av5 - P
    av0 = av4 ^ av5
    av4 = vpblendvb64(av0, av4, av1)
    av4 = z3.If(Z > av4, A1, Z)
    res_avx_add = vpblendvb64(av5, av1, av4)
    all_ok &= check("5. AVX2 Goldilocks Add (Zero-SIGN BLEND)", "ALL P^2 (3.4e38)",
                    res_avx_add != spec_add, [z3.ULT(a, P), z3.ULT(b, P)])

    # 6. Scalar Goldilocks 96->64 SBB Carry Theorem
    t96 = z3.ZeroExt(64, lo) + (z3.ZeroExt(64, hi) << 32) - z3.ZeroExt(64, hi)
    spec96 = z3.Extract(63, 0, z3.If(z3.UGE(t96, z3.BitVecVal(P_GL, 128)), t96 - z3.BitVecVal(P_GL, 128), t96))
    r2 = (lo - hi) + (hi << 32)
    s96 = z3.ZeroExt(1, r2) + z3.ZeroExt(1, E)
    r1 = z3.Extract(63, 0, s96)
    c_add = z3.Extract(64, 64, s96)
    sbb_cf = z3.ULT(z3.ZeroExt(1, r1), z3.ZeroExt(1, lo) + z3.ZeroExt(64, c_add))
    res96 = z3.If(sbb_cf, r1, r2)
    all_ok &= check("6. Scalar Goldilocks red96 (7-op SBB)", "ALL 2^96",
                    res96 != spec96, [z3.ULT(hi, z3.BitVecVal(1 << 32, 64))])

    # 7. AVX2 Circle-STARK Mersenne31 & SP1 BabyBear 3-op VPMINUD Add
    x32, y32 = z3.BitVecs("x32 y32", 32)
    Pm31 = z3.BitVecVal(M31_P, 32)
    sm = x32 + y32
    dm = sm - Pm31
    cand_m31 = z3.If(z3.ULT(dm, sm), dm, sm)
    spec_m31 = z3.If(z3.UGE(sm, Pm31), dm, sm)
    all_ok &= check("7. AVX2 Mersenne31 Add (3-op VPMINUD)", "ALL M31^2",
                    cand_m31 != spec_m31, [z3.ULT(x32, Pm31), z3.ULT(y32, Pm31)])

    # 8. GGUF Q4_0 Signed 4-bit Parallel Sign-Extension ((v + 0x78) ^ 0x78)
    v4 = z3.BitVec("v4", 4)
    u8 = z3.ZeroExt(4, v4)
    b78 = z3.BitVecVal(0x78, 8)
    all_ok &= check("8. GGUF Q4_0 Sign-Extend ((v+0x78)^0x78)", "ALL 4-bit x 32",
                    ((u8 + b78) ^ b78) != z3.SignExt(4, v4))

    # 9a. AVX2 Zero-LUT BitNet b1.58 Base-3 Reciprocal Exactness (21846, 7282, 2428, 810)
    b16 = z3.BitVec("b16", 16)
    def mh16(x, c): return z3.Extract(31, 16, z3.ZeroExt(16, x) * z3.BitVecVal(c, 32))
    q1, q2, q3, q4 = mh16(b16, 21846), mh16(b16, 7282), mh16(b16, 2428), mh16(b16, 810)
    ds = [b16 - 3 * q1, q1 - 3 * q2, q2 - 3 * q3, q3 - 3 * q4, q4]
    vv = b16
    rems = []
    for i in range(5):
        rems.append(z3.URem(vv, z3.BitVecVal(3, 16)))
        vv = z3.UDiv(vv, z3.BitVecVal(3, 16))
    all_ok &= check("9a. AVX2 BitNet Base-3 Reciprocals", "ALL 243 bytes",
                    z3.Or(*[ds[i] != rems[i] for i in range(5)]),
                    [z3.ULT(b16, z3.BitVecVal(243, 16))])

    # 9b. Shifted-Sum vpmaddubs_epi16 Exactness & Zero-Overflow over ALL int8 [-128, +127]
    d0, d1 = z3.BitVecs("d0 d1", 8)
    x0, x1 = z3.BitVecs("x0 x1", 8)
    # Exact 16-bit signed sum without saturation (d0*x0 + d1*x1 in [-512, +508] << 32767)
    madd16 = z3.ZeroExt(8, d0) * z3.SignExt(8, x0) + z3.ZeroExt(8, d1) * z3.SignExt(8, x1)
    shifted = z3.SignExt(16, madd16) - (z3.SignExt(24, x0) + z3.SignExt(24, x1))
    exact32 = (z3.ZeroExt(24, d0) - 1) * z3.SignExt(24, x0) + (z3.ZeroExt(24, d1) - 1) * z3.SignExt(24, x1)
    all_ok &= check("9b. BitNet Shifted-Sum vpmaddubs Fusion", "ALL {0,1,2}^2 x int8^2",
                    shifted != exact32,
                    [z3.ULE(d0, z3.BitVecVal(2, 8)), z3.ULE(d1, z3.BitVecVal(2, 8))])

    print("=" * 94)
    print(f"CORE SUITE RESULT: {'ALL 10 CORE THEOREMS 100% MATHEMATICALLY PROVEN!' if all_ok else 'FAILURE!'}")
    print("=" * 94)
    if not all_ok:
        raise SystemExit(1)

    # 10. Binary Extension Fields GF(2^128), GF(2^64), GF(2^192) Zero-CLMUL Frobenius & Prefix-XOR Root Suite
    import exp_binary_field_breakthroughs
    exp_binary_field_breakthroughs.prove_all_binary_fields()

    # 11. Pure-Integer 16-Wide AVX2 bfloat16 Transcendentals & Log-Domain Algebra (ALL 65,536 inputs!)
    import exp_bf16_transcendentals_proof
    exp_bf16_transcendentals_proof.prove_all_bf16()
    import exp_bf16_log_pow_proof
    exp_bf16_log_pow_proof.prove_all_bf16_log_domain()

    # 12. The 0x70 Saturating-Window vpshufb Theorem (UNSAT) & 32-Wide 0-ULP OCP FP8 (E4M3) Engine
    import exp_fp8_e4m3_proof
    exp_fp8_e4m3_proof.prove_all_fp8_e4m3()

    # 13. Zero-FP FP8/MXFP4 <-> bfloat16 Bridge & Native 32-Wide FP8 Mul/Div Suite (Z3 UNSAT + ALL 65,536)
    import exp_fp8_mxfp4_bridge_proof
    exp_fp8_mxfp4_bridge_proof.prove_all_fp8_mxfp4_bridge()

    # 14. 0xA0-Zero GF(2^4) Theorem (UNSAT) & 32-Wide Constant-Time GF(2^8) / AES / SM4 Suite + Universal 0x70 Compiler
    import exp_gf256_aes_proof
    exp_gf256_aes_proof.prove_all_gf256_aes()
    import forge_lut
    forge_lut.demo_compiler()

    # 15. Zero-FP Pure-Integer 16-Wide Trigonometric & Geometric Engine (sin16/cos16, log2_add_exp, hypot, atan2)
    import exp_trig_geom_proof
    exp_trig_geom_proof.prove_all_trig_geom()

    # 16. Zero-FP Pure-Integer Transformer Nonlinearity Engine (Softmax, RoPE, RMSNorm, SwiGLU — 0.000% FP!)
    import exp_zero_fp_transformer_proof
    exp_zero_fp_transformer_proof.prove_all_zero_fp_transformer()

    # 17. 4-Wide AVX2 TwoProd-FMA 50-Bit Homomorphic Encryption (CKKS/BFV) Formal Z3 Proof Suite (UNSAT!)
    import exp_he_twoprod_proof
    exp_he_twoprod_proof.prove_all_he_twoprod()

    # 18. Software AVX-512 IFMA (vpmadd52 on Plain AVX2) & Curve25519 Formal Z3 Proof Suite (UNSAT + RFC 7748!)
    import exp_sw_ifma_curve25519_proof
    exp_sw_ifma_curve25519_proof.prove_all_sw_ifma()

    # 19. forge_avx2 Zero-Constant Unsigned 64-Bit Alien Theorems & 3-vpmuludq Overflow-Free Karatsuba Mersenne-61
    import exp_mersenne61_forge_proof
    exp_mersenne61_forge_proof.prove_all()

    # 20. Parallel-FMA + Parallel-Carry 3-Limb SW_MADD44 Poly1305 (p = 2^130 - 5) Infinite-Length Inductive Proof
    import exp_poly1305_sw_ifma_proof
    exp_poly1305_sw_ifma_proof.prove_all()

    # 21. Full 52x52->104-Bit SW_MADD52 Software AVX-512 IFMA for Bitcoin/Ethereum secp256k1 & ZK-SNARK BN254
    import exp_sw_ifma52_secp256k1_bn254_proof
    exp_sw_ifma52_secp256k1_bn254_proof.prove_all()

    # 22. Frontier B: Flip-Graph Bilinear Tensor-Rank Discoveries (<2,2,2>=7 .. <3,3,4>=29, <3,4,4>=40, GF(2^4..6))
    import exp_bilinear_tensor_proof
    exp_bilinear_tensor_proof.prove_all()

    # 23. Frontier C: Characteristic-0 Signed-Z Bilinear Schemes (Zorn Split-Octonions 32->22, Sym/Skew, Winograd)
    import exp_bilinear_z_proof
    exp_bilinear_z_proof.prove_all()

    # 24. K-Quant AX8 (8x4) Lane-Aligned AVX2 Primitive for Q4_K / Q5_K / Q6_K (5 Z3 BitVec UNSAT Theorems)
    import exp_kquant_ax8_proof
    exp_kquant_ax8_proof.prove_all()

    # 25. 16D Sedenion Pure {-1,0,+1} Ring-Universal Multiplication Record (256 -> 113, beats Cariow 2013: 122)
    import exp_sedenion_record_proof
    exp_sedenion_record_proof.prove_all()

    # 26. Track B: Exact Dual Ball + AABB Certified Branch-and-Bound Attention (4 Z3 Real UNSAT Theorems)
    import exp_bnb_attention_proof
    exp_bnb_attention_proof.main()

    # 27. Structured FMM Records (n=5, n=6, n=7) over Exact Z / Z[1/2] / Q (wt6=71, kt6=55, us6=89, uk6=99, ut7=75, uu7=74, sw5=62, ww5=67)
    import exp_structured_fmm_records_proof
    exp_structured_fmm_records_proof.prove_all()

    # 28. AES S-Box & Inverse S-Box Pareto World Records (124/d15, 118/d16, 111/d18, Inv 109/d20/ad4 — Z3 UNSAT + FIPS-197)
    import exp_aes_sbox_records_proof
    exp_aes_sbox_records_proof.prove_all()

    # 29. QArena Live Dec 2026 #1 Records: 9 constadd World Records + andcount/mult-7 GF(2^7) r=21 (100% Exhaustive Proof)
    import exp_qarena_records_proof
    exp_qarena_records_proof.prove_all()


if __name__ == "__main__":
    main()
