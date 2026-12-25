// Head-to-head real llama.cpp CPU_REPACK benchmark & correctness verifier
// Links directly against real ggml-cpu.a / ggml-base.a from build/ggml/src.
// Exercises the exact production CPU_REPACK path (ggml_backend_dev_get_extra_bufts) used by
// llama-cli / llama-bench / llama-server across:
//   1. Exactness verification (max_err & RMSE vs llama.cpp's own vec_dot reference) for Q4_K & Q6_K
//   2. Single-matrix benchmarks (4096x4096 L3-res, 14336x4096, 4096x14336) for Q4_K & Q6_K
//   3. Full Llama-3-8B Q4_K_M 7-projection layer (124 MB > 32 MB L3 -> TRUE COLD DRAM!)
// Strictly <= 4 threads at BELOW_NORMAL_PRIORITY_CLASS, 0% GPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
static void set_low_prio(void) { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS); }
static double now_sec(void) {
    static LARGE_INTEGER f = {0};
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static void set_low_prio(void) {}
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static ggml_backend_buffer_type_t get_cpu_repack_buft(void) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    if (!reg) return nullptr;
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t * extra = fn(dev);
    return (extra && extra[0]) ? extra[0] : nullptr;
}

static void cpu_set_use_ref(ggml_backend_t backend, bool use_ref) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    using fn_t = void (*)(ggml_backend_t, bool);
    auto fn = (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
    if (fn) fn(backend, use_ref);
}

static void fill_rand(float * p, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        float v = ((float)((int32_t)(s >> 33)) / (float)(1U << 31)) - 0.5f;
        p[i] = v * 0.25f;
    }
}

static void quantize_tensor_to_buf(ggml_tensor * t, const float * src_f32) {
    const size_t nrows = ggml_nrows(t);
    const size_t n_per_row = (size_t) t->ne[0];
    std::vector<uint8_t> tmp(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, src_f32, tmp.data(), 0, (int64_t) nrows, (int64_t) n_per_row, nullptr);
    ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
}

struct BenchRes {
    double best_us;
    double gflops;
    float  max_err;
    float  rmse;
    bool   repacked;
};

static BenchRes run_single(ggml_backend_t backend, int nth, ggml_type qtype, int64_t M, int64_t K, int64_t N, int reps, bool verify) {
    ggml_backend_cpu_set_n_threads(backend, nth);
    ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    ggml_backend_buffer_type_t cpu_buft    = ggml_backend_cpu_buffer_type();

    struct ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * src0_ref = ggml_new_tensor_2d(ctx, qtype, K, M);
    ggml_tensor * src0_rep = ggml_new_tensor_2d(ctx, qtype, K, M);
    ggml_tensor * src1     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    ggml_cgraph * gf_ref = ggml_new_graph(ctx);
    ggml_tensor * dst_ref = ggml_mul_mat(ctx, src0_ref, src1);
    ggml_build_forward_expand(gf_ref, dst_ref);

    ggml_cgraph * gf_rep = ggml_new_graph(ctx);
    ggml_tensor * dst_rep = ggml_mul_mat(ctx, src0_rep, src1);
    ggml_build_forward_expand(gf_rep, dst_rep);

    // Allocate src0_rep on CPU_REPACK if supported, else fallback to CPU
    ggml_backend_buffer_t buf_rep = nullptr;
    bool repacked = false;
    if (repack_buft) {
        buf_rep = ggml_backend_buft_alloc_buffer(repack_buft, ggml_nbytes(src0_rep));
        src0_rep->buffer = buf_rep;
        src0_rep->data   = ggml_backend_buffer_get_base(buf_rep);
        ggml_backend_buffer_init_tensor(buf_rep, src0_rep);
        repacked = (src0_rep->extra != nullptr);
    }
    if (!repacked) {
        if (buf_rep) { ggml_backend_buffer_free(buf_rep); buf_rep = nullptr; }
        src0_rep->buffer = nullptr; src0_rep->data = nullptr;
    }

    ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(ctx, cpu_buft);

    std::vector<float> w_f32((size_t) M * K);
    std::vector<float> x_f32((size_t) N * K);
    fill_rand(w_f32.data(), w_f32.size(), 0x12345678ULL ^ (uint64_t)M ^ ((uint64_t)K << 16));
    fill_rand(x_f32.data(), x_f32.size(), 0x87654321ULL ^ (uint64_t)N);

    quantize_tensor_to_buf(src0_rep, w_f32.data());
    ggml_backend_tensor_set(src1, x_f32.data(), 0, x_f32.size() * sizeof(float));

    float max_err = 0.0f, rmse = 0.0f;
    if (verify) {
        quantize_tensor_to_buf(src0_ref, w_f32.data());
        cpu_set_use_ref(backend, true);
        ggml_backend_graph_compute(backend, gf_ref);
        std::vector<float> o_ref((size_t) M * N), o_rep((size_t) M * N);
        ggml_backend_tensor_get(dst_ref, o_ref.data(), 0, o_ref.size() * sizeof(float));

        cpu_set_use_ref(backend, false);
        ggml_backend_graph_compute(backend, gf_rep);
        ggml_backend_tensor_get(dst_rep, o_rep.data(), 0, o_rep.size() * sizeof(float));

        double ss = 0.0;
        for (size_t i = 0; i < o_ref.size(); i++) {
            float d = fabsf(o_ref[i] - o_rep[i]);
            if (d > max_err) max_err = d;
            ss += (double) d * d;
        }
        rmse = (float) sqrt(ss / (double) o_ref.size());
    } else {
        cpu_set_use_ref(backend, false);
        ggml_backend_graph_compute(backend, gf_rep); // warmup
    }

    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        ggml_backend_graph_compute(backend, gf_rep);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }

    ggml_backend_buffer_free(buf_cpu);
    if (buf_rep) ggml_backend_buffer_free(buf_rep);
    ggml_free(ctx);

    double flops = 2.0 * (double) M * (double) K * (double) N;
    return { best * 1e6, flops / (best * 1e9), max_err, rmse, repacked };
}

// Full Llama-3-8B Q4_K_M Transformer Layer (7 projections = 124 MB weights > 32 MB L3 -> TRUE COLD DRAM!)
struct ProjSpec { const char * name; ggml_type qtype; int64_t M, K; };

static void bench_llama3_layer_suite(ggml_backend_t backend) {
    static const ProjSpec projs[7] = {
        { "attn_q",   GGML_TYPE_Q4_K,  4096,  4096 },
        { "attn_k",   GGML_TYPE_Q4_K,  1024,  4096 },
        { "attn_v",   GGML_TYPE_Q6_K,  1024,  4096 },
        { "attn_o",   GGML_TYPE_Q4_K,  4096,  4096 },
        { "ffn_gate", GGML_TYPE_Q4_K, 14336,  4096 },
        { "ffn_up",   GGML_TYPE_Q4_K, 14336,  4096 },
        { "ffn_down", GGML_TYPE_Q6_K,  4096, 14336 },
    };
    cpu_set_use_ref(backend, false);
    ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    ggml_backend_buffer_type_t cpu_buft    = ggml_backend_cpu_buffer_type();

    // Quantize all 7 weight tensors ONCE (saves 90% setup time across thread counts & batch sizes!)
    struct ggml_init_params wip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * w[7];
    ggml_backend_buffer_t wbuf[7] = {nullptr};
    size_t total_w_bytes = 0;
    int rep_cnt = 0;
    for (int i = 0; i < 7; i++) {
        w[i] = ggml_new_tensor_2d(wctx, projs[i].qtype, projs[i].K, projs[i].M);
        total_w_bytes += ggml_nbytes(w[i]);
        if (repack_buft) {
            wbuf[i] = ggml_backend_buft_alloc_buffer(repack_buft, ggml_nbytes(w[i]));
            w[i]->buffer = wbuf[i];
            w[i]->data   = ggml_backend_buffer_get_base(wbuf[i]);
            ggml_backend_buffer_init_tensor(wbuf[i], w[i]);
            if (w[i]->extra != nullptr) { rep_cnt++; }
            else {
                ggml_backend_buffer_free(wbuf[i]); wbuf[i] = nullptr;
                w[i]->buffer = nullptr; w[i]->data = nullptr;
            }
        }
    }
    ggml_backend_buffer_t wcpu = ggml_backend_alloc_ctx_tensors_from_buft(wctx, cpu_buft);
    for (int i = 0; i < 7; i++) {
        std::vector<float> wf((size_t) projs[i].M * projs[i].K);
        fill_rand(wf.data(), wf.size(), 0xA5A50000ULL + i * 131);
        quantize_tensor_to_buf(w[i], wf.data());
    }

    for (int nth : { 1, 4 }) {
        ggml_backend_cpu_set_n_threads(backend, nth);
        for (int64_t N : { 1, 4, 8, 16, 32, 128 }) {
            struct ggml_init_params gip = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gip);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_tensor * x[7];
            double total_flops = 0.0;
            for (int i = 0; i < 7; i++) {
                x[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, projs[i].K, N);
                ggml_tensor * y = ggml_mul_mat(gctx, w[i], x[i]);
                ggml_build_forward_expand(gf, y);
                total_flops += 2.0 * (double) projs[i].M * (double) projs[i].K * (double) N;
            }
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, cpu_buft);
            for (int i = 0; i < 7; i++) {
                std::vector<float> xf((size_t) N * projs[i].K);
                fill_rand(xf.data(), xf.size(), 0x5A5A0000ULL + i * 17 + (uint64_t)N);
                ggml_backend_tensor_set(x[i], xf.data(), 0, xf.size() * sizeof(float));
            }
            ggml_backend_graph_compute(backend, gf);
            int reps = (N <= 8) ? 5 : 3;
            double best = 1e9;
            for (int r = 0; r < reps; r++) {
                double t0 = now_sec();
                ggml_backend_graph_compute(backend, gf);
                double dt = now_sec() - t0;
                if (dt < best) best = dt;
            }
            printf("LAYER_8B_Q4KM %dT N=%-3lld | repacked=%d/7 | %.1f MB | %7.2f ms | %6.1f GFLOPS | %6.1f tok/s (32L est: %5.2f tok/s)\n",
                   nth, (long long)N, rep_cnt, total_w_bytes / 1e6,
                   best * 1e3, total_flops / (best * 1e9),
                   (double)N / best, (double)N / (best * 32.0));
            fflush(stdout);
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        }
    }

    if (wcpu) ggml_backend_buffer_free(wcpu);
    for (int i = 0; i < 7; i++) if (wbuf[i]) ggml_backend_buffer_free(wbuf[i]);
    ggml_free(wctx);
}

static void bench_single_suite(ggml_backend_t backend, ggml_type qtype, int64_t M, int64_t K) {
    cpu_set_use_ref(backend, false);
    ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    ggml_backend_buffer_type_t cpu_buft    = ggml_backend_cpu_buffer_type();

    struct ggml_init_params wip = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, qtype, K, M);
    ggml_backend_buffer_t wbuf = nullptr;
    bool repacked = false;
    if (repack_buft) {
        wbuf = ggml_backend_buft_alloc_buffer(repack_buft, ggml_nbytes(w));
        w->buffer = wbuf; w->data = ggml_backend_buffer_get_base(wbuf);
        ggml_backend_buffer_init_tensor(wbuf, w);
        repacked = (w->extra != nullptr);
        if (!repacked) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; w->buffer = nullptr; w->data = nullptr; }
    }
    ggml_backend_buffer_t wcpu = ggml_backend_alloc_ctx_tensors_from_buft(wctx, cpu_buft);
    std::vector<float> wf((size_t) M * K);
    fill_rand(wf.data(), wf.size(), 0x12345678ULL ^ (uint64_t)M ^ ((uint64_t)K << 16));
    quantize_tensor_to_buf(w, wf.data());

    const int64_t b_ns[] = { 1, 4, 8, 16, 32 };
    for (int nth : { 1, 4 }) {
        ggml_backend_cpu_set_n_threads(backend, nth);
        printf("MAT %-4s %5lldx%-5lld %dT (%s) |", ggml_type_name(qtype), (long long)M, (long long)K, nth, repacked ? "R" : "U");
        for (int64_t N : b_ns) {
            struct ggml_init_params gip = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gip);
            ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, N);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, ggml_mul_mat(gctx, w, x));
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, cpu_buft);
            std::vector<float> xf((size_t) N * K);
            fill_rand(xf.data(), xf.size(), 0x87654321ULL ^ (uint64_t)N);
            ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
            ggml_backend_graph_compute(backend, gf);
            int reps = (N <= 8) ? 7 : 4;
            double best = 1e9;
            for (int r = 0; r < reps; r++) {
                double t0 = now_sec();
                ggml_backend_graph_compute(backend, gf);
                double dt = now_sec() - t0;
                if (dt < best) best = dt;
            }
            double flops = 2.0 * (double) M * (double) K * (double) N;
            printf(" N=%-2lld:%6.1fGF", (long long)N, flops / (best * 1e9));
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        }
        printf("\n");
        fflush(stdout);
    }
    if (wcpu) ggml_backend_buffer_free(wcpu);
    if (wbuf) ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

int main(void) {
    set_low_prio();
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) { fprintf(stderr, "Failed to init CPU backend\n"); return 1; }

    printf("====================================================================================================\n");
    printf("REAL llama.cpp CPU_REPACK VERIFICATION & BENCHMARK (EXACTNESS + SINGLE MAT + FULL 138.9MB 8B LAYER)\n");
    printf("====================================================================================================\n");
    fflush(stdout);

    const int64_t v_ns[] = { 1, 2, 3, 4, 5, 8, 13, 16, 32 };
    for (ggml_type qt : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        float worst_err = 0.0f, worst_rmse = 0.0f;
        bool all_rep = true;
        for (int64_t n : v_ns) {
            BenchRes r = run_single(backend, 4, qt, 256, 1024, n, 1, true);
            if (r.max_err > worst_err) worst_err = r.max_err;
            if (r.rmse > worst_rmse) worst_rmse = r.rmse;
            all_rep = all_rep && r.repacked;
            if (r.max_err > 2e-2f || r.rmse > 5e-3f) {
                printf("VERIFY_FAIL %s N=%lld max_err=%g rmse=%g\n", ggml_type_name(qt), (long long)n, r.max_err, r.rmse);
                return 2;
            }
        }
        printf("VERIFY %-4s CPU_REPACK (N=1,2,3,4,5,8,13,16,32) | repacked=%s | worst_max_err=%.2e | worst_rmse=%.2e | PASS\n",
               ggml_type_name(qt), all_rep ? "YES" : "NO ", worst_err, worst_rmse);
        fflush(stdout);
    }

    printf("\n--- Single Matrix (CPU_REPACK) ---\n");
    bench_single_suite(backend, GGML_TYPE_Q4_K,  4096,  4096);
    bench_single_suite(backend, GGML_TYPE_Q6_K,  4096,  4096);
    bench_single_suite(backend, GGML_TYPE_Q4_K, 14336,  4096);
    bench_single_suite(backend, GGML_TYPE_Q6_K,  4096, 14336);

    printf("\n--- Full Llama-3-8B Q4_K_M Layer (7 projections, 138.9 MB > 32 MB L3 -> TRUE COLD DRAM) ---\n");
    bench_llama3_layer_suite(backend);

    ggml_backend_free(backend);
    return 0;
}
