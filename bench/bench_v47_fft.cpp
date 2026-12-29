// Benchmark & Full FP64/DFT/Parseval/Roundtrip Verification for v47_avx2_fft
// (AVX2+FMA+OpenMP Radix-2/4 Stockham 1D & 2D Spectral FFT Engine)
//
// Shapes:
//   - 1D FFT: N = 1024, 4096, 16384, 65536
//   - 1D Batched FFT: B = 64 x N = 1024
//   - 2D FFT: 256 x 256
//
// Verifies:
//   - Exact numerical equivalence vs O(N^2) scalar FP64 DFT on N=1024
//   - Exact numerical equivalence vs FP64 Cooley-Tukey FFT on all 1D & 2D sizes
//   - Parseval energy conservation: |E_time - E_freq| / E_time < 1e-6
//   - IFFT(FFT(x)) == x roundtrip: max_abs_err < 1e-5
// Reports 4T GF/s and speedup vs scalar FP32 FFT; writes results/v47_fft_4t.json.

#include "../oracle/oracle_ref.hpp"
#include "../kernels/v47_avx2_fft.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace v47 = northstar::kernels::v47;

struct BenchRow {
    std::string workload;
    std::string shape;
    std::string impl;
    int threads = 1;
    int N = 0;
    int batch = 1;
    double median_ms = 0.0;
    double gflops = 0.0;
    double speedup_vs_scalar = 1.0;
    double max_abs_err_vs_fp64 = 0.0;
    double dft_fp64_max_abs_err = -1.0;
    double parseval_rel_err = 0.0;
    double roundtrip_max_abs_err = 0.0;
    bool verified = false;
};

static double max_complex_err_fp64(
    size_t n,
    const float* re, const float* im,
    const double* ref_re, const double* ref_im,
    size_t* nan_inf_out = nullptr) {
    double worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(re[i]) || !std::isfinite(im[i])) {
            ++bad;
            continue;
        }
        double er = std::fabs(static_cast<double>(re[i]) - ref_re[i]);
        double ei = std::fabs(static_cast<double>(im[i]) - ref_im[i]);
        worst = std::max(worst, std::max(er, ei));
    }
    if (nan_inf_out) *nan_inf_out = bad;
    return worst;
}

static double max_complex_err_fp32(
    size_t n,
    const float* a_re, const float* a_im,
    const float* b_re, const float* b_im,
    size_t* nan_inf_out = nullptr) {
    double worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a_re[i]) || !std::isfinite(a_im[i])) {
            ++bad;
            continue;
        }
        double er = std::fabs(static_cast<double>(a_re[i]) - static_cast<double>(b_re[i]));
        double ei = std::fabs(static_cast<double>(a_im[i]) - static_cast<double>(b_im[i]));
        worst = std::max(worst, std::max(er, ei));
    }
    if (nan_inf_out) *nan_inf_out = bad;
    return worst;
}

static void fill_signal(size_t n, uint32_t seed, std::vector<float>& re, std::vector<float>& im) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    re.resize(n);
    im.resize(n);
    for (size_t i = 0; i < n; ++i) {
        re[i] = dist(rng);
        im[i] = dist(rng);
    }
}

static bool self_test() {
    for (int N : {32, 64, 128, 256}) {
        std::vector<float> orig_re, orig_im;
        fill_signal(static_cast<size_t>(N), static_cast<uint32_t>(47000 + N), orig_re, orig_im);

        std::vector<double> dft_re(static_cast<size_t>(N)), dft_im(static_cast<size_t>(N));
        v47::dft_1d_ref_fp64(N, false, orig_re.data(), orig_im.data(), dft_re.data(), dft_im.data());

        v47::FftPlan1D fwd, inv;
        fwd.init(N, false);
        inv.init(N, true);
        v47::FftScratch1D scratch;

        std::vector<float> re = orig_re, im = orig_im;
        v47::fft_1d_avx2_omp(fwd, re.data(), im.data(), scratch);

        size_t bad = 0;
        double err_dft = max_complex_err_fp64(static_cast<size_t>(N), re.data(), im.data(), dft_re.data(), dft_im.data(), &bad);
        double pars = v47::parseval_relative_error(static_cast<size_t>(N), orig_re.data(), orig_im.data(), re.data(), im.data());

        v47::fft_1d_avx2_omp(inv, re.data(), im.data(), scratch);
        double rt = max_complex_err_fp32(static_cast<size_t>(N), re.data(), im.data(), orig_re.data(), orig_im.data(), &bad);

        if (bad != 0 || err_dft >= 1e-4 || pars >= 1e-6 || rt >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] N=" << N << " dft_err=" << err_dft
                      << " parseval=" << pars << " roundtrip=" << rt << "\n";
            return false;
        }
    }
    // 32x32 2D self-test
    {
        const int R = 32, C = 32;
        std::vector<float> orig_re, orig_im;
        fill_signal(static_cast<size_t>(R * C), 473232, orig_re, orig_im);
        std::vector<double> ref_re(orig_re.begin(), orig_re.end());
        std::vector<double> ref_im(orig_im.begin(), orig_im.end());
        v47::fft_2d_ref_fp64(R, C, false, ref_re.data(), ref_im.data());

        v47::FftPlan1D pf, pi;
        pf.init(C, false);
        pi.init(C, true);
        std::vector<float> re = orig_re, im = orig_im, tre, tim;
        v47::fft_2d_avx2_omp(pf, pf, re.data(), im.data(), tre, tim);

        size_t bad = 0;
        double err = max_complex_err_fp64(static_cast<size_t>(R * C), re.data(), im.data(), ref_re.data(), ref_im.data(), &bad);
        double pars = v47::parseval_relative_error(static_cast<size_t>(R * C), orig_re.data(), orig_im.data(), re.data(), im.data());
        v47::fft_2d_avx2_omp(pi, pi, re.data(), im.data(), tre, tim);
        double rt = max_complex_err_fp32(static_cast<size_t>(R * C), re.data(), im.data(), orig_re.data(), orig_im.data(), &bad);
        if (bad != 0 || err >= 1e-4 || pars >= 1e-6 || rt >= 1e-5) {
            std::cerr << "[SELF-TEST FAIL] 2D 32x32 err=" << err << " pars=" << pars << " rt=" << rt << "\n";
            return false;
        }
    }
    std::cout << "[SELF-TEST PASS] 1D (N=32,64,128,256) vs FP64 DFT + 2D (32x32) + Parseval + Roundtrip verified.\n";
    return true;
}

template <typename Fn>
static double benchmark_median_ms(Fn&& fn, int warmup, int iters, int inner_reps) {
    for (int w = 0; w < warmup; ++w) {
        for (int r = 0; r < inner_reps; ++r) fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < inner_reps; ++r) fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(inner_reps);
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/v47_fft_4t.json";
    const int threads = omp_get_max_threads();

    if (!self_test()) {
        return 1;
    }

    std::cout << "=== NorthStar-Kernel v47 AVX2+FMA+OpenMP Radix-2/4 Stockham Spectral FFT (threads=" << threads << ") ===\n";

    std::vector<BenchRow> rows;
    bool all_ok = true;
    double worst_fp64_err = 0.0;
    double worst_parseval = 0.0;
    double worst_roundtrip = 0.0;
    double n1024_dft_err = 0.0;
    double peak_gflops = 0.0;
    double max_speedup = 0.0;

    // ------------------------------------------------------------------------
    // 1) 1D FFT Benchmarks: N = 1024, 4096, 16384, 65536
    // ------------------------------------------------------------------------
    const std::vector<int> sizes_1d = {1024, 4096, 16384, 65536};
    for (int N : sizes_1d) {
        std::vector<float> orig_re, orig_im;
        fill_signal(static_cast<size_t>(N), static_cast<uint32_t>(47100 + N), orig_re, orig_im);

        // Reference FP64 FFT
        std::vector<double> ref_re(orig_re.begin(), orig_re.end());
        std::vector<double> ref_im(orig_im.begin(), orig_im.end());
        v47::fft_1d_ref_fp64(N, false, ref_re.data(), ref_im.data());

        // Exact O(N^2) FP64 DFT on N=1024
        double dft_err = -1.0;
        std::vector<double> dft_re, dft_im;
        if (N == 1024) {
            dft_re.resize(static_cast<size_t>(N));
            dft_im.resize(static_cast<size_t>(N));
            v47::dft_1d_ref_fp64(N, false, orig_re.data(), orig_im.data(), dft_re.data(), dft_im.data());
        }

        v47::FftPlan1D fwd, inv;
        fwd.init(N, false);
        inv.init(N, true);
        v47::FftScratch1D scratch;

        // Verify v47 forward, Parseval, and roundtrip
        std::vector<float> fast_re = orig_re, fast_im = orig_im;
        v47::fft_1d_avx2_omp(fwd, fast_re.data(), fast_im.data(), scratch);

        size_t bad = 0;
        const double err_fp64 = max_complex_err_fp64(static_cast<size_t>(N), fast_re.data(), fast_im.data(), ref_re.data(), ref_im.data(), &bad);
        if (N == 1024) {
            dft_err = max_complex_err_fp64(static_cast<size_t>(N), fast_re.data(), fast_im.data(), dft_re.data(), dft_im.data(), &bad);
            n1024_dft_err = dft_err;
        }
        const double parseval = v47::parseval_relative_error(static_cast<size_t>(N), orig_re.data(), orig_im.data(), fast_re.data(), fast_im.data());

        v47::fft_1d_avx2_omp(inv, fast_re.data(), fast_im.data(), scratch);
        const double rt_err = max_complex_err_fp32(static_cast<size_t>(N), fast_re.data(), fast_im.data(), orig_re.data(), orig_im.data(), &bad);

        // Scale-aware tolerance for unnormalized forward FFT (magnitudes scale as sqrt(N))
        const double fwd_tol = 1e-4 * std::sqrt(static_cast<double>(N));
        const bool ok = (bad == 0)
            && (err_fp64 < fwd_tol)
            && (dft_err < 0.0 || dft_err < fwd_tol)
            && (parseval < 1e-6)
            && (rt_err < 1e-5);
        if (!ok) all_ok = false;

        worst_fp64_err = std::max(worst_fp64_err, err_fp64);
        worst_parseval = std::max(worst_parseval, parseval);
        worst_roundtrip = std::max(worst_roundtrip, rt_err);

        // Benchmark scalar FP32 FFT vs v47 AVX2+FMA+OpenMP FFT
        const int reps = (N <= 1024) ? 200 : (N <= 4096) ? 60 : (N <= 16384) ? 20 : 8;
        const double flops = 5.0 * static_cast<double>(N) * static_cast<double>(v47::log2_exact(N));

        std::vector<float> work_re = orig_re, work_im = orig_im;
        const double scalar_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), static_cast<size_t>(N) * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), static_cast<size_t>(N) * sizeof(float));
            v47::fft_1d_scalar_fp32(N, false, work_re.data(), work_im.data());
        }, 2, 7, reps);

        const double fast_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), static_cast<size_t>(N) * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), static_cast<size_t>(N) * sizeof(float));
            v47::fft_1d_avx2_omp(fwd, work_re.data(), work_im.data(), scratch);
        }, 3, 9, reps);

        const double scalar_gf = flops / (scalar_ms * 1e6);
        const double fast_gf   = flops / (fast_ms * 1e6);
        const double speedup   = scalar_ms / fast_ms;

        peak_gflops = std::max(peak_gflops, fast_gf);
        max_speedup = std::max(max_speedup, speedup);

        const std::string shape = "1D_N" + std::to_string(N);
        std::cout << "  [" << shape << "] "
                  << (ok ? "PASS" : "FAIL")
                  << " | scalar=" << std::fixed << std::setprecision(4) << scalar_ms << "ms (" << std::setprecision(2) << scalar_gf << " GF/s)"
                  << " | v47=" << std::setprecision(4) << fast_ms << "ms (" << std::setprecision(2) << fast_gf << " GF/s)"
                  << " | speedup=" << std::setprecision(2) << speedup << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << err_fp64
                  << " | pars=" << parseval
                  << " | rt=" << rt_err << "\n";

        rows.push_back({"fft_1d", shape, "scalar_radix2_fp32", 1, N, 1, scalar_ms, scalar_gf, 1.0, 0.0, -1.0, 0.0, 0.0, true});
        rows.push_back({"fft_1d", shape, "v47_avx2_stockham", threads, N, 1, fast_ms, fast_gf, speedup, err_fp64, dft_err, parseval, rt_err, ok});
    }

    // ------------------------------------------------------------------------
    // 2) Batched 1D FFT Benchmark: B = 64 x N = 1024
    // ------------------------------------------------------------------------
    {
        const int B = 64, N = 1024;
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N);
        std::vector<float> orig_re, orig_im;
        fill_signal(total, 47641024, orig_re, orig_im);

        std::vector<double> ref_re(orig_re.begin(), orig_re.end());
        std::vector<double> ref_im(orig_im.begin(), orig_im.end());
        for (int b = 0; b < B; ++b) {
            v47::fft_1d_ref_fp64(N, false, ref_re.data() + b * N, ref_im.data() + b * N);
        }

        v47::FftPlan1D fwd, inv;
        fwd.init(N, false);
        inv.init(N, true);

        std::vector<float> fast_re = orig_re, fast_im = orig_im;
        v47::fft_1d_batched_avx2_omp(fwd, B, fast_re.data(), fast_im.data());

        size_t bad = 0;
        const double err_fp64 = max_complex_err_fp64(total, fast_re.data(), fast_im.data(), ref_re.data(), ref_im.data(), &bad);
        double pars = 0.0;
        for (int b = 0; b < B; ++b) {
            pars = std::max(pars, v47::parseval_relative_error(
                static_cast<size_t>(N), orig_re.data() + b * N, orig_im.data() + b * N,
                fast_re.data() + b * N, fast_im.data() + b * N));
        }
        v47::fft_1d_batched_avx2_omp(inv, B, fast_re.data(), fast_im.data());
        const double rt_err = max_complex_err_fp32(total, fast_re.data(), fast_im.data(), orig_re.data(), orig_im.data(), &bad);

        const double fwd_tol = 1e-4 * std::sqrt(static_cast<double>(N));
        const bool ok = (bad == 0) && (err_fp64 < fwd_tol) && (pars < 1e-6) && (rt_err < 1e-5);
        if (!ok) all_ok = false;

        worst_fp64_err = std::max(worst_fp64_err, err_fp64);
        worst_parseval = std::max(worst_parseval, pars);
        worst_roundtrip = std::max(worst_roundtrip, rt_err);

        const double flops = 5.0 * static_cast<double>(B) * static_cast<double>(N) * static_cast<double>(v47::log2_exact(N));
        std::vector<float> work_re = orig_re, work_im = orig_im;

        const double scalar_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), total * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), total * sizeof(float));
            for (int b = 0; b < B; ++b) {
                v47::fft_1d_scalar_fp32(N, false, work_re.data() + b * N, work_im.data() + b * N);
            }
        }, 2, 7, 10);

        const double fast_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), total * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), total * sizeof(float));
            v47::fft_1d_batched_avx2_omp(fwd, B, work_re.data(), work_im.data());
        }, 3, 9, 20);

        const double scalar_gf = flops / (scalar_ms * 1e6);
        const double fast_gf   = flops / (fast_ms * 1e6);
        const double speedup   = scalar_ms / fast_ms;

        peak_gflops = std::max(peak_gflops, fast_gf);
        max_speedup = std::max(max_speedup, speedup);

        std::cout << "  [Batched_64x1024] "
                  << (ok ? "PASS" : "FAIL")
                  << " | scalar=" << std::fixed << std::setprecision(4) << scalar_ms << "ms (" << std::setprecision(2) << scalar_gf << " GF/s)"
                  << " | v47=" << std::setprecision(4) << fast_ms << "ms (" << std::setprecision(2) << fast_gf << " GF/s)"
                  << " | speedup=" << std::setprecision(2) << speedup << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << err_fp64
                  << " | pars=" << pars
                  << " | rt=" << rt_err << "\n";

        rows.push_back({"fft_1d_batched", "B64_N1024", "scalar_radix2_fp32", 1, N, B, scalar_ms, scalar_gf, 1.0, 0.0, -1.0, 0.0, 0.0, true});
        rows.push_back({"fft_1d_batched", "B64_N1024", "v47_avx2_stockham", threads, N, B, fast_ms, fast_gf, speedup, err_fp64, -1.0, pars, rt_err, ok});
    }

    // ------------------------------------------------------------------------
    // 3) 2D FFT Benchmark: 256 x 256
    // ------------------------------------------------------------------------
    double fft2d_gflops = 0.0;
    double fft2d_speedup = 0.0;
    {
        const int R = 256, C = 256;
        const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
        std::vector<float> orig_re, orig_im;
        fill_signal(total, 47256256, orig_re, orig_im);

        std::vector<double> ref_re(orig_re.begin(), orig_re.end());
        std::vector<double> ref_im(orig_im.begin(), orig_im.end());
        v47::fft_2d_ref_fp64(R, C, false, ref_re.data(), ref_im.data());

        v47::FftPlan1D fwd, inv;
        fwd.init(C, false);
        inv.init(C, true);

        std::vector<float> fast_re = orig_re, fast_im = orig_im, tre, tim;
        v47::fft_2d_avx2_omp(fwd, fwd, fast_re.data(), fast_im.data(), tre, tim);

        size_t bad = 0;
        const double err_fp64 = max_complex_err_fp64(total, fast_re.data(), fast_im.data(), ref_re.data(), ref_im.data(), &bad);
        const double pars = v47::parseval_relative_error(total, orig_re.data(), orig_im.data(), fast_re.data(), fast_im.data());

        v47::fft_2d_avx2_omp(inv, inv, fast_re.data(), fast_im.data(), tre, tim);
        const double rt_err = max_complex_err_fp32(total, fast_re.data(), fast_im.data(), orig_re.data(), orig_im.data(), &bad);

        const double fwd_tol = 1e-4 * std::sqrt(static_cast<double>(total));
        const bool ok = (bad == 0) && (err_fp64 < fwd_tol) && (pars < 1e-6) && (rt_err < 1e-5);
        if (!ok) all_ok = false;

        worst_fp64_err = std::max(worst_fp64_err, err_fp64);
        worst_parseval = std::max(worst_parseval, pars);
        worst_roundtrip = std::max(worst_roundtrip, rt_err);

        const double flops = 5.0 * static_cast<double>(total) * static_cast<double>(v47::log2_exact(R) + v47::log2_exact(C));
        std::vector<float> work_re = orig_re, work_im = orig_im;

        const double scalar_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), total * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), total * sizeof(float));
            v47::fft_2d_scalar_fp32(R, C, false, work_re.data(), work_im.data());
        }, 2, 7, 6);

        const double fast_ms = benchmark_median_ms([&]() {
            std::memcpy(work_re.data(), orig_re.data(), total * sizeof(float));
            std::memcpy(work_im.data(), orig_im.data(), total * sizeof(float));
            v47::fft_2d_avx2_omp(fwd, fwd, work_re.data(), work_im.data(), tre, tim);
        }, 3, 9, 15);

        const double scalar_gf = flops / (scalar_ms * 1e6);
        const double fast_gf   = flops / (fast_ms * 1e6);
        const double speedup   = scalar_ms / fast_ms;

        fft2d_gflops = fast_gf;
        fft2d_speedup = speedup;
        peak_gflops = std::max(peak_gflops, fast_gf);
        max_speedup = std::max(max_speedup, speedup);

        std::cout << "  [2D_256x256] "
                  << (ok ? "PASS" : "FAIL")
                  << " | scalar=" << std::fixed << std::setprecision(4) << scalar_ms << "ms (" << std::setprecision(2) << scalar_gf << " GF/s)"
                  << " | v47=" << std::setprecision(4) << fast_ms << "ms (" << std::setprecision(2) << fast_gf << " GF/s)"
                  << " | speedup=" << std::setprecision(2) << speedup << "x"
                  << " | err=" << std::scientific << std::setprecision(2) << err_fp64
                  << " | pars=" << pars
                  << " | rt=" << rt_err << "\n";

        rows.push_back({"fft_2d", "2D_256x256", "scalar_radix2_fp32", 1, R * C, 1, scalar_ms, scalar_gf, 1.0, 0.0, -1.0, 0.0, 0.0, true});
        rows.push_back({"fft_2d", "2D_256x256", "v47_avx2_stockham", threads, R * C, 1, fast_ms, fast_gf, speedup, err_fp64, -1.0, pars, rt_err, ok});
    }

    // Write JSON report
    std::ofstream f(out_json);
    f << "{\n";
    f << "  \"kernel\": \"v47_avx2_fft\",\n";
    f << "  \"architecture\": \"AVX2+FMA+OpenMP Radix-2/4 Stockham Auto-Sort 1D & 2D Spectral FFT (SoA re/im)\",\n";
    f << "  \"threads\": " << threads << ",\n";
    f << "  \"all_ok\": " << (all_ok ? "true" : "false") << ",\n";
    f << "  \"all_verified\": " << (all_ok ? "true" : "false") << ",\n";
    f << "  \"n1024_dft_fp64_max_abs_err\": " << std::scientific << std::setprecision(3) << n1024_dft_err << ",\n";
    f << "  \"worst_fp64_max_abs_err\": " << worst_fp64_err << ",\n";
    f << "  \"worst_parseval_rel_err\": " << worst_parseval << ",\n";
    f << "  \"worst_roundtrip_max_abs_err\": " << worst_roundtrip << ",\n";
    f << "  \"summary\": {\n";
    f << "    \"peak_gflops\": " << std::fixed << std::setprecision(2) << peak_gflops << ",\n";
    f << "    \"max_speedup_vs_scalar\": " << std::setprecision(2) << max_speedup << ",\n";
    f << "    \"fft2d_256x256_gflops\": " << std::setprecision(2) << fft2d_gflops << ",\n";
    f << "    \"fft2d_256x256_speedup_vs_scalar\": " << std::setprecision(2) << fft2d_speedup << ",\n";
    f << "    \"worst_parseval_rel_err\": " << std::scientific << std::setprecision(3) << worst_parseval << ",\n";
    f << "    \"worst_roundtrip_max_abs_err\": " << worst_roundtrip << "\n";
    f << "  },\n";
    f << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        f << "    {"
          << "\"workload\":\"" << r.workload << "\","
          << "\"split\":\"spectral\","
          << "\"shape\":\"" << r.shape << "\","
          << "\"impl\":\"" << r.impl << "\","
          << "\"threads\":" << r.threads << ","
          << "\"N\":" << r.N << ","
          << "\"batch\":" << r.batch << ","
          << "\"median_ms\":" << std::fixed << std::setprecision(4) << r.median_ms << ","
          << "\"gflops\":" << std::setprecision(2) << r.gflops << ","
          << "\"speedup_vs_scalar\":" << std::setprecision(3) << r.speedup_vs_scalar << ","
          << "\"max_abs_err\":" << std::scientific << std::setprecision(3) << r.max_abs_err_vs_fp64 << ","
          << "\"parseval_rel_err\":" << r.parseval_rel_err << ","
          << "\"roundtrip_max_abs_err\":" << r.roundtrip_max_abs_err << ","
          << "\"verified\":" << (r.verified ? "true" : "false")
          << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
    f.close();

    std::cout << "  -> Wrote " << out_json << " (all_ok=" << (all_ok ? "true" : "false") << ")\n";
    return all_ok ? 0 : 1;
}
