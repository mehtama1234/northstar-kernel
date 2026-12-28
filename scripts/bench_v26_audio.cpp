// Benchmark & strict FP64 verification harness for NorthStar-Kernel v9.0 Track 1:
//   Whisper / Speech AI Front-End Pipeline (v26_whisper_audio)
//   30s 16kHz audio (480,000 samples) -> 3,000 STFT frames -> 80-bin Log-Mel [80, 3000]
//   -> Conv1D+GELU Stem 1 (80 -> 384, k=3, pad=1, s=1) -> [384, 3000]
//   -> Conv1D+GELU Stem 2 (384 -> 384, k=3, pad=1, s=2) -> [384, 1500] (1,500 audio tokens)
//
// Verifies EVERY stage against exact FP64 references:
//   max_abs_err < 1e-4, NRMSE < 1e-5, zero NaN/Inf.

#include "../oracle/oracle_audio.hpp"
#include "../kernels/v26_whisper_audio.hpp"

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

using namespace northstar::oracle;
using namespace northstar::kernels::v26;

struct StageResult {
    std::string stage;
    double scalar_ms;
    double v26_ms;
    double speedup;
    double max_abs_err;
    double nrmse;
    int64_t nan_or_inf;
    bool passed;
};

template <typename Fn>
static double measure_median_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void eval_accuracy(
    const std::vector<float>& cand,
    const std::vector<float>& ref,
    double max_abs_tol,
    double nrmse_tol,
    double& out_max_abs,
    double& out_nrmse,
    int64_t& out_nan_inf,
    bool& out_passed
) {
    auto vr = verify_arrays(cand.data(), ref.data(), ref.size(), max_abs_tol, 1.0);
    double sq_ref = 0.0;
    for (float x : ref) sq_ref += static_cast<double>(x) * static_cast<double>(x);
    double rms_ref = std::sqrt(sq_ref / static_cast<double>(ref.size()));
    out_max_abs = vr.max_abs_err;
    out_nrmse = (rms_ref > 1e-12) ? (vr.rmse / rms_ref) : vr.rmse;
    out_nan_inf = vr.nan_or_inf_count;
    out_passed = (out_nan_inf == 0) && (out_max_abs < max_abs_tol) && (out_nrmse < nrmse_tol);
}

int main() {
    constexpr int N_SAMPLES = WHISPER_N_SAMPLES; // 480,000 (30s @ 16kHz)
    constexpr int N_WIN     = WHISPER_N_WIN;     // 400
    constexpr int N_FFT     = WHISPER_N_FFT;     // 512
    constexpr int HOP       = WHISPER_HOP;       // 160
    constexpr int N_FRAMES  = WHISPER_N_FRAMES;  // 3000
    constexpr int N_MELS    = WHISPER_N_MELS;    // 80
    constexpr int D_MODEL   = 384;               // Whisper-tiny/base hidden dim
    constexpr int T_OUT2    = N_FRAMES / 2;      // 1500 audio tokens

    constexpr double MAX_ABS_TOL = 1e-4;
    constexpr double NRMSE_TOL   = 1e-5;

    const int threads = omp_get_max_threads();

    // 1. Generate deterministic speech-like 30s 16kHz audio waveform
    std::mt19937 rng(20261228);
    std::normal_distribution<float> noise_dist(0.0f, 0.05f);
    std::vector<float> audio(static_cast<size_t>(N_SAMPLES));
    for (int i = 0; i < N_SAMPLES; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(WHISPER_SAMPLE_RATE);
        // Formant-like multi-tone speech envelope + broadband noise across 0..8kHz
        const double env = 0.6 + 0.4 * std::sin(2.0 * WHISPER_PI * 3.0 * t);
        const double sig = 0.35 * std::sin(2.0 * WHISPER_PI * (180.0 + 40.0 * std::sin(2.0 * WHISPER_PI * 0.5 * t)) * t)
                         + 0.25 * std::sin(2.0 * WHISPER_PI * 820.0 * t)
                         + 0.18 * std::sin(2.0 * WHISPER_PI * 2150.0 * t)
                         + 0.12 * std::sin(2.0 * WHISPER_PI * 4600.0 * t);
        audio[i] = static_cast<float>(env * sig) + noise_dist(rng);
    }

    // 2. Build 80 x 257 Mel filterbank & Xavier-scaled Conv1D weights
    std::vector<float> mel_fb;
    build_mel_filterbank_fp32(N_MELS, N_FFT, WHISPER_SAMPLE_RATE, mel_fb);

    auto init_conv = [&](int c_in, int c_out, std::vector<float>& W, std::vector<float>& b) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(c_in * 3));
        std::normal_distribution<float> w_dist(0.0f, scale);
        std::normal_distribution<float> b_dist(0.0f, 0.02f);
        W.resize(static_cast<size_t>(c_out) * c_in * 3);
        b.resize(static_cast<size_t>(c_out));
        for (float& v : W) v = w_dist(rng);
        for (float& v : b) v = b_dist(rng);
    };

    std::vector<float> W1, b1, W2, b2;
    init_conv(N_MELS,  D_MODEL, W1, b1);
    init_conv(D_MODEL, D_MODEL, W2, b2);

    // Buffers for FP64 oracle, scalar FP32 baseline, and v26 AVX2+OMP
    std::vector<float> ref_mel(static_cast<size_t>(N_MELS) * N_FRAMES);
    std::vector<float> ref_h1(static_cast<size_t>(D_MODEL) * N_FRAMES);
    std::vector<float> ref_h2(static_cast<size_t>(D_MODEL) * T_OUT2);

    std::vector<float> base_mel(static_cast<size_t>(N_MELS) * N_FRAMES);
    std::vector<float> base_h1(static_cast<size_t>(D_MODEL) * N_FRAMES);
    std::vector<float> base_h2(static_cast<size_t>(D_MODEL) * T_OUT2);

    std::vector<float> v26_mel(static_cast<size_t>(N_MELS) * N_FRAMES);
    std::vector<float> v26_h1(static_cast<size_t>(D_MODEL) * N_FRAMES);
    std::vector<float> v26_h2(static_cast<size_t>(D_MODEL) * T_OUT2);

    std::cout << "=== NorthStar-Kernel v9.0 Track 1: Whisper 30s Audio Front-End ("
              << threads << "T AVX2+FMA+OpenMP) ===\n";
    std::cout << "Computing exact FP64 references...\n";

    // Exact FP64 references (per-stage and chained end-to-end)
    ref_log_mel_fp64(audio.data(), N_SAMPLES, mel_fb.data(), N_MELS, N_FRAMES, N_WIN, N_FFT, HOP, ref_mel.data());
    ref_conv1d_gelu_fp64(N_MELS, D_MODEL, N_FRAMES, 1, ref_mel.data(), W1.data(), b1.data(), ref_h1.data());
    ref_conv1d_gelu_fp64(D_MODEL, D_MODEL, N_FRAMES, 2, ref_h1.data(), W2.data(), b2.data(), ref_h2.data());

    std::vector<StageResult> stages;

    // -----------------------------------------------------------------------
    // Stage 1: log_mel_30s
    // -----------------------------------------------------------------------
    {
        StageResult sr{"log_mel_30s", 0, 0, 0, 0, 0, 0, false};
        sr.scalar_ms = measure_median_ms([&]() {
            baseline_log_mel_scalar_fp32(audio.data(), N_SAMPLES, mel_fb.data(), N_MELS, N_FRAMES, N_WIN, N_FFT, HOP, base_mel.data());
        }, 1, 3);
        sr.v26_ms = measure_median_ms([&]() {
            whisper_log_mel_avx2_omp(audio.data(), N_SAMPLES, mel_fb.data(), N_MELS, N_FRAMES, HOP, v26_mel.data());
        }, 3, 11);
        sr.speedup = sr.scalar_ms / sr.v26_ms;
        eval_accuracy(v26_mel, ref_mel, MAX_ABS_TOL, NRMSE_TOL, sr.max_abs_err, sr.nrmse, sr.nan_or_inf, sr.passed);
        stages.push_back(sr);
    }

    // -----------------------------------------------------------------------
    // Stage 2: conv1d_stem1_80_to_384 (input = exact ref_mel for isolated stage accuracy)
    // -----------------------------------------------------------------------
    {
        StageResult sr{"conv1d_stem1_80_to_384", 0, 0, 0, 0, 0, 0, false};
        sr.scalar_ms = measure_median_ms([&]() {
            baseline_conv1d_gelu_scalar_fp32(N_MELS, D_MODEL, N_FRAMES, 1, ref_mel.data(), W1.data(), b1.data(), base_h1.data());
        }, 1, 3);
        sr.v26_ms = measure_median_ms([&]() {
            whisper_conv1d_gelu_avx2_omp(N_MELS, D_MODEL, N_FRAMES, 1, ref_mel.data(), W1.data(), b1.data(), v26_h1.data());
        }, 3, 9);
        sr.speedup = sr.scalar_ms / sr.v26_ms;
        eval_accuracy(v26_h1, ref_h1, MAX_ABS_TOL, NRMSE_TOL, sr.max_abs_err, sr.nrmse, sr.nan_or_inf, sr.passed);
        stages.push_back(sr);
    }

    // -----------------------------------------------------------------------
    // Stage 3: conv1d_stem2_384_to_384_s2 (input = exact ref_h1 for isolated stage accuracy)
    // -----------------------------------------------------------------------
    {
        StageResult sr{"conv1d_stem2_384_to_384_s2", 0, 0, 0, 0, 0, 0, false};
        sr.scalar_ms = measure_median_ms([&]() {
            baseline_conv1d_gelu_scalar_fp32(D_MODEL, D_MODEL, N_FRAMES, 2, ref_h1.data(), W2.data(), b2.data(), base_h2.data());
        }, 1, 3);
        sr.v26_ms = measure_median_ms([&]() {
            whisper_conv1d_gelu_avx2_omp(D_MODEL, D_MODEL, N_FRAMES, 2, ref_h1.data(), W2.data(), b2.data(), v26_h2.data());
        }, 3, 9);
        sr.speedup = sr.scalar_ms / sr.v26_ms;
        eval_accuracy(v26_h2, ref_h2, MAX_ABS_TOL, NRMSE_TOL, sr.max_abs_err, sr.nrmse, sr.nan_or_inf, sr.passed);
        stages.push_back(sr);
    }

    // -----------------------------------------------------------------------
    // Stage 4: full_30s_frontend_total (chained end-to-end: audio -> 1,500 tokens)
    // -----------------------------------------------------------------------
    StageResult e2e{"full_30s_frontend_total", 0, 0, 0, 0, 0, 0, false};
    {
        e2e.scalar_ms = measure_median_ms([&]() {
            baseline_log_mel_scalar_fp32(audio.data(), N_SAMPLES, mel_fb.data(), N_MELS, N_FRAMES, N_WIN, N_FFT, HOP, base_mel.data());
            baseline_conv1d_gelu_scalar_fp32(N_MELS, D_MODEL, N_FRAMES, 1, base_mel.data(), W1.data(), b1.data(), base_h1.data());
            baseline_conv1d_gelu_scalar_fp32(D_MODEL, D_MODEL, N_FRAMES, 2, base_h1.data(), W2.data(), b2.data(), base_h2.data());
        }, 1, 3);

        e2e.v26_ms = measure_median_ms([&]() {
            whisper_log_mel_avx2_omp(audio.data(), N_SAMPLES, mel_fb.data(), N_MELS, N_FRAMES, HOP, v26_mel.data());
            whisper_conv1d_gelu_avx2_omp(N_MELS, D_MODEL, N_FRAMES, 1, v26_mel.data(), W1.data(), b1.data(), v26_h1.data());
            whisper_conv1d_gelu_avx2_omp(D_MODEL, D_MODEL, N_FRAMES, 2, v26_h1.data(), W2.data(), b2.data(), v26_h2.data());
        }, 3, 9);

        e2e.speedup = e2e.scalar_ms / e2e.v26_ms;
        eval_accuracy(v26_h2, ref_h2, MAX_ABS_TOL, NRMSE_TOL, e2e.max_abs_err, e2e.nrmse, e2e.nan_or_inf, e2e.passed);
        stages.push_back(e2e);
    }

    const double rtf_scalar = 30000.0 / e2e.scalar_ms;
    const double rtf_v26    = 30000.0 / e2e.v26_ms;

    bool all_passed = true;
    std::cout << "\n| Stage | Scalar FP32 (ms) | v26 4T AVX2 (ms) | Speedup | Max Abs Err | NRMSE | Status |\n";
    std::cout << "|---|---:|---:|---:|---:|---:|---|\n";
    for (const auto& s : stages) {
        all_passed = all_passed && s.passed;
        std::cout << "| " << s.stage
                  << " | " << std::fixed << std::setprecision(4) << s.scalar_ms
                  << " | " << std::fixed << std::setprecision(4) << s.v26_ms
                  << " | " << std::fixed << std::setprecision(2) << s.speedup << "x"
                  << " | " << std::scientific << std::setprecision(3) << s.max_abs_err
                  << " | " << std::scientific << std::setprecision(3) << s.nrmse
                  << " | " << (s.passed ? "PASS" : "FAIL") << " |\n";
    }
    std::cout << "\nReal-Time Factor (30,000 ms / total_ms): "
              << std::fixed << std::setprecision(2) << rtf_v26 << "x real-time"
              << " (scalar baseline: " << rtf_scalar << "x real-time)\n";
    std::cout << "All gates passed: " << (all_passed ? "YES" : "NO") << "\n";

    // Write JSON leaderboard
    const std::string json_path = "/home/antigravity/northstar-kernel/results/leaderboard_v26_audio_4t.json";
    std::ofstream jf(json_path);
    jf << "{\n";
    jf << "  \"track\": \"Track 1 — Whisper / Speech AI Front-End Pipeline (v26_whisper_audio)\",\n";
    jf << "  \"threads\": " << threads << ",\n";
    jf << "  \"audio_config\": {\n";
    jf << "    \"duration_sec\": " << WHISPER_AUDIO_SECS << ",\n";
    jf << "    \"sample_rate_hz\": " << WHISPER_SAMPLE_RATE << ",\n";
    jf << "    \"n_samples\": " << N_SAMPLES << ",\n";
    jf << "    \"n_win\": " << N_WIN << ",\n";
    jf << "    \"n_fft\": " << N_FFT << ",\n";
    jf << "    \"hop\": " << HOP << ",\n";
    jf << "    \"n_frames\": " << N_FRAMES << ",\n";
    jf << "    \"n_mels\": " << N_MELS << ",\n";
    jf << "    \"stem_dim\": " << D_MODEL << ",\n";
    jf << "    \"output_tokens\": " << T_OUT2 << "\n";
    jf << "  },\n";
    jf << "  \"tolerances\": {\"max_abs_err\": " << std::scientific << std::setprecision(2) << MAX_ABS_TOL
       << ", \"nrmse\": " << NRMSE_TOL << "},\n";
    jf << "  \"real_time_factor_v26\": " << std::fixed << std::setprecision(2) << rtf_v26 << ",\n";
    jf << "  \"real_time_factor_scalar\": " << std::fixed << std::setprecision(2) << rtf_scalar << ",\n";
    jf << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n";
    jf << "  \"stages\": [\n";
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto& s = stages[i];
        jf << "    {\"stage\":\"" << s.stage << "\""
           << ",\"scalar_ms\":" << std::fixed << std::setprecision(4) << s.scalar_ms
           << ",\"v26_ms\":" << std::fixed << std::setprecision(4) << s.v26_ms
           << ",\"speedup\":" << std::fixed << std::setprecision(2) << s.speedup
           << ",\"max_abs_err\":" << std::scientific << std::setprecision(3) << s.max_abs_err
           << ",\"nrmse\":" << std::scientific << std::setprecision(3) << s.nrmse
           << ",\"nan_or_inf\":" << s.nan_or_inf
           << ",\"passed\":" << (s.passed ? "true" : "false") << "}"
           << (i + 1 < stages.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    return all_passed ? 0 : 1;
}
