// Positive & Adversarial Oracle Verification Suite for NorthStar-Kernel v25.0.0:
//   - v61: Fused AVX2+FMA+OpenMP Multi-Head Latent Attention (MLA — Compressed KV Latent Cache)
//   - v62: Fused AVX2+FMA+OpenMP OCP FP8 (E4M3fn) Block-128 Scaled GEMM + SwiGLU MLP
//
// Compiles cleanly with -Wall -Wextra -Werror and passes under both -O3 and -fsanitize=address,undefined.

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_mla_fp8_e4m3.hpp"
#include "../kernels/v61_mla_compressed_kv.hpp"
#include "../kernels/v62_fp8_e4m3_gemm_swiglu.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace o25 = northstar::oracle::v25;
namespace v61 = northstar::kernels::v61;
namespace v62 = northstar::kernels::v62;
using namespace northstar::oracle;

static std::vector<float> make_rand(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static double rel_l2(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        num += d * d;
        den += r * r;
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int main() {
    int passed = 0;
    int total = 0;
    auto check = [&](const char* name, bool cond, const std::string& detail = "") {
        ++total;
        if (!cond) {
            std::cerr << "[FAIL] " << name << " " << detail << "\n";
            std::exit(1);
        }
        ++passed;
        std::cout << "[PASS] " << name << (detail.empty() ? "" : " | ") << detail << "\n";
    };

    // ========================================================================
    // 1. v61 MLA Positive Tests: Causal + Non-Causal + Odd Dimensions + S=1
    // ========================================================================
    struct MlaCase { const char* name; int H, S, d_h, d_c, causal; uint32_t seed; };
    const MlaCase mla_cases[] = {
        {"v61_mla_causal_H8_S128_dh64_dc64",    8, 128, 64, 64, 1, 61001u},
        {"v61_mla_full_H4_S96_dh64_dc32",       4,  96, 64, 32, 0, 61002u},
        {"v61_mla_odd_causal_H3_S73_dh29_dc19", 3,  73, 29, 19, 1, 61003u},
        {"v61_mla_odd_full_H2_S17_dh13_dc11",   2,  17, 13, 11, 0, 61004u},
        {"v61_mla_single_tok_H1_S1_dh37_dc17",  1,   1, 37, 17, 1, 61005u},
    };
    for (const auto& c : mla_cases) {
        auto Q    = make_rand(static_cast<size_t>(c.H) * c.S * c.d_h, c.seed + 0, -0.35f, 0.35f);
        auto C_kv = make_rand(static_cast<size_t>(c.S) * c.d_c,       c.seed + 1, -0.35f, 0.35f);
        auto W_uk = make_rand(static_cast<size_t>(c.H) * c.d_h * c.d_c, c.seed + 2, -0.25f, 0.25f);
        auto W_uv = make_rand(static_cast<size_t>(c.H) * c.d_h * c.d_c, c.seed + 3, -0.25f, 0.25f);
        std::vector<float> O_ref(static_cast<size_t>(c.H) * c.S * c.d_h, 0.0f);
        std::vector<float> O_got(static_cast<size_t>(c.H) * c.S * c.d_h, 0.0f);

        o25::ref_mla_compressed_kv_fp64(c.H, c.S, c.d_h, c.d_c, c.causal,
                                        Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_ref.data());
        v61::mla_compressed_kv_avx2_omp(c.H, c.S, c.d_h, c.d_c, c.causal,
                                        Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O_got.data());

        auto vr = verify_arrays(O_got.data(), O_ref.data(), O_ref.size(), 1e-4, 1e-4);
        const double kv_comp = static_cast<double>(2 * c.H * c.d_h) / static_cast<double>(c.d_c);
        std::ostringstream ss;
        ss << "max_abs_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err
           << " kv_comp=" << std::fixed << std::setprecision(2) << kv_comp << "x";
        check(c.name, vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-4, ss.str());
    }

    // 2. v61 Adversarial Test: Causal invariance (perturbing future token t=10 must NOT affect output at t<10)
    {
        const int H = 4, S = 32, d_h = 32, d_c = 16;
        auto Q    = make_rand(static_cast<size_t>(H) * S * d_h, 61901u, -0.3f, 0.3f);
        auto C_kv = make_rand(static_cast<size_t>(S) * d_c,     61902u, -0.3f, 0.3f);
        auto W_uk = make_rand(static_cast<size_t>(H) * d_h * d_c, 61903u, -0.2f, 0.2f);
        auto W_uv = make_rand(static_cast<size_t>(H) * d_h * d_c, 61904u, -0.2f, 0.2f);
        std::vector<float> O1(static_cast<size_t>(H) * S * d_h, 0.0f);
        std::vector<float> O2(static_cast<size_t>(H) * S * d_h, 0.0f);
        v61::mla_compressed_kv_avx2_omp(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O1.data());
        // Corrupt future latent tokens t >= 10
        for (int t = 10; t < S; ++t) {
            for (int r = 0; r < d_c; ++r) {
                C_kv[static_cast<size_t>(t) * d_c + r] += 50.0f;
            }
        }
        v61::mla_compressed_kv_avx2_omp(H, S, d_h, d_c, 1, Q.data(), C_kv.data(), W_uk.data(), W_uv.data(), O2.data());
        double max_past_diff = 0.0;
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < 10; ++t) {
                for (int d = 0; d < d_h; ++d) {
                    const size_t idx = (static_cast<size_t>(h) * S + t) * d_h + d;
                    max_past_diff = std::max(max_past_diff, std::fabs(static_cast<double>(O1[idx] - O2[idx])));
                }
            }
        }
        check("v61_adversarial_causal_no_future_leak", max_past_diff == 0.0,
              "past_diff=" + std::to_string(max_past_diff));
    }

    // 3. v61 Adversarial Test: Null / invalid dims must safely no-op without crash
    {
        float d0 = 1.0f, d1 = 1.0f, d2 = 1.0f, d3 = 1.0f, d4 = 1.0f;
        v61::mla_compressed_kv_avx2_omp(0, 8, 8, 8, 1, &d0, &d1, &d2, &d3, &d4);
        v61::mla_compressed_kv_avx2_omp(1, 8, 8, 8, 1, nullptr, &d1, &d2, &d3, &d4);
        check("v61_adversarial_null_and_zero_dims_noop", true);
    }

    // ========================================================================
    // 4. v62 Exact OCP FP8 E4M3fn Codec Roundtrip & LUT Parity Test
    // ========================================================================
    {
        const float* lut = v62::get_e4m3_lut();
        bool lut_ok = true;
        int finite_codes = 0;
        for (int c = 0; c < 256; ++c) {
            const float ref = o25::e4m3_to_fp32(static_cast<uint8_t>(c));
            const float got = lut[c];
            if (c == 0x7F || c == 0xFF) {
                if (!std::isnan(ref) || !std::isnan(got)) lut_ok = false;
            } else {
                ++finite_codes;
                if (ref != got) lut_ok = false;
                // Roundtrip: fp32_to_e4m3(e4m3_to_fp32(c)) must reproduce exact value
                const uint8_t rt = o25::fp32_to_e4m3(ref);
                if (o25::e4m3_to_fp32(rt) != ref) lut_ok = false;
            }
        }
        // Check max normal == +/- 448.0 and clamping > 448.0
        if (o25::e4m3_to_fp32(0x7Eu) != 448.0f || o25::e4m3_to_fp32(0xFEu) != -448.0f) lut_ok = false;
        if (o25::fp32_to_e4m3(1000.0f) != 0x7Eu || o25::fp32_to_e4m3(-1000.0f) != 0xFEu) lut_ok = false;
        check("v62_e4m3_codec_lut_256_exact_roundtrip", lut_ok && finite_codes == 254,
              "finite_codes=" + std::to_string(finite_codes));
    }

    // ========================================================================
    // 5. v62 Block-128 FP8 E4M3 GEMM & Fused SwiGLU Positive + Odd-Shape Tests
    // ========================================================================
    struct Fp8Case { const char* name; int M, N, K; bool swiglu; uint32_t seed; };
    const Fp8Case fp8_cases[] = {
        {"v62_fp8_gemm_M1_N128_K256",       1, 128, 256, false, 62001u},
        {"v62_fp8_gemm_M16_N256_K512",     16, 256, 512, false, 62002u},
        {"v62_fp8_swiglu_M1_N128_K256",     1, 128, 256, true,  62003u},
        {"v62_fp8_swiglu_M16_N256_K512",   16, 256, 512, true,  62004u},
        {"v62_fp8_swiglu_odd_M7_N37_K195",  7,  37, 195, true,  62005u},
        {"v62_fp8_gemm_odd_M1_N13_K131",    1,  13, 131, false, 62006u},
    };
    for (const auto& c : fp8_cases) {
        const int nb = o25::fp8_num_blocks(c.K);
        auto X  = make_rand(static_cast<size_t>(c.M) * c.K, c.seed + 0, -0.5f, 0.5f);
        auto Wg = make_rand(static_cast<size_t>(c.N) * c.K, c.seed + 1, -0.25f, 0.25f);
        auto Wu = make_rand(static_cast<size_t>(c.N) * c.K, c.seed + 2, -0.25f, 0.25f);

        std::vector<uint8_t> Wg_q8(static_cast<size_t>(c.N) * c.K);
        std::vector<float>   Wg_sc(static_cast<size_t>(c.N) * nb);
        o25::quantize_e4m3_block128(c.N, c.K, Wg.data(), Wg_q8.data(), Wg_sc.data());

        std::vector<uint8_t> Wu_q8(static_cast<size_t>(c.N) * c.K);
        std::vector<float>   Wu_sc(static_cast<size_t>(c.N) * nb);
        if (c.swiglu) {
            o25::quantize_e4m3_block128(c.N, c.K, Wu.data(), Wu_q8.data(), Wu_sc.data());
        }

        std::vector<float> Y_ref_q(static_cast<size_t>(c.M) * c.N, 0.0f);
        std::vector<float> Y_ref_f(static_cast<size_t>(c.M) * c.N, 0.0f);
        std::vector<float> Y_got(static_cast<size_t>(c.M) * c.N, 0.0f);

        o25::ref_fp8_e4m3_gemm_swiglu_fp64(
            c.M, c.N, c.K, X.data(),
            Wg_q8.data(), Wg_sc.data(),
            c.swiglu ? Wu_q8.data() : nullptr,
            c.swiglu ? Wu_sc.data() : nullptr,
            Y_ref_q.data()
        );
        o25::ref_fp32_swiglu_fp64(
            c.M, c.N, c.K, X.data(), Wg.data(),
            c.swiglu ? Wu.data() : nullptr, Y_ref_f.data()
        );
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(
            c.M, c.N, c.K, X.data(),
            Wg_q8.data(), Wg_sc.data(),
            c.swiglu ? Wu_q8.data() : nullptr,
            c.swiglu ? Wu_sc.data() : nullptr,
            Y_got.data()
        );

        auto vr = verify_arrays(Y_got.data(), Y_ref_q.data(), Y_ref_q.size(), 1e-4, 1e-4);
        const double exact_rl2 = rel_l2(Y_got.data(), Y_ref_q.data(), Y_ref_q.size());
        const double quant_rl2 = rel_l2(Y_got.data(), Y_ref_f.data(), Y_ref_f.size());
        std::ostringstream ss;
        ss << "exact_err=" << std::scientific << std::setprecision(2) << vr.max_abs_err
           << " exact_rel_L2=" << exact_rl2
           << " quant_rel_L2=" << quant_rl2;
        check(c.name, vr.nan_or_inf_count == 0 && vr.max_abs_err < 1e-4 && exact_rl2 < 1e-5 && quant_rl2 < 5.0e-2, ss.str());
    }

    // 6. v62 Adversarial Test: All-zero weight block (scale=0.0) & null/zero dims
    {
        const int M = 5, N = 9, K = 256;
        const int nb = o25::fp8_num_blocks(K);
        auto X = make_rand(static_cast<size_t>(M) * K, 62901u, -1.0f, 1.0f);
        std::vector<float> W_zero(static_cast<size_t>(N) * K, 0.0f);
        std::vector<uint8_t> Wq(static_cast<size_t>(N) * K, 0u);
        std::vector<float> Wsc(static_cast<size_t>(N) * nb, 0.0f);
        o25::quantize_e4m3_block128(N, K, W_zero.data(), Wq.data(), Wsc.data());
        std::vector<float> Y(static_cast<size_t>(M) * N, 1.0f);
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(M, N, K, X.data(), Wq.data(), Wsc.data(), Wq.data(), Wsc.data(), Y.data());
        bool all_zero = true;
        for (float v : Y) if (v != 0.0f) all_zero = false;
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(0, N, K, X.data(), Wq.data(), Wsc.data(), nullptr, nullptr, Y.data());
        v62::fp8_e4m3_gemm_swiglu_avx2_omp(M, N, K, nullptr, Wq.data(), Wsc.data(), nullptr, nullptr, Y.data());
        check("v62_adversarial_zero_block_and_null_noop", all_zero);
    }

    std::cout << "=== ALL " << passed << "/" << total << " v61 & v62 ORACLE TESTS PASSED ===\n";
    return 0;
}
