#include "oracle_ref.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace northstar::oracle;

int main() {
    // Test 1: Exact match passes
    {
        std::vector<float> ref = {1.0f, -2.5f, 0.0f, 100.0f};
        std::vector<float> cand = {1.0f, -2.5f, 0.0f, 100.0f};
        auto r = verify_arrays(cand.data(), ref.data(), ref.size(), 1e-3, 1e-4);
        assert(r.passed && r.max_abs_err == 0.0 && r.nan_or_inf_count == 0);
    }
    // Test 2: Single NaN MUST fail
    {
        std::vector<float> ref = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> cand = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f};
        auto r = verify_arrays(cand.data(), ref.data(), ref.size(), 1e-2, 1e-2);
        assert(!r.passed && r.nan_or_inf_count == 1);
    }
    // Test 3: Single Inf MUST fail
    {
        std::vector<float> ref = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> cand = {1.0f, 2.0f, std::numeric_limits<float>::infinity(), 4.0f};
        auto r = verify_arrays(cand.data(), ref.data(), ref.size(), 1e-2, 1e-2);
        assert(!r.passed && r.nan_or_inf_count == 1);
    }
    // Test 4: Subtle sign flip or 1% error MUST fail strict tolerance
    {
        std::vector<float> ref = {10.0f, 20.0f, 30.0f, 40.0f};
        std::vector<float> cand = {10.0f, 20.0f, 30.3f, 40.0f}; // 1% error on element 2
        auto r = verify_arrays(cand.data(), ref.data(), ref.size(), 1e-3, 1e-3);
        assert(!r.passed && r.max_abs_err > 0.29);
    }
    // Test 5: Q8_0 MatMul exact hand-calculated check
    {
        int M = 1, N = 1, K = 32;
        std::vector<float> X(32, 1.0f);
        Q8Block W{};
        W.scale = 0.5f;
        for (int i = 0; i < 32; ++i) W.qs[i] = 2; // each element = 1.0, sum = 32.0
        float Y = 0.0f;
        ref_q8_matmul(M, N, K, X.data(), &W, &Y);
        assert(std::abs(Y - 32.0f) < 1e-6f);
    }
    // Test 6: RMSNorm + SwiGLU exact hand-calculated check
    {
        int M = 1, D = 4;
        std::vector<float> X = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> W = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> G = {0.0f, 0.0f, 0.0f, 0.0f}; // silu(0) = 0
        std::vector<float> U = {5.0f, 5.0f, 5.0f, 5.0f};
        std::vector<float> Out(4, -1.0f);
        ref_rmsnorm_swiglu(M, D, X.data(), W.data(), G.data(), U.data(), Out.data(), 0.0f);
        for (float v : Out) assert(std::abs(v) < 1e-6f);
    }

    std::cout << "[PASS] All 6 adversarial oracle unit tests passed.\n";
    return 0;
}
