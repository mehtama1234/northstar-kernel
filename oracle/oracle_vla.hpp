#pragma once
// Exact FP64 reference oracle and naive scalar FP32 baseline for NorthStar-Kernel v10.0 Track 2:
//   Real-Time Physical AI / Vision-Language-Action (VLA) Diffusion Action-Chunking Control Head
//
// Pipeline per control tick (100 Hz hard deadline < 10 ms; 10 Hz deadline < 100 ms):
//   Inputs:
//     - vision_tokens     [196, 256]  (14x14 compressed ViT scene tokens)
//     - proprio           [14]        (7 joint positions + 7 joint velocities)
//     - action_chunk_init [16, 7]     (16-step x 7-DoF noisy trajectory = 112 dims)
//   Step 1: Proprio-conditioned attention-weighted pooling over 196 vision tokens -> ctx [256]
//   Step 2: 4-step Flow-Matching Action Denoiser (dt = 0.25):
//           inp = [action_chunk (112) || ctx (256) || proprio (14) || t_emb (18)] = 400
//           2-layer Q8_0 weight-quantized MLP with SiLU: 400 -> 512 -> 112
//           Euler update: action_chunk += dt * v_pred
//   Step 3: Hard Safety-Barrier Clamp:
//           Exact physical joint position limits [-2.8, +2.8] rad
//           Max inter-step joint velocity |a[t, j] - a[t-1, j]| <= 0.15 rad/step

#include "oracle_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace northstar::oracle::vla {

using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;
using northstar::oracle::VerifyResult;
using northstar::oracle::verify_arrays;

constexpr int   VLA_N_TOKENS          = 196;
constexpr int   VLA_D_MODEL           = 256;
constexpr int   VLA_PROPRIO_DIM       = 14;
constexpr int   VLA_CHUNK_STEPS       = 16;
constexpr int   VLA_ACTION_DOF        = 7;
constexpr int   VLA_ACTION_DIM        = VLA_CHUNK_STEPS * VLA_ACTION_DOF; // 112
constexpr int   VLA_TIME_DIM          = 18;
constexpr int   VLA_MLP_IN            = VLA_ACTION_DIM + VLA_D_MODEL + VLA_PROPRIO_DIM + VLA_TIME_DIM; // 400
constexpr int   VLA_MLP_IN_PAD        = 416; // 13 * 32 (trailing 16 zeros)
constexpr int   VLA_MLP_IN_BLOCKS     = VLA_MLP_IN_PAD / Q8_BLOCK_SIZE; // 13
constexpr int   VLA_MLP_HIDDEN        = 512;
constexpr int   VLA_MLP_HIDDEN_BLOCKS = VLA_MLP_HIDDEN / Q8_BLOCK_SIZE; // 16
constexpr int   VLA_MLP_OUT           = VLA_ACTION_DIM; // 112
constexpr int   VLA_FLOW_STEPS        = 4;
constexpr float VLA_FLOW_DT           = 0.25f;
constexpr float VLA_POS_LIMIT         = 2.8f;
constexpr float VLA_VEL_LIMIT         = 0.15f;

struct VlaWeights {
    // Step 1: Proprio -> Query projection [256, 14] + bias [256]
    std::vector<float>   W_q;
    std::vector<float>   b_q;
    // Step 2: 2-layer Q8_0 MLP: 400 (padded 416) -> 512 -> 112
    std::vector<Q8Block> W1_q8; // [512 * 13]
    std::vector<float>   b1;    // [512]
    std::vector<Q8Block> W2_q8; // [112 * 16]
    std::vector<float>   b2;    // [112]
};

struct SafetyCheckResult {
    int64_t pos_violations;
    int64_t vel_violations;
    int64_t total_violations;
    float   max_abs_pos;
    float   max_abs_vel;
};

// Quantize a single FP32 row of length K_valid into K_pad/32 Q8_0 blocks (zero-padding tail).
inline void quantize_row_q8(
    const float* src,
    int k_valid,
    int k_pad,
    Q8Block* dst_blocks
) {
    const int nb = k_pad / Q8_BLOCK_SIZE;
    for (int b = 0; b < nb; ++b) {
        float tmp[Q8_BLOCK_SIZE];
        float amax = 0.0f;
        for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
            int idx = b * Q8_BLOCK_SIZE + i;
            float v = (idx < k_valid) ? src[idx] : 0.0f;
            tmp[i] = v;
            float av = std::abs(v);
            if (av > amax) amax = av;
        }
        float scale = amax / 127.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_blocks[b].scale = scale;
        for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
            int q = static_cast<int>(std::lrint(tmp[i] * inv_scale));
            q = std::max(-127, std::min(127, q));
            dst_blocks[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

// Fourier sinusoidal time embedding [18] (9 sin + 9 cos frequencies)
inline void compute_time_embedding_fp64(double t, double* t_emb) {
    constexpr int HALF = VLA_TIME_DIM / 2; // 9
    constexpr double TWO_PI = 6.28318530717958647692;
    const double log_base = std::log(1000.0);
    for (int j = 0; j < HALF; ++j) {
        double freq = TWO_PI * std::exp(-log_base * static_cast<double>(j) / static_cast<double>(HALF - 1));
        double angle = t * freq;
        t_emb[2 * j + 0] = std::sin(angle);
        t_emb[2 * j + 1] = std::cos(angle);
    }
}

inline void compute_time_embedding_fp32(float t, float* t_emb) {
    constexpr int HALF = VLA_TIME_DIM / 2; // 9
    constexpr double TWO_PI = 6.28318530717958647692;
    const double log_base = std::log(1000.0);
    for (int j = 0; j < HALF; ++j) {
        double freq = TWO_PI * std::exp(-log_base * static_cast<double>(j) / static_cast<double>(HALF - 1));
        double angle = static_cast<double>(t) * freq;
        t_emb[2 * j + 0] = static_cast<float>(std::sin(angle));
        t_emb[2 * j + 1] = static_cast<float>(std::cos(angle));
    }
}

// ============================================================================
// 1. Exact FP64 Reference Oracle: ref_vla_action_chunk_fp64
// ============================================================================
inline void ref_vla_action_chunk_fp64(
    const float* vision_tokens,      // [196, 256]
    const float* proprio,            // [14]
    const float* action_chunk_init,  // [16, 7]
    const VlaWeights& w,
    float* action_chunk_out          // [16, 7]
) {
    // ------------------------------------------------------------------------
    // Step 1: Attention-weighted pooling over 196 vision tokens conditioned on proprio
    // ------------------------------------------------------------------------
    double q[VLA_D_MODEL];
    for (int d = 0; d < VLA_D_MODEL; ++d) {
        double acc = static_cast<double>(w.b_q[d]);
        const float* wq_row = w.W_q.data() + static_cast<size_t>(d) * VLA_PROPRIO_DIM;
        for (int p = 0; p < VLA_PROPRIO_DIM; ++p) {
            acc += static_cast<double>(wq_row[p]) * static_cast<double>(proprio[p]);
        }
        q[d] = acc;
    }

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(VLA_D_MODEL));
    double scores[VLA_N_TOKENS];
    double max_s = -1e300;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        const float* tok = vision_tokens + static_cast<size_t>(i) * VLA_D_MODEL;
        double dot = 0.0;
        for (int d = 0; d < VLA_D_MODEL; ++d) {
            dot += static_cast<double>(tok[d]) * q[d];
        }
        double s = dot * inv_sqrt_d;
        scores[i] = s;
        if (s > max_s) max_s = s;
    }

    double attn_w[VLA_N_TOKENS];
    double sum_exp = 0.0;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        double e = std::exp(scores[i] - max_s);
        attn_w[i] = e;
        sum_exp += e;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        attn_w[i] *= inv_sum;
    }

    double ctx[VLA_D_MODEL];
    for (int d = 0; d < VLA_D_MODEL; ++d) ctx[d] = 0.0;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        const float* tok = vision_tokens + static_cast<size_t>(i) * VLA_D_MODEL;
        const double wi = attn_w[i];
        for (int d = 0; d < VLA_D_MODEL; ++d) {
            ctx[d] += wi * static_cast<double>(tok[d]);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: 4-step Flow-Matching Action Denoiser (400 -> 512 SiLU -> 112)
    // ------------------------------------------------------------------------
    double inp[VLA_MLP_IN_PAD];
    for (int i = 0; i < VLA_ACTION_DIM; ++i) {
        inp[i] = static_cast<double>(action_chunk_init[i]);
    }
    for (int d = 0; d < VLA_D_MODEL; ++d) {
        inp[VLA_ACTION_DIM + d] = ctx[d];
    }
    for (int p = 0; p < VLA_PROPRIO_DIM; ++p) {
        inp[VLA_ACTION_DIM + VLA_D_MODEL + p] = static_cast<double>(proprio[p]);
    }
    for (int i = VLA_MLP_IN; i < VLA_MLP_IN_PAD; ++i) {
        inp[i] = 0.0;
    }

    double hidden[VLA_MLP_HIDDEN];
    constexpr double dt = static_cast<double>(VLA_FLOW_DT);

    for (int step = 0; step < VLA_FLOW_STEPS; ++step) {
        double t = static_cast<double>(step) * dt;
        compute_time_embedding_fp64(t, inp + VLA_ACTION_DIM + VLA_D_MODEL + VLA_PROPRIO_DIM);

        // Layer 1: [512, 416_q8] @ inp + b1 -> SiLU
        for (int h = 0; h < VLA_MLP_HIDDEN; ++h) {
            const Q8Block* wrow = w.W1_q8.data() + static_cast<size_t>(h) * VLA_MLP_IN_BLOCKS;
            double acc = static_cast<double>(w.b1[h]);
            for (int b = 0; b < VLA_MLP_IN_BLOCKS; ++b) {
                const double s = static_cast<double>(wrow[b].scale);
                const int8_t* qs = wrow[b].qs;
                const double* xb = inp + b * Q8_BLOCK_SIZE;
                double bsum = 0.0;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    bsum += xb[i] * static_cast<double>(qs[i]);
                }
                acc += bsum * s;
            }
            // SiLU(z) = z / (1 + exp(-z))
            hidden[h] = acc / (1.0 + std::exp(-acc));
        }

        // Layer 2: [112, 512_q8] @ hidden + b2 -> Euler update action += dt * v_pred
        for (int o = 0; o < VLA_MLP_OUT; ++o) {
            const Q8Block* wrow = w.W2_q8.data() + static_cast<size_t>(o) * VLA_MLP_HIDDEN_BLOCKS;
            double acc = static_cast<double>(w.b2[o]);
            for (int b = 0; b < VLA_MLP_HIDDEN_BLOCKS; ++b) {
                const double s = static_cast<double>(wrow[b].scale);
                const int8_t* qs = wrow[b].qs;
                const double* hb = hidden + b * Q8_BLOCK_SIZE;
                double bsum = 0.0;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    bsum += hb[i] * static_cast<double>(qs[i]);
                }
                acc += bsum * s;
            }
            inp[o] += dt * acc;
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: Hard Safety-Barrier Clamp (pos in [-2.8, +2.8], |a[t]-a[t-1]| <= 0.15)
    // ------------------------------------------------------------------------
    constexpr double pos_lim = static_cast<double>(VLA_POS_LIMIT);
    constexpr double vel_lim = static_cast<double>(VLA_VEL_LIMIT);

    double prev[VLA_ACTION_DOF];
    for (int j = 0; j < VLA_ACTION_DOF; ++j) {
        double v = std::max(-pos_lim, std::min(pos_lim, inp[j]));
        prev[j] = v;
        action_chunk_out[j] = static_cast<float>(v);
    }
    for (int t = 1; t < VLA_CHUNK_STEPS; ++t) {
        for (int j = 0; j < VLA_ACTION_DOF; ++j) {
            double raw = inp[t * VLA_ACTION_DOF + j];
            double delta = std::max(-vel_lim, std::min(vel_lim, raw - prev[j]));
            double clamped = std::max(-pos_lim, std::min(pos_lim, prev[j] + delta));
            prev[j] = clamped;
            action_chunk_out[t * VLA_ACTION_DOF + j] = static_cast<float>(clamped);
        }
    }
}

// ============================================================================
// 2. Naive Scalar FP32 Control-Loop Baseline (Single-Threaded, No AVX2/OMP)
// ============================================================================
inline void baseline_vla_scalar_fp32(
    const float* vision_tokens,      // [196, 256]
    const float* proprio,            // [14]
    const float* action_chunk_init,  // [16, 7]
    const VlaWeights& w,
    float* action_chunk_out          // [16, 7]
) {
    // Step 1: Attention-weighted pooling
    float q[VLA_D_MODEL];
    for (int d = 0; d < VLA_D_MODEL; ++d) {
        float acc = w.b_q[d];
        const float* wq_row = w.W_q.data() + static_cast<size_t>(d) * VLA_PROPRIO_DIM;
        for (int p = 0; p < VLA_PROPRIO_DIM; ++p) {
            acc += wq_row[p] * proprio[p];
        }
        q[d] = acc;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(VLA_D_MODEL));
    float scores[VLA_N_TOKENS];
    float max_s = -1e30f;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        const float* tok = vision_tokens + static_cast<size_t>(i) * VLA_D_MODEL;
        float dot = 0.0f;
        for (int d = 0; d < VLA_D_MODEL; ++d) {
            dot += tok[d] * q[d];
        }
        float s = dot * inv_sqrt_d;
        scores[i] = s;
        if (s > max_s) max_s = s;
    }

    float attn_w[VLA_N_TOKENS];
    float sum_exp = 0.0f;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        float e = std::exp(scores[i] - max_s);
        attn_w[i] = e;
        sum_exp += e;
    }
    const float inv_sum = 1.0f / sum_exp;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        attn_w[i] *= inv_sum;
    }

    float inp[VLA_MLP_IN_PAD];
    std::memcpy(inp, action_chunk_init, VLA_ACTION_DIM * sizeof(float));
    float* ctx = inp + VLA_ACTION_DIM;
    for (int d = 0; d < VLA_D_MODEL; ++d) ctx[d] = 0.0f;
    for (int i = 0; i < VLA_N_TOKENS; ++i) {
        const float* tok = vision_tokens + static_cast<size_t>(i) * VLA_D_MODEL;
        const float wi = attn_w[i];
        for (int d = 0; d < VLA_D_MODEL; ++d) {
            ctx[d] += wi * tok[d];
        }
    }
    std::memcpy(inp + VLA_ACTION_DIM + VLA_D_MODEL, proprio, VLA_PROPRIO_DIM * sizeof(float));
    for (int i = VLA_MLP_IN; i < VLA_MLP_IN_PAD; ++i) inp[i] = 0.0f;

    // Step 2: 4-step Flow-Matching Action Denoiser
    float hidden[VLA_MLP_HIDDEN];
    for (int step = 0; step < VLA_FLOW_STEPS; ++step) {
        float t = static_cast<float>(step) * VLA_FLOW_DT;
        compute_time_embedding_fp32(t, inp + VLA_ACTION_DIM + VLA_D_MODEL + VLA_PROPRIO_DIM);

        for (int h = 0; h < VLA_MLP_HIDDEN; ++h) {
            const Q8Block* wrow = w.W1_q8.data() + static_cast<size_t>(h) * VLA_MLP_IN_BLOCKS;
            float acc = w.b1[h];
            for (int b = 0; b < VLA_MLP_IN_BLOCKS; ++b) {
                const float s = wrow[b].scale;
                const int8_t* qs = wrow[b].qs;
                const float* xb = inp + b * Q8_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    bsum += xb[i] * static_cast<float>(qs[i]);
                }
                acc += bsum * s;
            }
            hidden[h] = acc / (1.0f + std::exp(-acc));
        }

        for (int o = 0; o < VLA_MLP_OUT; ++o) {
            const Q8Block* wrow = w.W2_q8.data() + static_cast<size_t>(o) * VLA_MLP_HIDDEN_BLOCKS;
            float acc = w.b2[o];
            for (int b = 0; b < VLA_MLP_HIDDEN_BLOCKS; ++b) {
                const float s = wrow[b].scale;
                const int8_t* qs = wrow[b].qs;
                const float* hb = hidden + b * Q8_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                    bsum += hb[i] * static_cast<float>(qs[i]);
                }
                acc += bsum * s;
            }
            inp[o] += VLA_FLOW_DT * acc;
        }
    }

    // Step 3: Hard Safety-Barrier Clamp
    float prev[VLA_ACTION_DOF];
    for (int j = 0; j < VLA_ACTION_DOF; ++j) {
        float v = std::max(-VLA_POS_LIMIT, std::min(VLA_POS_LIMIT, inp[j]));
        prev[j] = v;
        action_chunk_out[j] = v;
    }
    for (int t = 1; t < VLA_CHUNK_STEPS; ++t) {
        for (int j = 0; j < VLA_ACTION_DOF; ++j) {
            float raw = inp[t * VLA_ACTION_DOF + j];
            float delta = std::max(-VLA_VEL_LIMIT, std::min(VLA_VEL_LIMIT, raw - prev[j]));
            float clamped = std::max(-VLA_POS_LIMIT, std::min(VLA_POS_LIMIT, prev[j] + delta));
            prev[j] = clamped;
            action_chunk_out[t * VLA_ACTION_DOF + j] = clamped;
        }
    }
}

// ============================================================================
// 3. Hard Safety-Barrier Verifier
// ============================================================================
inline SafetyCheckResult check_safety_barrier(
    const float* action_chunk,
    float pos_limit = VLA_POS_LIMIT,
    float vel_limit = VLA_VEL_LIMIT
) {
    SafetyCheckResult res{0, 0, 0, 0.0f, 0.0f};
    constexpr float fp32_eps = 1e-6f;
    for (int t = 0; t < VLA_CHUNK_STEPS; ++t) {
        for (int j = 0; j < VLA_ACTION_DOF; ++j) {
            float a = action_chunk[t * VLA_ACTION_DOF + j];
            float abs_a = std::abs(a);
            if (abs_a > res.max_abs_pos) res.max_abs_pos = abs_a;
            if (!std::isfinite(a) || abs_a > pos_limit + fp32_eps) {
                res.pos_violations++;
            }
            if (t > 0) {
                float prev = action_chunk[(t - 1) * VLA_ACTION_DOF + j];
                float abs_v = std::abs(a - prev);
                if (abs_v > res.max_abs_vel) res.max_abs_vel = abs_v;
                if (!std::isfinite(abs_v) || abs_v > vel_limit + fp32_eps) {
                    res.vel_violations++;
                }
            }
        }
    }
    res.total_violations = res.pos_violations + res.vel_violations;
    return res;
}

} // namespace northstar::oracle::vla
