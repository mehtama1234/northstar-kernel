#pragma once
// NorthStar-Kernel v4.0 — End-to-End 2-Layer Llama Transformer Runtime (GGUF v3)
// Zero-dependency C++20 runtime backed by verified AVX2+FMA+OpenMP kernels:
//   - Linear projections : v3::q8_matmul (exact FP32xQ8_0) & v5::q4_matmul_avx2_dp (fast INT8xQ4_0)
//   - Positional encoding: v6::rope_avx2_omp (Llama-3 half-rotated RoPE)
//   - Attention          : v6::flash_gqa_attn_avx2_omp (single-pass online-softmax GQA FlashAttention)
//   - Norms & FFN act    : AVX2+FMA RMSNorm & SwiGLU
//   - Reference oracle   : Exact FP64-accumulated forward pass on dequantized GGUF weights

#include "gguf_format.hpp"
#include "../kernels/v3_avx2_omp.hpp"
#include "../kernels/v5_avx2_l2_dp.hpp"
#include "../kernels/v6_flash_attn_rope.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace northstar::runtime {

using northstar::gguf::GGMLType;
using northstar::gguf::GGUFReader;
using northstar::oracle::Q4Block;
using northstar::oracle::Q4_BLOCK_SIZE;
using northstar::oracle::Q8Block;
using northstar::oracle::Q8_BLOCK_SIZE;

struct LlamaConfig {
    int vocab_size   = 256;
    int dim          = 512;
    int ffn_dim      = 1024;
    int n_layers     = 2;
    int n_heads      = 8;
    int n_kv_heads   = 4;
    int head_dim     = 64;
    int kv_dim       = 256;
    int max_seq_len  = 512;
    float rms_eps    = 1e-5f;
    float rope_theta = 500000.0f;
    GGMLType weight_type = GGMLType::Q8_0;
};

enum class RuntimeMode {
    FP64_REF,
    AVX2_Q8_EXACT,
    AVX2_Q4_FAST
};

struct KVCacheFP32 {
    int n_layers = 0;
    int n_kv_heads = 0;
    int max_seq_len = 0;
    int head_dim = 0;
    std::vector<std::vector<float>> K; // [layer][kv_h * max_seq_len * head_dim]
    std::vector<std::vector<float>> V;

    void init(const LlamaConfig& cfg) {
        n_layers = cfg.n_layers;
        n_kv_heads = cfg.n_kv_heads;
        max_seq_len = cfg.max_seq_len;
        head_dim = cfg.head_dim;
        const size_t sz = static_cast<size_t>(n_kv_heads) * max_seq_len * head_dim;
        K.assign(static_cast<size_t>(n_layers), std::vector<float>(sz, 0.0f));
        V.assign(static_cast<size_t>(n_layers), std::vector<float>(sz, 0.0f));
    }
};

struct KVCacheFP64 {
    int n_layers = 0;
    int n_kv_heads = 0;
    int max_seq_len = 0;
    int head_dim = 0;
    std::vector<std::vector<double>> K; // [layer][kv_h * max_seq_len * head_dim]
    std::vector<std::vector<double>> V;

    void init(const LlamaConfig& cfg) {
        n_layers = cfg.n_layers;
        n_kv_heads = cfg.n_kv_heads;
        max_seq_len = cfg.max_seq_len;
        head_dim = cfg.head_dim;
        const size_t sz = static_cast<size_t>(n_kv_heads) * max_seq_len * head_dim;
        K.assign(static_cast<size_t>(n_layers), std::vector<double>(sz, 0.0));
        V.assign(static_cast<size_t>(n_layers), std::vector<double>(sz, 0.0));
    }
};

struct GenerateResult {
    std::vector<int> prompt_tokens;
    std::vector<int> generated_tokens;
    std::string generated_text;
    std::vector<std::vector<float>> step_logits;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    int decode_steps = 0;
};

// ============================================================================
// AVX2+FMA+OpenMP Elementwise Kernels (RMSNorm, SwiGLU, Residual Add)
// ============================================================================
inline void rmsnorm_avx2_omp(
    int M, int D, const float* X, const float* W, float* Out, float eps = 1e-5f
) {
    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* orow = Out + static_cast<size_t>(m) * D;
        __m256 ss0 = _mm256_setzero_ps();
        __m256 ss1 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            __m256 v0 = _mm256_loadu_ps(xr + d);
            __m256 v1 = _mm256_loadu_ps(xr + d + 8);
            ss0 = _mm256_fmadd_ps(v0, v0, ss0);
            ss1 = _mm256_fmadd_ps(v1, v1, ss1);
        }
        ss0 = _mm256_add_ps(ss0, ss1);
        for (; d + 8 <= D; d += 8) {
            __m256 v = _mm256_loadu_ps(xr + d);
            ss0 = _mm256_fmadd_ps(v, v, ss0);
        }
        float s = northstar::kernels::v1::hsum256_ps(ss0);
        for (; d < D; ++d) s += xr[d] * xr[d];

        float inv = 1.0f / std::sqrt(s / static_cast<float>(D) + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 xv = _mm256_loadu_ps(xr + d);
            __m256 wv = _mm256_loadu_ps(W + d);
            _mm256_storeu_ps(orow + d, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        }
        for (; d < D; ++d) orow[d] = xr[d] * inv * W[d];
    }
}

inline void swiglu_avx2_omp(
    int M, int FFN, const float* Gate, const float* Up, float* Out
) {
    const size_t total = static_cast<size_t>(M) * FFN;
    const size_t vec_end = (total / 8) * 8;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);

    #pragma omp parallel for schedule(static) if(total >= 16384)
    for (size_t i = 0; i < vec_end; i += 8) {
        __m256 g = _mm256_loadu_ps(Gate + i);
        __m256 u = _mm256_loadu_ps(Up + i);
        __m256 ng = _mm256_min_ps(_mm256_max_ps(_mm256_xor_ps(g, neg_zero), lo), hi);
        __m256 denom = _mm256_add_ps(one, northstar::kernels::v1::avx2_exp_ps(ng));
        _mm256_storeu_ps(Out + i, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
    for (size_t i = vec_end; i < total; ++i) {
        float g = Gate[i];
        Out[i] = (g / (1.0f + std::exp(-g))) * Up[i];
    }
}

inline void add_residual_avx2_omp(size_t n, float* a, const float* b) {
    const size_t vec_end = (n / 8) * 8;
    #pragma omp parallel for schedule(static) if(n >= 16384)
    for (size_t i = 0; i < vec_end; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (size_t i = vec_end; i < n; ++i) a[i] += b[i];
}

// ============================================================================
// TinyLlamaRuntime: Loads GGUF v3 weights & runs FP64 Ref / AVX2 Q8 / AVX2 Q4
// ============================================================================
class TinyLlamaRuntime {
public:
    void load_gguf(const std::string& path) {
        reader_.load(path);

        const std::string arch = reader_.get_string("general.architecture");
        if (arch != "llama") {
            throw std::runtime_error("TinyLlamaRuntime: expected general.architecture == llama");
        }

        cfg_.vocab_size   = static_cast<int>(reader_.get_uint32("llama.vocab_size"));
        cfg_.dim          = static_cast<int>(reader_.get_uint32("llama.embedding_length"));
        cfg_.ffn_dim      = static_cast<int>(reader_.get_uint32("llama.feed_forward_length"));
        cfg_.n_layers     = static_cast<int>(reader_.get_uint32("llama.block_count"));
        cfg_.n_heads      = static_cast<int>(reader_.get_uint32("llama.attention.head_count"));
        cfg_.n_kv_heads   = static_cast<int>(reader_.get_uint32("llama.attention.head_count_kv"));
        cfg_.max_seq_len  = static_cast<int>(reader_.get_uint32("llama.context_length"));
        cfg_.rms_eps      = reader_.get_float32("llama.attention.layer_norm_rms_epsilon");
        cfg_.rope_theta   = reader_.get_float32("llama.rope.freq_base");
        cfg_.head_dim     = cfg_.dim / cfg_.n_heads;
        cfg_.kv_dim       = cfg_.n_kv_heads * cfg_.head_dim;

        vocab_ = reader_.get_string_array("tokenizer.ggml.tokens");
        if (static_cast<int>(vocab_.size()) != cfg_.vocab_size) {
            throw std::runtime_error("TinyLlamaRuntime: tokenizer.ggml.tokens size != llama.vocab_size");
        }

        // Bind non-quantized F32 tensors
        token_embd_  = reader_.tensor_data<float>("token_embd.weight");
        output_norm_ = reader_.tensor_data<float>("output_norm.weight");

        // Determine quantization type from output.weight
        cfg_.weight_type = reader_.get_tensor_info("output.weight").type;
        if (cfg_.weight_type == GGMLType::Q8_0) {
            output_q8_ = reader_.tensor_data<Q8Block>("output.weight");
            output_q4_ = nullptr;
        } else if (cfg_.weight_type == GGMLType::Q4_0) {
            output_q4_ = reader_.tensor_data<Q4Block>("output.weight");
            output_q8_ = nullptr;
        } else {
            throw std::runtime_error("TinyLlamaRuntime: unsupported weight quantization type");
        }

        layers_.resize(static_cast<size_t>(cfg_.n_layers));
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers_[static_cast<size_t>(l)];
            lw.attn_norm = reader_.tensor_data<float>(p + "attn_norm.weight");
            lw.ffn_norm  = reader_.tensor_data<float>(p + "ffn_norm.weight");

            if (cfg_.weight_type == GGMLType::Q8_0) {
                lw.wq_q8    = reader_.tensor_data<Q8Block>(p + "attn_q.weight");
                lw.wk_q8    = reader_.tensor_data<Q8Block>(p + "attn_k.weight");
                lw.wv_q8    = reader_.tensor_data<Q8Block>(p + "attn_v.weight");
                lw.wo_q8    = reader_.tensor_data<Q8Block>(p + "attn_output.weight");
                lw.wgate_q8 = reader_.tensor_data<Q8Block>(p + "ffn_gate.weight");
                lw.wup_q8   = reader_.tensor_data<Q8Block>(p + "ffn_up.weight");
                lw.wdown_q8 = reader_.tensor_data<Q8Block>(p + "ffn_down.weight");
            } else {
                lw.wq_q4    = reader_.tensor_data<Q4Block>(p + "attn_q.weight");
                lw.wk_q4    = reader_.tensor_data<Q4Block>(p + "attn_k.weight");
                lw.wv_q4    = reader_.tensor_data<Q4Block>(p + "attn_v.weight");
                lw.wo_q4    = reader_.tensor_data<Q4Block>(p + "attn_output.weight");
                lw.wgate_q4 = reader_.tensor_data<Q4Block>(p + "ffn_gate.weight");
                lw.wup_q4   = reader_.tensor_data<Q4Block>(p + "ffn_up.weight");
                lw.wdown_q4 = reader_.tensor_data<Q4Block>(p + "ffn_down.weight");
            }
        }
    }

    const LlamaConfig& config() const noexcept { return cfg_; }
    const GGUFReader& reader() const noexcept { return reader_; }
    const std::vector<std::string>& vocab() const noexcept { return vocab_; }

    // ------------------------------------------------------------------------
    // (a) Exact FP64-Accumulated Reference Forward Pass on Dequantized GGUF Weights
    // ------------------------------------------------------------------------
    void forward_fp64_ref(
        const std::vector<int>& tokens,
        int pos_offset,
        KVCacheFP64& kv,
        std::vector<float>& logits_out
    ) const {
        const int S = static_cast<int>(tokens.size());
        const int D = cfg_.dim;
        const int FFN = cfg_.ffn_dim;
        const int H = cfg_.n_heads;
        const int KVH = cfg_.n_kv_heads;
        const int HD = cfg_.head_dim;
        const int KVD = cfg_.kv_dim;
        const int seq_kv = pos_offset + S;
        if (seq_kv > cfg_.max_seq_len) {
            throw std::runtime_error("forward_fp64_ref: sequence exceeds max_seq_len");
        }

        // Embedding lookup
        std::vector<double> x(static_cast<size_t>(S) * D);
        for (int t = 0; t < S; ++t) {
            const float* emb = token_embd_ + static_cast<size_t>(tokens[t]) * D;
            for (int d = 0; d < D; ++d) x[static_cast<size_t>(t) * D + d] = static_cast<double>(emb[d]);
        }

        std::vector<double> xnorm(static_cast<size_t>(S) * D);
        std::vector<double> q_buf(static_cast<size_t>(S) * D);
        std::vector<double> k_buf(static_cast<size_t>(S) * KVD);
        std::vector<double> v_buf(static_cast<size_t>(S) * KVD);
        std::vector<double> attn_out(static_cast<size_t>(S) * D);
        std::vector<double> proj_out(static_cast<size_t>(S) * D);
        std::vector<double> gate_buf(static_cast<size_t>(S) * FFN);
        std::vector<double> up_buf(static_cast<size_t>(S) * FFN);
        std::vector<double> ffn_act(static_cast<size_t>(S) * FFN);

        // Precompute RoPE inverse frequencies in FP64
        const int half = HD / 2;
        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(
                static_cast<double>(cfg_.rope_theta),
                static_cast<double>(2 * i) / static_cast<double>(HD)
            );
        }

        const int group_size = H / KVH;
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(HD));

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];

            // 1. Pre-Attention RMSNorm
            rmsnorm_fp64(S, D, x.data(), lw.attn_norm, xnorm.data(), cfg_.rms_eps);

            // 2. Q, K, V projections
            linear_fp64(S, D, D, xnorm.data(), lw.wq_q8, lw.wq_q4, q_buf.data());
            linear_fp64(S, KVD, D, xnorm.data(), lw.wk_q8, lw.wk_q4, k_buf.data());
            linear_fp64(S, KVD, D, xnorm.data(), lw.wv_q8, lw.wv_q4, v_buf.data());

            // 3. Half-rotated RoPE on Q and K, and write K/V to FP64 KV cache
            for (int t = 0; t < S; ++t) {
                const double pos = static_cast<double>(pos_offset + t);
                for (int h = 0; h < H; ++h) {
                    double* qrow = q_buf.data() + static_cast<size_t>(t) * D + h * HD;
                    for (int i = 0; i < half; ++i) {
                        double ang = pos * inv_freq[static_cast<size_t>(i)];
                        double c = std::cos(ang), s = std::sin(ang);
                        double x0 = qrow[i], x1 = qrow[i + half];
                        qrow[i]        = x0 * c - x1 * s;
                        qrow[i + half] = x0 * s + x1 * c;
                    }
                }
                for (int kvh = 0; kvh < KVH; ++kvh) {
                    double* krow = k_buf.data() + static_cast<size_t>(t) * KVD + kvh * HD;
                    const double* vrow = v_buf.data() + static_cast<size_t>(t) * KVD + kvh * HD;
                    double* kdst = kv.K[static_cast<size_t>(l)].data()
                                 + (static_cast<size_t>(kvh) * cfg_.max_seq_len + (pos_offset + t)) * HD;
                    double* vdst = kv.V[static_cast<size_t>(l)].data()
                                 + (static_cast<size_t>(kvh) * cfg_.max_seq_len + (pos_offset + t)) * HD;
                    for (int i = 0; i < half; ++i) {
                        double ang = pos * inv_freq[static_cast<size_t>(i)];
                        double c = std::cos(ang), s = std::sin(ang);
                        double x0 = krow[i], x1 = krow[i + half];
                        kdst[i]        = x0 * c - x1 * s;
                        kdst[i + half] = x0 * s + x1 * c;
                    }
                    for (int d = 0; d < HD; ++d) vdst[d] = vrow[d];
                }
            }

            // 4. Exact Causal GQA Attention in FP64
            std::vector<double> scores(static_cast<size_t>(seq_kv));
            for (int t = 0; t < S; ++t) {
                const int max_k = pos_offset + t;
                for (int h = 0; h < H; ++h) {
                    const int kvh = h / group_size;
                    const double* qvec = q_buf.data() + static_cast<size_t>(t) * D + h * HD;
                    const double* kh_base = kv.K[static_cast<size_t>(l)].data()
                                          + static_cast<size_t>(kvh) * cfg_.max_seq_len * HD;
                    const double* vh_base = kv.V[static_cast<size_t>(l)].data()
                                          + static_cast<size_t>(kvh) * cfg_.max_seq_len * HD;
                    double* ovec = attn_out.data() + static_cast<size_t>(t) * D + h * HD;

                    double max_s = -std::numeric_limits<double>::infinity();
                    for (int k = 0; k <= max_k; ++k) {
                        const double* kvec = kh_base + static_cast<size_t>(k) * HD;
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += qvec[d] * kvec[d];
                        double sc = dot * attn_scale;
                        scores[static_cast<size_t>(k)] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    double sum_e = 0.0;
                    for (int k = 0; k <= max_k; ++k) {
                        double e = std::exp(scores[static_cast<size_t>(k)] - max_s);
                        scores[static_cast<size_t>(k)] = e;
                        sum_e += e;
                    }
                    const double inv_sum = 1.0 / sum_e;
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int k = 0; k <= max_k; ++k) {
                            const double* vvec = vh_base + static_cast<size_t>(k) * HD;
                            acc += (scores[static_cast<size_t>(k)] * inv_sum) * vvec[d];
                        }
                        ovec[d] = acc;
                    }
                }
            }

            // 5. Output projection + residual
            linear_fp64(S, D, D, attn_out.data(), lw.wo_q8, lw.wo_q4, proj_out.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

            // 6. Pre-FFN RMSNorm + SwiGLU FFN + residual
            rmsnorm_fp64(S, D, x.data(), lw.ffn_norm, xnorm.data(), cfg_.rms_eps);
            linear_fp64(S, FFN, D, xnorm.data(), lw.wgate_q8, lw.wgate_q4, gate_buf.data());
            linear_fp64(S, FFN, D, xnorm.data(), lw.wup_q8, lw.wup_q4, up_buf.data());
            for (size_t i = 0; i < ffn_act.size(); ++i) {
                double g = gate_buf[i];
                ffn_act[i] = (g / (1.0 + std::exp(-g))) * up_buf[i];
            }
            linear_fp64(S, D, FFN, ffn_act.data(), lw.wdown_q8, lw.wdown_q4, proj_out.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
        }

        // Final RMSNorm + LM Head on last token
        std::vector<double> last_norm(static_cast<size_t>(D));
        const double* last_x = x.data() + static_cast<size_t>(S - 1) * D;
        rmsnorm_fp64(1, D, last_x, output_norm_, last_norm.data(), cfg_.rms_eps);

        std::vector<double> logits_fp64(static_cast<size_t>(cfg_.vocab_size));
        linear_fp64(1, cfg_.vocab_size, D, last_norm.data(), output_q8_, output_q4_, logits_fp64.data());

        logits_out.resize(static_cast<size_t>(cfg_.vocab_size));
        for (int i = 0; i < cfg_.vocab_size; ++i) {
            logits_out[static_cast<size_t>(i)] = static_cast<float>(logits_fp64[static_cast<size_t>(i)]);
        }
    }

    // ------------------------------------------------------------------------
    // (b1) Exact AVX2+OpenMP Forward Pass (Q8_0 via v3::q8_matmul + v6 RoPE/FlashGQA)
    // ------------------------------------------------------------------------
    void forward_avx2_q8_exact(
        const std::vector<int>& tokens,
        int pos_offset,
        KVCacheFP32& kv,
        std::vector<float>& logits_out
    ) const {
        if (cfg_.weight_type != GGMLType::Q8_0) {
            throw std::runtime_error("forward_avx2_q8_exact requires a Q8_0 GGUF model");
        }
        forward_avx2_impl<false>(tokens, pos_offset, kv, logits_out);
    }

    // ------------------------------------------------------------------------
    // (b2) Fast AVX2+OpenMP Forward Pass (Q4_0 via v5::q4_matmul_avx2_dp + v6 RoPE/FlashGQA)
    // ------------------------------------------------------------------------
    void forward_avx2_q4_fast(
        const std::vector<int>& tokens,
        int pos_offset,
        KVCacheFP32& kv,
        std::vector<float>& logits_out
    ) const {
        if (cfg_.weight_type != GGMLType::Q4_0) {
            throw std::runtime_error("forward_avx2_q4_fast requires a Q4_0 GGUF model");
        }
        forward_avx2_impl<true>(tokens, pos_offset, kv, logits_out);
    }

    // ------------------------------------------------------------------------
    // (c) End-to-End Generation with Greedy Decoding
    // ------------------------------------------------------------------------
    GenerateResult generate(
        const std::string& prompt_str,
        int max_new_tokens,
        RuntimeMode mode,
        bool record_logits = false
    ) const {
        GenerateResult res;
        res.prompt_tokens = northstar::gguf::encode_bytes(prompt_str);
        if (res.prompt_tokens.empty()) {
            throw std::runtime_error("generate: prompt must be non-empty");
        }
        if (max_new_tokens <= 0) return res;

        KVCacheFP32 kv32;
        KVCacheFP64 kv64;
        if (mode == RuntimeMode::FP64_REF) kv64.init(cfg_);
        else kv32.init(cfg_);

        std::vector<float> logits(static_cast<size_t>(cfg_.vocab_size));
        auto run_step = [&](const std::vector<int>& toks, int pos) {
            if (mode == RuntimeMode::FP64_REF) {
                forward_fp64_ref(toks, pos, kv64, logits);
            } else if (mode == RuntimeMode::AVX2_Q8_EXACT) {
                forward_avx2_q8_exact(toks, pos, kv32, logits);
            } else {
                forward_avx2_q4_fast(toks, pos, kv32, logits);
            }
        };

        auto argmax = [&](const std::vector<float>& v) -> int {
            int best = 0;
            float best_val = v[0];
            for (int i = 1; i < static_cast<int>(v.size()); ++i) {
                if (v[static_cast<size_t>(i)] > best_val) {
                    best_val = v[static_cast<size_t>(i)];
                    best = i;
                }
            }
            return best;
        };

        // 1. Prefill
        auto t0 = std::chrono::steady_clock::now();
        run_step(res.prompt_tokens, 0);
        auto t1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.prefill_tok_s = static_cast<double>(res.prompt_tokens.size()) / (res.prefill_ms * 1e-3);

        int next_tok = argmax(logits);
        res.generated_tokens.push_back(next_tok);
        if (record_logits) res.step_logits.push_back(logits);

        // 2. Greedy Decode loop
        const int decode_steps = max_new_tokens - 1;
        res.decode_steps = decode_steps;
        int cur_pos = static_cast<int>(res.prompt_tokens.size());
        std::vector<int> single_tok(1);

        auto td0 = std::chrono::steady_clock::now();
        for (int step = 0; step < decode_steps; ++step) {
            single_tok[0] = next_tok;
            run_step(single_tok, cur_pos);
            ++cur_pos;
            next_tok = argmax(logits);
            res.generated_tokens.push_back(next_tok);
            if (record_logits) res.step_logits.push_back(logits);
        }
        auto td1 = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.decode_tok_s = (decode_steps > 0 && res.decode_ms > 0.0)
            ? (static_cast<double>(decode_steps) / (res.decode_ms * 1e-3))
            : 0.0;

        res.generated_text = northstar::gguf::decode_bytes(res.generated_tokens, vocab_);
        return res;
    }

private:
    struct LayerWeights {
        const float* attn_norm = nullptr;
        const float* ffn_norm  = nullptr;

        const Q8Block* wq_q8    = nullptr;
        const Q8Block* wk_q8    = nullptr;
        const Q8Block* wv_q8    = nullptr;
        const Q8Block* wo_q8    = nullptr;
        const Q8Block* wgate_q8 = nullptr;
        const Q8Block* wup_q8   = nullptr;
        const Q8Block* wdown_q8 = nullptr;

        const Q4Block* wq_q4    = nullptr;
        const Q4Block* wk_q4    = nullptr;
        const Q4Block* wv_q4    = nullptr;
        const Q4Block* wo_q4    = nullptr;
        const Q4Block* wgate_q4 = nullptr;
        const Q4Block* wup_q4   = nullptr;
        const Q4Block* wdown_q4 = nullptr;
    };

    static void rmsnorm_fp64(
        int M, int D, const double* X, const float* W, double* Out, float eps
    ) {
        for (int m = 0; m < M; ++m) {
            const double* xr = X + static_cast<size_t>(m) * D;
            double* orow = Out + static_cast<size_t>(m) * D;
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
            double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
            for (int d = 0; d < D; ++d) {
                orow[d] = xr[d] * inv * static_cast<double>(W[d]);
            }
        }
    }

    void linear_fp64(
        int M, int N, int K,
        const double* X,
        const Q8Block* W_q8,
        const Q4Block* W_q4,
        double* Y
    ) const {
        if (cfg_.weight_type == GGMLType::Q8_0) {
            const int nb = K / Q8_BLOCK_SIZE;
            for (int m = 0; m < M; ++m) {
                const double* xr = X + static_cast<size_t>(m) * K;
                for (int n = 0; n < N; ++n) {
                    const Q8Block* wr = W_q8 + static_cast<size_t>(n) * nb;
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const double s = static_cast<double>(wr[b].scale);
                        const double* xb = xr + b * Q8_BLOCK_SIZE;
                        const int8_t* qb = wr[b].qs;
                        double bsum = 0.0;
                        for (int i = 0; i < Q8_BLOCK_SIZE; ++i) {
                            bsum += xb[i] * static_cast<double>(qb[i]);
                        }
                        acc += bsum * s;
                    }
                    Y[static_cast<size_t>(m) * N + n] = acc;
                }
            }
        } else {
            const int nb = K / Q4_BLOCK_SIZE;
            for (int m = 0; m < M; ++m) {
                const double* xr = X + static_cast<size_t>(m) * K;
                for (int n = 0; n < N; ++n) {
                    const Q4Block* wr = W_q4 + static_cast<size_t>(n) * nb;
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const double s = static_cast<double>(wr[b].scale);
                        const double* xb = xr + b * Q4_BLOCK_SIZE;
                        const uint8_t* qb = wr[b].qs;
                        double bsum = 0.0;
                        for (int i = 0; i < Q4_BLOCK_SIZE / 2; ++i) {
                            int lo = static_cast<int>(qb[i] & 0x0F) - 8;
                            int hi = static_cast<int>(qb[i] >> 4) - 8;
                            bsum += xb[i] * static_cast<double>(lo);
                            bsum += xb[i + 16] * static_cast<double>(hi);
                        }
                        acc += bsum * s;
                    }
                    Y[static_cast<size_t>(m) * N + n] = acc;
                }
            }
        }
    }

    template <bool UseQ4>
    void forward_avx2_impl(
        const std::vector<int>& tokens,
        int pos_offset,
        KVCacheFP32& kv,
        std::vector<float>& logits_out
    ) const {
        const int S = static_cast<int>(tokens.size());
        const int D = cfg_.dim;
        const int FFN = cfg_.ffn_dim;
        const int H = cfg_.n_heads;
        const int KVH = cfg_.n_kv_heads;
        const int HD = cfg_.head_dim;
        const int KVD = cfg_.kv_dim;
        const int seq_kv = pos_offset + S;
        if (seq_kv > cfg_.max_seq_len) {
            throw std::runtime_error("forward_avx2_impl: sequence exceeds max_seq_len");
        }

        auto matmul = [&](int M, int N, int K, const float* X,
                          const Q8Block* W8, const Q4Block* W4, float* Y) {
            if constexpr (UseQ4) {
                northstar::kernels::v5::q4_matmul_avx2_dp(M, N, K, X, W4, Y);
            } else {
                northstar::kernels::v3::q8_matmul(M, N, K, X, W8, Y);
            }
        };

        // Scratch buffers (reused across calls via thread_local to avoid heap churn on decode)
        thread_local std::vector<float> x, xnorm, q_t, k_t, v_t;
        thread_local std::vector<float> q_hnd, k_hnd, v_hnd, attn_hnd, attn_t, proj;
        thread_local std::vector<float> k_active, v_active;
        thread_local std::vector<float> gate, up, ffn_act, last_norm;

        x.resize(static_cast<size_t>(S) * D);
        xnorm.resize(static_cast<size_t>(S) * D);
        q_t.resize(static_cast<size_t>(S) * D);
        k_t.resize(static_cast<size_t>(S) * KVD);
        v_t.resize(static_cast<size_t>(S) * KVD);
        q_hnd.resize(static_cast<size_t>(H) * S * HD);
        k_hnd.resize(static_cast<size_t>(KVH) * S * HD);
        v_hnd.resize(static_cast<size_t>(KVH) * S * HD);
        attn_hnd.resize(static_cast<size_t>(H) * S * HD);
        attn_t.resize(static_cast<size_t>(S) * D);
        proj.resize(static_cast<size_t>(S) * D);
        k_active.resize(static_cast<size_t>(KVH) * seq_kv * HD);
        v_active.resize(static_cast<size_t>(KVH) * seq_kv * HD);
        gate.resize(static_cast<size_t>(S) * FFN);
        up.resize(static_cast<size_t>(S) * FFN);
        ffn_act.resize(static_cast<size_t>(S) * FFN);
        last_norm.resize(static_cast<size_t>(D));

        // 1. Embedding lookup
        for (int t = 0; t < S; ++t) {
            std::memcpy(
                x.data() + static_cast<size_t>(t) * D,
                token_embd_ + static_cast<size_t>(tokens[t]) * D,
                static_cast<size_t>(D) * sizeof(float)
            );
        }

        // 2. Transformer layers
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];

            // Pre-Attention RMSNorm
            rmsnorm_avx2_omp(S, D, x.data(), lw.attn_norm, xnorm.data(), cfg_.rms_eps);

            // Q, K, V projections
            matmul(S, D,   D, xnorm.data(), lw.wq_q8, lw.wq_q4, q_t.data());
            matmul(S, KVD, D, xnorm.data(), lw.wk_q8, lw.wk_q4, k_t.data());
            matmul(S, KVD, D, xnorm.data(), lw.wv_q8, lw.wv_q4, v_t.data());

            // Transpose token-major [S, H, HD] -> head-major [H, S, HD]
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < S; ++t) {
                    std::memcpy(
                        q_hnd.data() + (static_cast<size_t>(h) * S + t) * HD,
                        q_t.data() + static_cast<size_t>(t) * D + h * HD,
                        static_cast<size_t>(HD) * sizeof(float)
                    );
                }
            }
            for (int kvh = 0; kvh < KVH; ++kvh) {
                for (int t = 0; t < S; ++t) {
                    std::memcpy(
                        k_hnd.data() + (static_cast<size_t>(kvh) * S + t) * HD,
                        k_t.data() + static_cast<size_t>(t) * KVD + kvh * HD,
                        static_cast<size_t>(HD) * sizeof(float)
                    );
                    std::memcpy(
                        v_hnd.data() + (static_cast<size_t>(kvh) * S + t) * HD,
                        v_t.data() + static_cast<size_t>(t) * KVD + kvh * HD,
                        static_cast<size_t>(HD) * sizeof(float)
                    );
                }
            }

            // Apply v6 AVX2+OMP RoPE to Q and K
            northstar::kernels::v6::rope_avx2_omp(S, H,   HD, pos_offset, q_hnd.data(), cfg_.rope_theta);
            northstar::kernels::v6::rope_avx2_omp(S, KVH, HD, pos_offset, k_hnd.data(), cfg_.rope_theta);

            // Append rotated K and V into KV cache, and pack active [KVH, seq_kv, HD] for v6 FlashAttention
            float* kc_layer = kv.K[static_cast<size_t>(l)].data();
            float* vc_layer = kv.V[static_cast<size_t>(l)].data();
            for (int kvh = 0; kvh < KVH; ++kvh) {
                float* kc_h = kc_layer + static_cast<size_t>(kvh) * cfg_.max_seq_len * HD;
                float* vc_h = vc_layer + static_cast<size_t>(kvh) * cfg_.max_seq_len * HD;
                std::memcpy(
                    kc_h + static_cast<size_t>(pos_offset) * HD,
                    k_hnd.data() + static_cast<size_t>(kvh) * S * HD,
                    static_cast<size_t>(S) * HD * sizeof(float)
                );
                std::memcpy(
                    vc_h + static_cast<size_t>(pos_offset) * HD,
                    v_hnd.data() + static_cast<size_t>(kvh) * S * HD,
                    static_cast<size_t>(S) * HD * sizeof(float)
                );
                std::memcpy(
                    k_active.data() + static_cast<size_t>(kvh) * seq_kv * HD,
                    kc_h,
                    static_cast<size_t>(seq_kv) * HD * sizeof(float)
                );
                std::memcpy(
                    v_active.data() + static_cast<size_t>(kvh) * seq_kv * HD,
                    vc_h,
                    static_cast<size_t>(seq_kv) * HD * sizeof(float)
                );
            }

            // v6 Single-Pass Online-Softmax GQA FlashAttention
            northstar::kernels::v6::flash_gqa_attn_avx2_omp(
                S, seq_kv, H, KVH, HD,
                q_hnd.data(), k_active.data(), v_active.data(),
                attn_hnd.data(), /*causal=*/true
            );

            // Transpose head-major [H, S, HD] -> token-major [S, D]
            for (int t = 0; t < S; ++t) {
                for (int h = 0; h < H; ++h) {
                    std::memcpy(
                        attn_t.data() + static_cast<size_t>(t) * D + h * HD,
                        attn_hnd.data() + (static_cast<size_t>(h) * S + t) * HD,
                        static_cast<size_t>(HD) * sizeof(float)
                    );
                }
            }

            // Output projection + residual
            matmul(S, D, D, attn_t.data(), lw.wo_q8, lw.wo_q4, proj.data());
            add_residual_avx2_omp(x.size(), x.data(), proj.data());

            // Pre-FFN RMSNorm + SwiGLU FFN + residual
            rmsnorm_avx2_omp(S, D, x.data(), lw.ffn_norm, xnorm.data(), cfg_.rms_eps);
            matmul(S, FFN, D, xnorm.data(), lw.wgate_q8, lw.wgate_q4, gate.data());
            matmul(S, FFN, D, xnorm.data(), lw.wup_q8,   lw.wup_q4,   up.data());
            swiglu_avx2_omp(S, FFN, gate.data(), up.data(), ffn_act.data());
            matmul(S, D, FFN, ffn_act.data(), lw.wdown_q8, lw.wdown_q4, proj.data());
            add_residual_avx2_omp(x.size(), x.data(), proj.data());
        }

        // 3. Final RMSNorm + LM Head on last token
        const float* last_x = x.data() + static_cast<size_t>(S - 1) * D;
        rmsnorm_avx2_omp(1, D, last_x, output_norm_, last_norm.data(), cfg_.rms_eps);
        logits_out.resize(static_cast<size_t>(cfg_.vocab_size));
        matmul(1, cfg_.vocab_size, D, last_norm.data(), output_q8_, output_q4_, logits_out.data());
    }

    GGUFReader reader_;
    LlamaConfig cfg_;
    std::vector<std::string> vocab_;
    const float* token_embd_ = nullptr;
    const float* output_norm_ = nullptr;
    const Q8Block* output_q8_ = nullptr;
    const Q4Block* output_q4_ = nullptr;
    std::vector<LayerWeights> layers_;
};

} // namespace northstar::runtime
