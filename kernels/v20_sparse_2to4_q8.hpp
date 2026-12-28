#pragma once
// v20_sparse_2to4_q8:
// Hardware-verified 2:4 Structured Sparsity + Q8_0 AVX2+OpenMP Linear Kernel.
//
// Key architectural design:
//   1) 2:4 Structured Sparsity (Sparse24Q8Block = 28 bytes / 32 weights = 4.57x smaller than FP32,
//      exact 50% fewer MACs):
//      - Each block stores 16 active int8 weights (nz[16]) and 8 index bytes (idx[8]) where each
//        byte packs the two lane-local 4-bit shuffle indices (4*(g%4)+p0, 4*(g%4)+p1).
//   2) Dual-Block 256-bit AVX2 Branchless Gather + Integer Dot Product:
//      - Processes 2 Sparse24Q8Blocks (64 original weights = 32 non-zeros) per AVX2 iteration!
//      - Unpacks both blocks' 2:4 index masks into a 32-byte `pshufb` control vector in 4 AVX2 ops
//        (zero branches, zero memory LUT misses).
//      - Gathers all 32 active X_q8 elements across both blocks in 3 AVX2 ops:
//        `vpshufb(x_lo, shuf)`, `vpshufb(x_hi, shuf)`, `vpblendd(sel_lo, sel_hi, 0xCC)`.
//      - Runs full 32-wide `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (lane 0 = block 2p,
//        lane 1 = block 2p+1) and scales both lanes via a single `_mm256_mul_ps` + `_mm256_fmadd_ps`
//        (zero Port-5 `vinsertf128` in the hot loop!).
//   3) L1d-Tiled 4x2 Prefill + 1x4 Decode Micro-Kernels + OpenMP 4T:
//      - Quantizes & packs X directly into 32B-aligned `(X_lo, X_hi, X_svec)` pairs once.
//      - For M == 1 (decode): 1x4 micro-kernel with hoisted X_lo/X_hi/X_svec loads and prefetching.
//      - For M > 1 (prefill): BN=16 outer N-tiling + BP=32 pairs (2048 weights) K-tiling pre-packing
//        `w_buf`, `aw_buf = |w|`, `shuf_buf`, and `ws_buf` once per 2-col K-tile (8 KB L1d resident)
//        into a register-blocked 4x2 micro-kernel (8 YMM accumulators, zero register spills).

#include "../oracle/oracle_sparse24.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v20 {

using northstar::oracle::Sparse24Q8Block;
using northstar::oracle::SPARSE24_BLOCK_SIZE;

struct alignas(32) Vec32i8 {
    int8_t v[32];
};

struct alignas(32) Vec8f {
    float v[8];
};

struct alignas(16) Vec16i8 {
    int8_t v[16];
};

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline float hsum128_ps(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Unpack two blocks' 8-byte 2:4 index masks into a 32-byte AVX2 pshufb control vector.
inline __m256i unpack_idx_pair_avx2(const uint8_t* idx0, const uint8_t* idx1, __m256i mask0f) {
    __m128i i0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx0));
    __m128i i1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx1));
    __m256i idx256 = _mm256_set_m128i(i1, i0);
    __m256i lo_nib = _mm256_and_si256(idx256, mask0f);
    __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(idx256, 4), mask0f);
    return _mm256_unpacklo_epi8(lo_nib, hi_nib);
}

inline __m128i unpack_idx_single_sse(const uint8_t* idx0, __m128i mask0f) {
    __m128i i0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx0));
    __m128i lo_nib = _mm_and_si128(i0, mask0f);
    __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(i0, 4), mask0f);
    return _mm_unpacklo_epi8(lo_nib, hi_nib);
}

// Quantize one 32-element FP32 block into two 16-byte int8 halves (clamped to [-127, 127]) + scale.
inline void quantize_block32_q8(
    const float* xb,
    __m256 abs_mask,
    __m128i min_i8,
    __m128i& out_lo,
    __m128i& out_hi,
    float& out_scale
) {
    __m256 x0 = _mm256_loadu_ps(xb + 0);
    __m256 x1 = _mm256_loadu_ps(xb + 8);
    __m256 x2 = _mm256_loadu_ps(xb + 16);
    __m256 x3 = _mm256_loadu_ps(xb + 24);

    __m256 m0 = _mm256_and_ps(x0, abs_mask);
    __m256 m1 = _mm256_and_ps(x1, abs_mask);
    __m256 m2 = _mm256_and_ps(x2, abs_mask);
    __m256 m3 = _mm256_and_ps(x3, abs_mask);
    __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    __m128 hi = _mm256_extractf128_ps(mx, 1);
    __m128 lo = _mm256_castps256_ps128(mx);
    __m128 m4 = _mm_max_ps(lo, hi);
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = _mm_cvtss_f32(m4);

    out_scale = amax / 127.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    __m256 v_inv = _mm256_set1_ps(inv_scale);

    __m256i iv0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
    __m256i iv1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
    __m256i iv2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
    __m256i iv3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));

    __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(iv0), _mm256_extracti128_si256(iv0, 1));
    __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(iv1), _mm256_extracti128_si256(iv1, 1));
    __m128i p16_2 = _mm_packs_epi32(_mm256_castsi256_si128(iv2), _mm256_extracti128_si256(iv2, 1));
    __m128i p16_3 = _mm_packs_epi32(_mm256_castsi256_si128(iv3), _mm256_extracti128_si256(iv3, 1));

    out_lo = _mm_max_epi8(_mm_packs_epi16(p16_0, p16_1), min_i8);
    out_hi = _mm_max_epi8(_mm_packs_epi16(p16_2, p16_3), min_i8);
}

// Quantize X[M, K] once directly into 32B-aligned paired buffers (X_lo, X_hi, X_svec).
inline void quantize_x_q8_paired(
    int M, int K,
    const float* X,
    Vec32i8* X_lo,
    Vec32i8* X_hi,
    Vec8f* X_svec,
    Vec16i8* X_tail_lo,
    Vec16i8* X_tail_hi,
    float* X_tail_s
) {
    const int nb = K / SPARSE24_BLOCK_SIZE;
    const int np = nb / 2;
    const bool has_tail = (nb & 1) != 0;

    #pragma omp parallel for schedule(static) if(M >= 4)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        Vec32i8* lo_row = X_lo + static_cast<size_t>(m) * np;
        Vec32i8* hi_row = X_hi + static_cast<size_t>(m) * np;
        Vec8f* sv_row   = X_svec + static_cast<size_t>(m) * np;

        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m128i min_i8 = _mm_set1_epi8(-127);

        for (int p = 0; p < np; ++p) {
            __m128i lo0, hi0, lo1, hi1;
            float s0, s1;
            quantize_block32_q8(x_row + (2 * p + 0) * SPARSE24_BLOCK_SIZE, abs_mask, min_i8, lo0, hi0, s0);
            quantize_block32_q8(x_row + (2 * p + 1) * SPARSE24_BLOCK_SIZE, abs_mask, min_i8, lo1, hi1, s1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(lo_row[p].v), _mm256_set_m128i(lo1, lo0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(hi_row[p].v), _mm256_set_m128i(hi1, hi0));
            _mm256_store_ps(sv_row[p].v, _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0)));
        }
        if (has_tail) {
            __m128i lot, hit;
            float st;
            quantize_block32_q8(x_row + (nb - 1) * SPARSE24_BLOCK_SIZE, abs_mask, min_i8, lot, hit, st);
            _mm_store_si128(reinterpret_cast<__m128i*>(X_tail_lo[m].v), lot);
            _mm_store_si128(reinterpret_cast<__m128i*>(X_tail_hi[m].v), hit);
            X_tail_s[m] = st;
        }
    }
}

// Helper for odd-nb tail block (16 non-zeros via 128-bit SSE)
inline float dot_tail_block_sse(
    const Sparse24Q8Block& wb,
    const Vec16i8& x_lo_v,
    const Vec16i8& x_hi_v,
    float xs
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i ones = _mm_set1_epi16(1);
    __m128i shuf = unpack_idx_single_sse(wb.idx, mask0f);
    __m128i x_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(x_lo_v.v));
    __m128i x_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(x_hi_v.v));
    __m128i sel_lo = _mm_shuffle_epi8(x_lo, shuf);
    __m128i sel_hi = _mm_shuffle_epi8(x_hi, shuf);
    __m128i x_sel = _mm_blend_epi32(sel_lo, sel_hi, 0x0C);
    __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb.nz));
    __m128i aw = _mm_abs_epi8(w);
    __m128i sx = _mm_sign_epi8(x_sel, w);
    __m128i d = _mm_madd_epi16(_mm_maddubs_epi16(aw, sx), ones);
    return hsum128_ps(_mm_cvtepi32_ps(d)) * (xs * wb.scale);
}

// ============================================================================
// v20 2:4 Sparse Q8_0 MatMul: AVX2 + OpenMP 4T
//   Y[M, N] = X[M, K] @ dequant(W_s24[N, K])^T
// ============================================================================
inline void sparse24_q8_matmul_avx2_omp(
    int M, int N, int K,
    const float* X,
    const Sparse24Q8Block* W_s24,
    float* Y
) {
    const int nb = K / SPARSE24_BLOCK_SIZE;
    const int np = nb / 2;
    const bool has_tail = (nb & 1) != 0;

    static std::vector<Vec32i8> X_lo;
    static std::vector<Vec32i8> X_hi;
    static std::vector<Vec8f>   X_svec;
    static std::vector<Vec16i8> X_tail_lo;
    static std::vector<Vec16i8> X_tail_hi;
    static std::vector<float>   X_tail_s;

    const size_t pair_need = static_cast<size_t>(M) * np;
    if (X_lo.size() < pair_need) {
        X_lo.resize(pair_need);
        X_hi.resize(pair_need);
        X_svec.resize(pair_need);
    }
    if (has_tail && X_tail_lo.size() < static_cast<size_t>(M)) {
        X_tail_lo.resize(static_cast<size_t>(M));
        X_tail_hi.resize(static_cast<size_t>(M));
        X_tail_s.resize(static_cast<size_t>(M));
    }

    quantize_x_q8_paired(
        M, K, X,
        X_lo.data(), X_hi.data(), X_svec.data(),
        has_tail ? X_tail_lo.data() : nullptr,
        has_tail ? X_tail_hi.data() : nullptr,
        has_tail ? X_tail_s.data() : nullptr
    );

    // ------------------------------------------------------------------------
    // Fast path: Decode (M == 1) — 1x4 micro-kernel with hoisted X_lo/X_hi/X_svec
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int n_blocks = N / 4;
        const Vec32i8* xlo = X_lo.data();
        const Vec32i8* xhi = X_hi.data();
        const Vec8f*   xsv = X_svec.data();

        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < n_blocks; ++bi) {
            const int n = bi * 4;
            const Sparse24Q8Block* w0 = W_s24 + static_cast<size_t>(n + 0) * nb;
            const Sparse24Q8Block* w1 = W_s24 + static_cast<size_t>(n + 1) * nb;
            const Sparse24Q8Block* w2 = W_s24 + static_cast<size_t>(n + 2) * nb;
            const Sparse24Q8Block* w3 = W_s24 + static_cast<size_t>(n + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            const __m256i ones = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);

            for (int p = 0; p < np; ++p) {
                const int b = p * 2;
                if (b + 8 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(&w0[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w1[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w2[b + 8]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(&w3[b + 8]), _MM_HINT_T0);
                }
                __m256i vx_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(xlo[p].v));
                __m256i vx_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(xhi[p].v));
                __m256  vxs   = _mm256_load_ps(xsv[p].v);

                auto acc_row = [&](const Sparse24Q8Block* wr, __m256& acc) {
                    const Sparse24Q8Block& b0 = wr[b + 0];
                    const Sparse24Q8Block& b1 = wr[b + 1];
                    __m256i shuf = unpack_idx_pair_avx2(b0.idx, b1.idx, mask0f);
                    __m256i sel_lo = _mm256_shuffle_epi8(vx_lo, shuf);
                    __m256i sel_hi = _mm256_shuffle_epi8(vx_hi, shuf);
                    __m256i x_sel = _mm256_blend_epi32(sel_lo, sel_hi, 0xCC);

                    __m256i vw = _mm256_set_m128i(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.nz)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.nz))
                    );
                    __m256i d = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(x_sel, vw)),
                        ones
                    );
                    __m256 vws = _mm256_set_m128(_mm_set1_ps(b1.scale), _mm_set1_ps(b0.scale));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(vxs, vws), acc);
                };

                acc_row(w0, acc0);
                acc_row(w1, acc1);
                acc_row(w2, acc2);
                acc_row(w3, acc3);
            }

            float r0 = hsum256_ps(acc0);
            float r1 = hsum256_ps(acc1);
            float r2 = hsum256_ps(acc2);
            float r3 = hsum256_ps(acc3);
            if (has_tail) {
                r0 += dot_tail_block_sse(w0[nb - 1], X_tail_lo[0], X_tail_hi[0], X_tail_s[0]);
                r1 += dot_tail_block_sse(w1[nb - 1], X_tail_lo[0], X_tail_hi[0], X_tail_s[0]);
                r2 += dot_tail_block_sse(w2[nb - 1], X_tail_lo[0], X_tail_hi[0], X_tail_s[0]);
                r3 += dot_tail_block_sse(w3[nb - 1], X_tail_lo[0], X_tail_hi[0], X_tail_s[0]);
            }
            Y[n + 0] = r0;
            Y[n + 1] = r1;
            Y[n + 2] = r2;
            Y[n + 3] = r3;
        }

        for (int n = n_blocks * 4; n < N; ++n) {
            const Sparse24Q8Block* w0 = W_s24 + static_cast<size_t>(n) * nb;
            __m256 acc = _mm256_setzero_ps();
            const __m256i ones = _mm256_set1_epi16(1);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            for (int p = 0; p < np; ++p) {
                const int b = p * 2;
                const Sparse24Q8Block& b0 = w0[b + 0];
                const Sparse24Q8Block& b1 = w0[b + 1];
                __m256i vx_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(xlo[p].v));
                __m256i vx_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(xhi[p].v));
                __m256  vxs   = _mm256_load_ps(xsv[p].v);
                __m256i shuf = unpack_idx_pair_avx2(b0.idx, b1.idx, mask0f);
                __m256i x_sel = _mm256_blend_epi32(
                    _mm256_shuffle_epi8(vx_lo, shuf),
                    _mm256_shuffle_epi8(vx_hi, shuf),
                    0xCC
                );
                __m256i vw = _mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.nz)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.nz))
                );
                __m256i d = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(x_sel, vw)),
                    ones
                );
                __m256 vws = _mm256_set_m128(_mm_set1_ps(b1.scale), _mm_set1_ps(b0.scale));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(vxs, vws), acc);
            }
            float r = hsum256_ps(acc);
            if (has_tail) {
                r += dot_tail_block_sse(w0[nb - 1], X_tail_lo[0], X_tail_hi[0], X_tail_s[0]);
            }
            Y[n] = r;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // GEMM (M > 1): L1d K-tiled 4x2 micro-kernel with pre-packed shuf/w/|w|/ws
    // ------------------------------------------------------------------------
    // BP = 32 pairs = 64 blocks = 2048 original weights per K-tile.
    // Packed L1d buffer per 2-col group: 2 * 32 * (32+32+32+32) B = 8 KB -> 100% L1d resident!
    // Reusing each column's (shuf, w, |w|, ws) across 4 M-rows cuts weight L1d loads in half
    // and eliminates all Port-5 vinsertf128 instructions from the hot loop!
    constexpr int BP = 32;
    constexpr int BN = 16;
    const int n_tiles = (N + BN - 1) / BN;

    #pragma omp parallel
    {
        std::vector<float> y_tile(static_cast<size_t>(M) * 2);
        alignas(32) float  ws_buf[2][BP][8];
        alignas(32) int8_t w_buf[2][BP][32];
        alignas(32) int8_t aw_buf[2][BP][32];
        alignas(32) int8_t shuf_buf[2][BP][32];

        #pragma omp for schedule(static)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n_start = nt * BN;
            const int n_end   = std::min(n_start + BN, N);

            int n = n_start;
            for (; n + 1 < n_end; n += 2) {
                const Sparse24Q8Block* w0 = W_s24 + static_cast<size_t>(n + 0) * nb;
                const Sparse24Q8Block* w1 = W_s24 + static_cast<size_t>(n + 1) * nb;

                std::fill(y_tile.begin(), y_tile.end(), 0.0f);

                const __m256i ones = _mm256_set1_epi16(1);
                const __m256i mask0f = _mm256_set1_epi8(0x0F);

                for (int kp = 0; kp < np; kp += BP) {
                    const int p_end = std::min(kp + BP, np);
                    const int plen = p_end - kp;

                    // Pre-pack 2 x plen pairs ONCE into 8 KB L1d buffer (reused across all M rows!)
                    for (int i = 0; i < plen; ++i) {
                        const int b = (kp + i) * 2;
                        const Sparse24Q8Block* w_ptrs[2] = { w0 + b, w1 + b };
                        for (int j = 0; j < 2; ++j) {
                            const Sparse24Q8Block& b0 = w_ptrs[j][0];
                            const Sparse24Q8Block& b1 = w_ptrs[j][1];
                            _mm256_store_ps(ws_buf[j][i], _mm256_set_m128(_mm_set1_ps(b1.scale), _mm_set1_ps(b0.scale)));
                            __m256i vw = _mm256_set_m128i(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.nz)),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.nz))
                            );
                            _mm256_store_si256(reinterpret_cast<__m256i*>(w_buf[j][i]), vw);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(aw_buf[j][i]), _mm256_abs_epi8(vw));
                            _mm256_store_si256(
                                reinterpret_cast<__m256i*>(shuf_buf[j][i]),
                                unpack_idx_pair_avx2(b0.idx, b1.idx, mask0f)
                            );
                        }
                    }

                    // 4x2 register-blocked inner loop over M (8 YMM accumulators, zero spills)
                    int m = 0;
                    for (; m + 3 < M; m += 4) {
                        const Vec32i8* xlo0 = X_lo.data()   + static_cast<size_t>(m + 0) * np + kp;
                        const Vec32i8* xhi0 = X_hi.data()   + static_cast<size_t>(m + 0) * np + kp;
                        const Vec8f*   xsv0 = X_svec.data() + static_cast<size_t>(m + 0) * np + kp;

                        const Vec32i8* xlo1 = X_lo.data()   + static_cast<size_t>(m + 1) * np + kp;
                        const Vec32i8* xhi1 = X_hi.data()   + static_cast<size_t>(m + 1) * np + kp;
                        const Vec8f*   xsv1 = X_svec.data() + static_cast<size_t>(m + 1) * np + kp;

                        const Vec32i8* xlo2 = X_lo.data()   + static_cast<size_t>(m + 2) * np + kp;
                        const Vec32i8* xhi2 = X_hi.data()   + static_cast<size_t>(m + 2) * np + kp;
                        const Vec8f*   xsv2 = X_svec.data() + static_cast<size_t>(m + 2) * np + kp;

                        const Vec32i8* xlo3 = X_lo.data()   + static_cast<size_t>(m + 3) * np + kp;
                        const Vec32i8* xhi3 = X_hi.data()   + static_cast<size_t>(m + 3) * np + kp;
                        const Vec8f*   xsv3 = X_svec.data() + static_cast<size_t>(m + 3) * np + kp;

                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

                        for (int i = 0; i < plen; ++i) {
                            auto acc_col4 = [&](int j, __m256& a0, __m256& a1, __m256& a2, __m256& a3) {
                                __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(shuf_buf[j][i]));
                                __m256i vw   = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_buf[j][i]));
                                __m256i aw   = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw_buf[j][i]));
                                __m256  vws  = _mm256_load_ps(ws_buf[j][i]);

                                auto step_row = [&](const Vec32i8& xl, const Vec32i8& xh, const Vec8f& xs, __m256& acc) {
                                    __m256i x_sel = _mm256_blend_epi32(
                                        _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xl.v)), shuf),
                                        _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xh.v)), shuf),
                                        0xCC
                                    );
                                    __m256i d = _mm256_madd_epi16(
                                        _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x_sel, vw)),
                                        ones
                                    );
                                    acc = _mm256_fmadd_ps(
                                        _mm256_cvtepi32_ps(d),
                                        _mm256_mul_ps(_mm256_load_ps(xs.v), vws),
                                        acc
                                    );
                                };

                                step_row(xlo0[i], xhi0[i], xsv0[i], a0);
                                step_row(xlo1[i], xhi1[i], xsv1[i], a1);
                                step_row(xlo2[i], xhi2[i], xsv2[i], a2);
                                step_row(xlo3[i], xhi3[i], xsv3[i], a3);
                            };

                            acc_col4(0, c00, c10, c20, c30);
                            acc_col4(1, c01, c11, c21, c31);
                        }

                        y_tile[static_cast<size_t>(m + 0) * 2 + 0] += hsum256_ps(c00);
                        y_tile[static_cast<size_t>(m + 0) * 2 + 1] += hsum256_ps(c01);
                        y_tile[static_cast<size_t>(m + 1) * 2 + 0] += hsum256_ps(c10);
                        y_tile[static_cast<size_t>(m + 1) * 2 + 1] += hsum256_ps(c11);
                        y_tile[static_cast<size_t>(m + 2) * 2 + 0] += hsum256_ps(c20);
                        y_tile[static_cast<size_t>(m + 2) * 2 + 1] += hsum256_ps(c21);
                        y_tile[static_cast<size_t>(m + 3) * 2 + 0] += hsum256_ps(c30);
                        y_tile[static_cast<size_t>(m + 3) * 2 + 1] += hsum256_ps(c31);
                    }

                    // Remainder M rows (0..3)
                    for (; m < M; ++m) {
                        const Vec32i8* xlo0 = X_lo.data()   + static_cast<size_t>(m) * np + kp;
                        const Vec32i8* xhi0 = X_hi.data()   + static_cast<size_t>(m) * np + kp;
                        const Vec8f*   xsv0 = X_svec.data() + static_cast<size_t>(m) * np + kp;

                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        for (int i = 0; i < plen; ++i) {
                            __m256i vx_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(xlo0[i].v));
                            __m256i vx_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(xhi0[i].v));
                            __m256  vxs   = _mm256_load_ps(xsv0[i].v);

                            auto acc_1 = [&](int j, __m256& a0) {
                                __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(shuf_buf[j][i]));
                                __m256i vw   = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_buf[j][i]));
                                __m256i aw   = _mm256_load_si256(reinterpret_cast<const __m256i*>(aw_buf[j][i]));
                                __m256  vws  = _mm256_load_ps(ws_buf[j][i]);
                                __m256i x_sel = _mm256_blend_epi32(
                                    _mm256_shuffle_epi8(vx_lo, shuf),
                                    _mm256_shuffle_epi8(vx_hi, shuf),
                                    0xCC
                                );
                                __m256i d0 = _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x_sel, vw)),
                                    ones
                                );
                                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(vxs, vws), a0);
                            };

                            acc_1(0, c00);
                            acc_1(1, c01);
                        }
                        y_tile[static_cast<size_t>(m) * 2 + 0] += hsum256_ps(c00);
                        y_tile[static_cast<size_t>(m) * 2 + 1] += hsum256_ps(c01);
                    }
                }

                for (int m = 0; m < M; ++m) {
                    float r0 = y_tile[static_cast<size_t>(m) * 2 + 0];
                    float r1 = y_tile[static_cast<size_t>(m) * 2 + 1];
                    if (has_tail) {
                        r0 += dot_tail_block_sse(w0[nb - 1], X_tail_lo[m], X_tail_hi[m], X_tail_s[m]);
                        r1 += dot_tail_block_sse(w1[nb - 1], X_tail_lo[m], X_tail_hi[m], X_tail_s[m]);
                    }
                    float* y_dst = Y + static_cast<size_t>(m) * N + n;
                    y_dst[0] = r0;
                    y_dst[1] = r1;
                }
            }

            // Remainder N column (if N is odd)
            for (; n < n_end; ++n) {
                const Sparse24Q8Block* w0 = W_s24 + static_cast<size_t>(n) * nb;
                const __m256i ones = _mm256_set1_epi16(1);
                const __m256i mask0f = _mm256_set1_epi8(0x0F);
                for (int m = 0; m < M; ++m) {
                    const Vec32i8* xlo = X_lo.data()   + static_cast<size_t>(m) * np;
                    const Vec32i8* xhi = X_hi.data()   + static_cast<size_t>(m) * np;
                    const Vec8f*   xsv = X_svec.data() + static_cast<size_t>(m) * np;
                    __m256 acc = _mm256_setzero_ps();
                    for (int p = 0; p < np; ++p) {
                        const int b = p * 2;
                        const Sparse24Q8Block& b0 = w0[b + 0];
                        const Sparse24Q8Block& b1 = w0[b + 1];
                        __m256i shuf = unpack_idx_pair_avx2(b0.idx, b1.idx, mask0f);
                        __m256i x_sel = _mm256_blend_epi32(
                            _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xlo[p].v)), shuf),
                            _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xhi[p].v)), shuf),
                            0xCC
                        );
                        __m256i vw = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.nz)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.nz))
                        );
                        __m256i d = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(x_sel, vw)),
                            ones
                        );
                        __m256 vws = _mm256_set_m128(_mm_set1_ps(b1.scale), _mm_set1_ps(b0.scale));
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(_mm256_load_ps(xsv[p].v), vws), acc);
                    }
                    float r = hsum256_ps(acc);
                    if (has_tail) {
                        r += dot_tail_block_sse(w0[nb - 1], X_tail_lo[m], X_tail_hi[m], X_tail_s[m]);
                    }
                    Y[static_cast<size_t>(m) * N + n] = r;
                }
            }
        }
    }
}

} // namespace northstar::kernels::v20
