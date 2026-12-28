#pragma once
// v26_whisper_audio: Whisper / Speech AI Front-End Pipeline in AVX2 + FMA + OpenMP
//   1) whisper_log_mel_avx2_omp:
//      8-frame SIMD-parallel 512-pt Real-to-Complex FFT (via 256-pt Cooley-Tukey radix-2
//      complex FFT, 100% L1-resident & shuffle-free AVX2+FMA butterflies)
//      + Mel filterbank AVX2+FMA dot products (exact nonzero span)
//      + branchless AVX2 log10(max(val, 1e-10)) + OpenMP 4T across all 3,000 frames.
//   2) whisper_conv1d_gelu_avx2_omp:
//      L1-packed, 6-channel x 16-time-step (12 YMM accumulator) AVX2+FMA+OpenMP
//      Conv1D (kernel=3, pad=1, stride=1 or 2) with fused in-register v24::avx2_gelu_ps
//      for both Whisper stem layers (80 -> 384 s=1, 384 -> 384 s=2).

#include "v24_vit_vision_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace northstar::kernels::v26 {

// ---------------------------------------------------------------------------
// Precomputed Tables for 512-pt Real FFT (via 256-pt Complex Cooley-Tukey FFT)
// ---------------------------------------------------------------------------
struct WhisperFFT512Tables {
    static constexpr int N_WIN  = 400;
    static constexpr int N_FFT  = 512;
    static constexpr int M_HALF = 256;
    static constexpr int N_FREQ = 257;

    float win[N_WIN];
    int   bitrev256[M_HALF];
    float tw256_re[M_HALF / 2];
    float tw256_im[M_HALF / 2];
    float rfft_re[M_HALF];
    float rfft_im[M_HALF];

    WhisperFFT512Tables() {
        constexpr double PI = 3.14159265358979323846264338327950288;
        for (int n = 0; n < N_WIN; ++n) {
            win[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * PI * static_cast<double>(n) / static_cast<double>(N_WIN))));
        }
        for (int i = 0; i < M_HALF; ++i) {
            int r = 0;
            for (int b = 0; b < 8; ++b) {
                r = (r << 1) | ((i >> b) & 1);
            }
            bitrev256[i] = r;
        }
        for (int k = 0; k < M_HALF / 2; ++k) {
            const double ang = -2.0 * PI * static_cast<double>(k) / static_cast<double>(M_HALF);
            tw256_re[k] = static_cast<float>(std::cos(ang));
            tw256_im[k] = static_cast<float>(std::sin(ang));
        }
        for (int k = 0; k < M_HALF; ++k) {
            const double ang = -2.0 * PI * static_cast<double>(k) / static_cast<double>(N_FFT);
            rfft_re[k] = static_cast<float>(std::cos(ang));
            rfft_im[k] = static_cast<float>(std::sin(ang));
        }
    }
};

inline const WhisperFFT512Tables& get_fft512_tables() {
    static const WhisperFFT512Tables tbl;
    return tbl;
}

// ---------------------------------------------------------------------------
// Fast-Accurate AVX2 log10(max(x, 1e-10f))
//   Range reduction to m in [sqrt(1/2), sqrt(2)], y = (m-1)/(m+1) in [-0.1716, 0.1716],
//   ln(m) = 2*y*(1 + y^2/3 + y^4/5 + y^6/7) -> full FP32 precision (< 5e-7 abs err).
// ---------------------------------------------------------------------------
inline __m256 avx2_log10_clamped_ps(__m256 x) {
    const __m256 floor_v   = _mm256_set1_ps(1e-10f);
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 half      = _mm256_set1_ps(0.5f);
    const __m256 two       = _mm256_set1_ps(2.0f);
    const __m256 sqrt2     = _mm256_set1_ps(1.4142135623730950488f);
    const __m256 log10_2   = _mm256_set1_ps(0.3010299956639811952f);
    const __m256 log10_e   = _mm256_set1_ps(0.4342944819032518277f);
    const __m256 c3        = _mm256_set1_ps(0.3333333333333333333f);
    const __m256 c5        = _mm256_set1_ps(0.2000000000000000000f);
    const __m256 c7        = _mm256_set1_ps(0.1428571428571428571f);
    const __m256i mant_msk = _mm256_set1_epi32(0x007fffff);
    const __m256i exp_one  = _mm256_set1_epi32(0x3f800000);
    const __m256i bias     = _mm256_set1_epi32(127);

    x = _mm256_max_ps(x, floor_v);
    __m256i xi = _mm256_castps_si256(x);
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), bias);
    __m256 m   = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, mant_msk), exp_one));

    __m256 gt = _mm256_cmp_ps(m, sqrt2, _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, half), gt);
    __m256 ef = _mm256_add_ps(_mm256_cvtepi32_ps(ei), _mm256_and_ps(gt, one));

    __m256 y  = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 y2 = _mm256_mul_ps(y, y);

    __m256 poly = _mm256_fmadd_ps(c7, y2, c5);
    poly = _mm256_fmadd_ps(poly, y2, c3);
    poly = _mm256_fmadd_ps(poly, y2, one);
    __m256 ln_m = _mm256_mul_ps(_mm256_mul_ps(two, y), poly);

    return _mm256_fmadd_ps(ef, log10_2, _mm256_mul_ps(ln_m, log10_e));
}

// ---------------------------------------------------------------------------
// 1. Whisper Log-Mel Spectrogram (AVX2 + FMA + OpenMP 4T)
//    30s 16kHz audio -> 3,000 frames -> 512-pt RFFT -> 80-bin Log-Mel [80, 3000]
// ---------------------------------------------------------------------------
inline void whisper_log_mel_avx2_omp(
    const float* __restrict audio,
    int n_samples,
    const float* __restrict mel_fb, // [n_mels, 257]
    int n_mels,
    int n_frames,
    int hop,
    float* __restrict out           // [n_mels, n_frames]
) {
    const WhisperFFT512Tables& tbl = get_fft512_tables();
    constexpr int N_WIN  = WhisperFFT512Tables::N_WIN;
    constexpr int M_HALF = WhisperFFT512Tables::M_HALF;
    constexpr int N_FREQ = WhisperFFT512Tables::N_FREQ;

    // Pre-scan exact nonzero support [k_start[m], k_end[m]] of each Mel filter row
    // (100% exact for both sparse triangular Mel filters and dense matrices)
    std::vector<int> k_start(static_cast<size_t>(n_mels), 0);
    std::vector<int> k_end(static_cast<size_t>(n_mels), 0);
    for (int m = 0; m < n_mels; ++m) {
        const float* row = mel_fb + static_cast<size_t>(m) * N_FREQ;
        int ks = N_FREQ;
        int ke = 0;
        for (int k = 0; k < N_FREQ; ++k) {
            if (row[k] != 0.0f) {
                if (k < ks) ks = k;
                ke = k + 1;
            }
        }
        k_start[m] = (ks < ke) ? ks : 0;
        k_end[m]   = (ks < ke) ? ke : 0;
    }

    const int n_groups = n_frames / 8;

    #pragma omp parallel for schedule(static)
    for (int g = 0; g < n_groups; ++g) {
        const int t0 = g * 8;
        const bool all_in_bounds = ((t0 + 7) * hop + N_WIN <= n_samples);

        // L1-resident 8-frame SIMD arrays: 256*32B*2 = 16 KB
        alignas(32) __m256 re[M_HALF];
        alignas(32) __m256 im[M_HALF];
        alignas(32) __m256 power[N_FREQ];

        const __m256 vzero = _mm256_setzero_ps();

        // Pack 8 real frames into 256 complex bins (even -> re, odd -> im) in bit-reversed order
        if (all_in_bounds) {
            const float* a0 = audio + static_cast<size_t>(t0 + 0) * hop;
            const float* a1 = audio + static_cast<size_t>(t0 + 1) * hop;
            const float* a2 = audio + static_cast<size_t>(t0 + 2) * hop;
            const float* a3 = audio + static_cast<size_t>(t0 + 3) * hop;
            const float* a4 = audio + static_cast<size_t>(t0 + 4) * hop;
            const float* a5 = audio + static_cast<size_t>(t0 + 5) * hop;
            const float* a6 = audio + static_cast<size_t>(t0 + 6) * hop;
            const float* a7 = audio + static_cast<size_t>(t0 + 7) * hop;

            for (int i = 0; i < M_HALF; ++i) {
                const int br = tbl.bitrev256[i];
                const int ne = br * 2;
                if (ne < N_WIN) {
                    const int no = ne + 1;
                    __m256 we = _mm256_set1_ps(tbl.win[ne]);
                    __m256 wo = _mm256_set1_ps(tbl.win[no]);
                    __m256 xe = _mm256_set_ps(a7[ne], a6[ne], a5[ne], a4[ne], a3[ne], a2[ne], a1[ne], a0[ne]);
                    __m256 xo = _mm256_set_ps(a7[no], a6[no], a5[no], a4[no], a3[no], a2[no], a1[no], a0[no]);
                    re[i] = _mm256_mul_ps(xe, we);
                    im[i] = _mm256_mul_ps(xo, wo);
                } else {
                    re[i] = vzero;
                    im[i] = vzero;
                }
            }
        } else {
            for (int i = 0; i < M_HALF; ++i) {
                const int br = tbl.bitrev256[i];
                const int ne = br * 2;
                if (ne < N_WIN) {
                    const int no = ne + 1;
                    alignas(32) float ve[8];
                    alignas(32) float vo[8];
                    const float we = tbl.win[ne];
                    const float wo = tbl.win[no];
                    for (int lane = 0; lane < 8; ++lane) {
                        const int base = (t0 + lane) * hop;
                        ve[lane] = (base + ne < n_samples) ? audio[base + ne] * we : 0.0f;
                        vo[lane] = (base + no < n_samples) ? audio[base + no] * wo : 0.0f;
                    }
                    re[i] = _mm256_load_ps(ve);
                    im[i] = _mm256_load_ps(vo);
                } else {
                    re[i] = vzero;
                    im[i] = vzero;
                }
            }
        }

        // Stage 1 (m=2, half=1, W=1): pure add/sub
        for (int k = 0; k < M_HALF; k += 2) {
            __m256 r0 = re[k],     i0 = im[k];
            __m256 r1 = re[k + 1], i1 = im[k + 1];
            re[k]     = _mm256_add_ps(r0, r1);
            im[k]     = _mm256_add_ps(i0, i1);
            re[k + 1] = _mm256_sub_ps(r0, r1);
            im[k + 1] = _mm256_sub_ps(i0, i1);
        }

        // Stage 2 (m=4, half=2, j=0 -> W=1, j=1 -> W=-i): shuffle-free mul-free!
        for (int k = 0; k < M_HALF; k += 4) {
            // j = 0: W = 1
            {
                __m256 r0 = re[k],     i0 = im[k];
                __m256 r1 = re[k + 2], i1 = im[k + 2];
                re[k]     = _mm256_add_ps(r0, r1);
                im[k]     = _mm256_add_ps(i0, i1);
                re[k + 2] = _mm256_sub_ps(r0, r1);
                im[k + 2] = _mm256_sub_ps(i0, i1);
            }
            // j = 1: W = -i => (tr, ti) = (i1, -r1)
            {
                __m256 r0 = re[k + 1], i0 = im[k + 1];
                __m256 tr = im[k + 3];
                __m256 ti = re[k + 3]; // negated below
                re[k + 1] = _mm256_add_ps(r0, tr);
                im[k + 1] = _mm256_sub_ps(i0, ti);
                re[k + 3] = _mm256_sub_ps(r0, tr);
                im[k + 3] = _mm256_add_ps(i0, ti);
            }
        }

        // Stages 3..8 (m = 8, 16, 32, 64, 128, 256): shuffle-free AVX2+FMA butterflies
        for (int s = 3; s <= 8; ++s) {
            const int m = 1 << s;
            const int half = m >> 1;
            const int step = M_HALF >> s;
            for (int k = 0; k < M_HALF; k += m) {
                // j = 0: W = 1
                {
                    __m256 r0 = re[k],        i0 = im[k];
                    __m256 r1 = re[k + half], i1 = im[k + half];
                    re[k]        = _mm256_add_ps(r0, r1);
                    im[k]        = _mm256_add_ps(i0, i1);
                    re[k + half] = _mm256_sub_ps(r0, r1);
                    im[k + half] = _mm256_sub_ps(i0, i1);
                }
                for (int j = 1; j < half; ++j) {
                    const __m256 wr = _mm256_set1_ps(tbl.tw256_re[j * step]);
                    const __m256 wi = _mm256_set1_ps(tbl.tw256_im[j * step]);
                    const int i0 = k + j;
                    const int i1 = i0 + half;
                    const __m256 r1 = re[i1];
                    const __m256 i1v = im[i1];
                    const __m256 tr = _mm256_fmsub_ps(wr, r1, _mm256_mul_ps(wi, i1v));
                    const __m256 ti = _mm256_fmadd_ps(wr, i1v, _mm256_mul_ps(wi, r1));
                    const __m256 r0 = re[i0];
                    const __m256 i0v = im[i0];
                    re[i0] = _mm256_add_ps(r0, tr);
                    im[i0] = _mm256_add_ps(i0v, ti);
                    re[i1] = _mm256_sub_ps(r0, tr);
                    im[i1] = _mm256_sub_ps(i0v, ti);
                }
            }
        }

        // Unpack 256-pt complex FFT -> 257-bin real power spectrum
        {
            const __m256 x0 = _mm256_add_ps(re[0], im[0]);
            const __m256 xn = _mm256_sub_ps(re[0], im[0]);
            power[0]      = _mm256_mul_ps(x0, x0);
            power[M_HALF] = _mm256_mul_ps(xn, xn);
        }

        const __m256 vhalf = _mm256_set1_ps(0.5f);
        for (int k = 1; k < M_HALF; ++k) {
            const int mk = M_HALF - k;
            const __m256 zkr = re[k],  zki = im[k];
            const __m256 zmr = re[mk], zmi = im[mk];

            const __m256 er = _mm256_mul_ps(vhalf, _mm256_add_ps(zkr, zmr));
            const __m256 ei = _mm256_mul_ps(vhalf, _mm256_sub_ps(zki, zmi));
            const __m256 or_ = _mm256_mul_ps(vhalf, _mm256_add_ps(zki, zmi));
            const __m256 oi  = _mm256_mul_ps(vhalf, _mm256_sub_ps(zmr, zkr));

            const __m256 wr = _mm256_set1_ps(tbl.rfft_re[k]);
            const __m256 wi = _mm256_set1_ps(tbl.rfft_im[k]);

            const __m256 xr = _mm256_add_ps(er, _mm256_fmsub_ps(wr, or_, _mm256_mul_ps(wi, oi)));
            const __m256 xi = _mm256_add_ps(ei, _mm256_fmadd_ps(wr, oi,  _mm256_mul_ps(wi, or_)));
            power[k] = _mm256_fmadd_ps(xr, xr, _mm256_mul_ps(xi, xi));
        }

        // Mel filterbank dot products + AVX2 log10 + contiguous 8-float store
        for (int m = 0; m < n_mels; ++m) {
            const float* fb_row = mel_fb + static_cast<size_t>(m) * N_FREQ;
            const int ks = k_start[m];
            const int ke = k_end[m];
            __m256 acc0 = vzero;
            __m256 acc1 = vzero;
            int k = ks;
            for (; k + 1 < ke; k += 2) {
                acc0 = _mm256_fmadd_ps(power[k],     _mm256_set1_ps(fb_row[k]),     acc0);
                acc1 = _mm256_fmadd_ps(power[k + 1], _mm256_set1_ps(fb_row[k + 1]), acc1);
            }
            __m256 acc = _mm256_add_ps(acc0, acc1);
            if (k < ke) {
                acc = _mm256_fmadd_ps(power[k], _mm256_set1_ps(fb_row[k]), acc);
            }
            _mm256_storeu_ps(out + static_cast<size_t>(m) * n_frames + t0, avx2_log10_clamped_ps(acc));
        }
    }

    // Scalar tail for any remaining frames (n_frames % 8 != 0)
    for (int t = n_groups * 8; t < n_frames; ++t) {
        float re[M_HALF], im[M_HALF], pwr[N_FREQ];
        const int base = t * hop;
        for (int i = 0; i < M_HALF; ++i) {
            const int br = tbl.bitrev256[i];
            const int ne = br * 2;
            const int no = ne + 1;
            re[i] = (ne < N_WIN && base + ne < n_samples) ? audio[base + ne] * tbl.win[ne] : 0.0f;
            im[i] = (no < N_WIN && base + no < n_samples) ? audio[base + no] * tbl.win[no] : 0.0f;
        }
        for (int s = 1; s <= 8; ++s) {
            const int m = 1 << s;
            const int half = m >> 1;
            const int step = M_HALF >> s;
            for (int k = 0; k < M_HALF; k += m) {
                for (int j = 0; j < half; ++j) {
                    const float wr = tbl.tw256_re[j * step];
                    const float wi = tbl.tw256_im[j * step];
                    const int i0 = k + j, i1 = i0 + half;
                    const float tr = wr * re[i1] - wi * im[i1];
                    const float ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr; im[i1] = im[i0] - ti;
                    re[i0] += tr;         im[i0] += ti;
                }
            }
        }
        pwr[0]      = (re[0] + im[0]) * (re[0] + im[0]);
        pwr[M_HALF] = (re[0] - im[0]) * (re[0] - im[0]);
        for (int k = 1; k < M_HALF; ++k) {
            const int mk = M_HALF - k;
            const float er = 0.5f * (re[k] + re[mk]);
            const float ei = 0.5f * (im[k] - im[mk]);
            const float or_ = 0.5f * (im[k] + im[mk]);
            const float oi  = 0.5f * (re[mk] - re[k]);
            const float xr = er + (tbl.rfft_re[k] * or_ - tbl.rfft_im[k] * oi);
            const float xi = ei + (tbl.rfft_re[k] * oi  + tbl.rfft_im[k] * or_);
            pwr[k] = xr * xr + xi * xi;
        }
        for (int m = 0; m < n_mels; ++m) {
            const float* fb_row = mel_fb + static_cast<size_t>(m) * N_FREQ;
            float acc = 0.0f;
            for (int k = k_start[m]; k < k_end[m]; ++k) acc += fb_row[k] * pwr[k];
            out[static_cast<size_t>(m) * n_frames + t] = std::log10(acc > 1e-10f ? acc : 1e-10f);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Whisper Fused Conv1D (k=3, pad=1, stride=s) + Bias + AVX2 GELU
//    X: [C_in, T_in], W: [C_out, C_in, 3], bias: [C_out], Out: [C_out, T_out]
//    L1-packed x_pack[3][BK][BT] + 6-channel x 16-time-step (12 YMM) microkernel
//    with in-register fused v24::avx2_gelu_ps!
// ---------------------------------------------------------------------------
inline void whisper_conv1d_gelu_avx2_omp(
    int C_in, int C_out, int T_in, int stride,
    const float* __restrict X,
    const float* __restrict W,
    const float* __restrict bias,
    float* __restrict Out
) {
    constexpr int K = 3;
    constexpr int PAD = 1;
    constexpr int BT = 64;
    constexpr int BK = 32;
    constexpr float inv_sqrt2 = 0.7071067811865475244f;

    const int T_out = (T_in + 2 * PAD - K) / stride + 1;
    const int n_tiles = (T_out + BT - 1) / BT;

    #pragma omp parallel
    {
        // Thread-local L2-resident output tile [C_out, BT] (96 KB for C_out=384, BT=64)
        std::vector<float> out_tile(static_cast<size_t>(C_out) * BT, 0.0f);
        // Thread-local L1-resident packed input [3][BK][BT] (24 KB)
        alignas(32) float x_pack[3][BK][BT];

        #pragma omp for schedule(static)
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int t0 = tile * BT;
            const int bt = std::min(BT, T_out - t0);
            const bool interior = (t0 * stride - PAD >= 0) && ((t0 + bt - 1) * stride + 2 - PAD < T_in);

            for (int cb = 0; cb < C_in; cb += BK) {
                const int bk = std::min(BK, C_in - cb);
                const bool is_first = (cb == 0);
                const bool is_last  = (cb + bk >= C_in);

                // Pack X[cb..cb+bk-1, t_in] -> x_pack[0..2][bi][0..bt-1]
                if (interior && stride == 1) {
                    for (int bi = 0; bi < bk; ++bi) {
                        const float* x_row = X + static_cast<size_t>(cb + bi) * T_in + t0;
                        std::memcpy(x_pack[0][bi], x_row - 1, static_cast<size_t>(bt) * sizeof(float));
                        std::memcpy(x_pack[1][bi], x_row,     static_cast<size_t>(bt) * sizeof(float));
                        std::memcpy(x_pack[2][bi], x_row + 1, static_cast<size_t>(bt) * sizeof(float));
                    }
                } else if (interior && stride == 2) {
                    for (int bi = 0; bi < bk; ++bi) {
                        const float* x_row = X + static_cast<size_t>(cb + bi) * T_in;
                        float* p0 = x_pack[0][bi];
                        float* p1 = x_pack[1][bi];
                        float* p2 = x_pack[2][bi];
                        for (int j = 0; j < bt; ++j) {
                            const int ti = (t0 + j) * 2;
                            p0[j] = x_row[ti - 1];
                            p1[j] = x_row[ti];
                            p2[j] = x_row[ti + 1];
                        }
                    }
                } else {
                    for (int bi = 0; bi < bk; ++bi) {
                        const float* x_row = X + static_cast<size_t>(cb + bi) * T_in;
                        float* p0 = x_pack[0][bi];
                        float* p1 = x_pack[1][bi];
                        float* p2 = x_pack[2][bi];
                        for (int j = 0; j < bt; ++j) {
                            const int ti = (t0 + j) * stride - PAD;
                            p0[j] = (ti     >= 0 && ti     < T_in) ? x_row[ti]     : 0.0f;
                            p1[j] = (ti + 1 >= 0 && ti + 1 < T_in) ? x_row[ti + 1] : 0.0f;
                            p2[j] = (ti + 2 >= 0 && ti + 2 < T_in) ? x_row[ti + 2] : 0.0f;
                        }
                    }
                }

                // 6-channel x 16-time-step register-blocked AVX2+FMA microkernel
                int co = 0;
                for (; co + 6 <= C_out; co += 6) {
                    const float* w0 = W + (static_cast<size_t>(co + 0) * C_in + cb) * K;
                    const float* w1 = W + (static_cast<size_t>(co + 1) * C_in + cb) * K;
                    const float* w2 = W + (static_cast<size_t>(co + 2) * C_in + cb) * K;
                    const float* w3 = W + (static_cast<size_t>(co + 3) * C_in + cb) * K;
                    const float* w4 = W + (static_cast<size_t>(co + 4) * C_in + cb) * K;
                    const float* w5 = W + (static_cast<size_t>(co + 5) * C_in + cb) * K;

                    int j = 0;
                    for (; j + 16 <= bt; j += 16) {
                        __m256 a00, a01, a10, a11, a20, a21;
                        __m256 a30, a31, a40, a41, a50, a51;

                        if (is_first) {
                            a00 = a01 = _mm256_set1_ps(bias[co + 0]);
                            a10 = a11 = _mm256_set1_ps(bias[co + 1]);
                            a20 = a21 = _mm256_set1_ps(bias[co + 2]);
                            a30 = a31 = _mm256_set1_ps(bias[co + 3]);
                            a40 = a41 = _mm256_set1_ps(bias[co + 4]);
                            a50 = a51 = _mm256_set1_ps(bias[co + 5]);
                        } else {
                            a00 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j]);
                            a01 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j + 8]);
                            a10 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j]);
                            a11 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j + 8]);
                            a20 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j]);
                            a21 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j + 8]);
                            a30 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j]);
                            a31 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j + 8]);
                            a40 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j]);
                            a41 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j + 8]);
                            a50 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j]);
                            a51 = _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j + 8]);
                        }

                        for (int bi = 0; bi < bk; ++bi) {
                            const int woff = bi * 3;
                            for (int k = 0; k < 3; ++k) {
                                const __m256 xv0 = _mm256_load_ps(&x_pack[k][bi][j]);
                                const __m256 xv1 = _mm256_load_ps(&x_pack[k][bi][j + 8]);

                                __m256 wv = _mm256_broadcast_ss(w0 + woff + k);
                                a00 = _mm256_fmadd_ps(xv0, wv, a00);
                                a01 = _mm256_fmadd_ps(xv1, wv, a01);

                                wv = _mm256_broadcast_ss(w1 + woff + k);
                                a10 = _mm256_fmadd_ps(xv0, wv, a10);
                                a11 = _mm256_fmadd_ps(xv1, wv, a11);

                                wv = _mm256_broadcast_ss(w2 + woff + k);
                                a20 = _mm256_fmadd_ps(xv0, wv, a20);
                                a21 = _mm256_fmadd_ps(xv1, wv, a21);

                                wv = _mm256_broadcast_ss(w3 + woff + k);
                                a30 = _mm256_fmadd_ps(xv0, wv, a30);
                                a31 = _mm256_fmadd_ps(xv1, wv, a31);

                                wv = _mm256_broadcast_ss(w4 + woff + k);
                                a40 = _mm256_fmadd_ps(xv0, wv, a40);
                                a41 = _mm256_fmadd_ps(xv1, wv, a41);

                                wv = _mm256_broadcast_ss(w5 + woff + k);
                                a50 = _mm256_fmadd_ps(xv0, wv, a50);
                                a51 = _mm256_fmadd_ps(xv1, wv, a51);
                            }
                        }

                        if (is_last) {
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 0) * T_out + t0 + j,     v24::avx2_gelu_ps(a00));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 0) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a01));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 1) * T_out + t0 + j,     v24::avx2_gelu_ps(a10));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 1) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a11));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 2) * T_out + t0 + j,     v24::avx2_gelu_ps(a20));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 2) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a21));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 3) * T_out + t0 + j,     v24::avx2_gelu_ps(a30));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 3) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a31));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 4) * T_out + t0 + j,     v24::avx2_gelu_ps(a40));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 4) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a41));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 5) * T_out + t0 + j,     v24::avx2_gelu_ps(a50));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 5) * T_out + t0 + j + 8, v24::avx2_gelu_ps(a51));
                        } else {
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j],     a00);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j + 8], a01);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j],     a10);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j + 8], a11);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j],     a20);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j + 8], a21);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j],     a30);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j + 8], a31);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j],     a40);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j + 8], a41);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j],     a50);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j + 8], a51);
                        }
                    }

                    // 8-wide tail inside bt
                    for (; j + 8 <= bt; j += 8) {
                        __m256 a0 = is_first ? _mm256_set1_ps(bias[co + 0]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j]);
                        __m256 a1 = is_first ? _mm256_set1_ps(bias[co + 1]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j]);
                        __m256 a2 = is_first ? _mm256_set1_ps(bias[co + 2]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j]);
                        __m256 a3 = is_first ? _mm256_set1_ps(bias[co + 3]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j]);
                        __m256 a4 = is_first ? _mm256_set1_ps(bias[co + 4]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j]);
                        __m256 a5 = is_first ? _mm256_set1_ps(bias[co + 5]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j]);

                        for (int bi = 0; bi < bk; ++bi) {
                            const int woff = bi * 3;
                            for (int k = 0; k < 3; ++k) {
                                const __m256 xv = _mm256_load_ps(&x_pack[k][bi][j]);
                                a0 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w0 + woff + k), a0);
                                a1 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w1 + woff + k), a1);
                                a2 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w2 + woff + k), a2);
                                a3 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w3 + woff + k), a3);
                                a4 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w4 + woff + k), a4);
                                a5 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(w5 + woff + k), a5);
                            }
                        }

                        if (is_last) {
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 0) * T_out + t0 + j, v24::avx2_gelu_ps(a0));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 1) * T_out + t0 + j, v24::avx2_gelu_ps(a1));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 2) * T_out + t0 + j, v24::avx2_gelu_ps(a2));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 3) * T_out + t0 + j, v24::avx2_gelu_ps(a3));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 4) * T_out + t0 + j, v24::avx2_gelu_ps(a4));
                            _mm256_storeu_ps(Out + static_cast<size_t>(co + 5) * T_out + t0 + j, v24::avx2_gelu_ps(a5));
                        } else {
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 0) * BT + j], a0);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 1) * BT + j], a1);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 2) * BT + j], a2);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 3) * BT + j], a3);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 4) * BT + j], a4);
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co + 5) * BT + j], a5);
                        }
                    }

                    // Scalar tail for bt % 8
                    for (; j < bt; ++j) {
                        for (int r = 0; r < 6; ++r) {
                            const float* wr = W + (static_cast<size_t>(co + r) * C_in + cb) * K;
                            float acc = is_first ? bias[co + r] : out_tile[static_cast<size_t>(co + r) * BT + j];
                            for (int bi = 0; bi < bk; ++bi) {
                                const int woff = bi * 3;
                                acc += x_pack[0][bi][j] * wr[woff + 0]
                                     + x_pack[1][bi][j] * wr[woff + 1]
                                     + x_pack[2][bi][j] * wr[woff + 2];
                            }
                            if (is_last) {
                                Out[static_cast<size_t>(co + r) * T_out + t0 + j] =
                                    0.5f * acc * (1.0f + std::erff(acc * inv_sqrt2));
                            } else {
                                out_tile[static_cast<size_t>(co + r) * BT + j] = acc;
                            }
                        }
                    }
                }

                // Remaining output channels (C_out % 6)
                for (; co < C_out; ++co) {
                    const float* w0 = W + (static_cast<size_t>(co) * C_in + cb) * K;
                    int j = 0;
                    for (; j + 8 <= bt; j += 8) {
                        __m256 a0 = is_first ? _mm256_set1_ps(bias[co]) : _mm256_loadu_ps(&out_tile[static_cast<size_t>(co) * BT + j]);
                        for (int bi = 0; bi < bk; ++bi) {
                            const int woff = bi * 3;
                            for (int k = 0; k < 3; ++k) {
                                a0 = _mm256_fmadd_ps(_mm256_load_ps(&x_pack[k][bi][j]), _mm256_broadcast_ss(w0 + woff + k), a0);
                            }
                        }
                        if (is_last) {
                            _mm256_storeu_ps(Out + static_cast<size_t>(co) * T_out + t0 + j, v24::avx2_gelu_ps(a0));
                        } else {
                            _mm256_storeu_ps(&out_tile[static_cast<size_t>(co) * BT + j], a0);
                        }
                    }
                    for (; j < bt; ++j) {
                        float acc = is_first ? bias[co] : out_tile[static_cast<size_t>(co) * BT + j];
                        for (int bi = 0; bi < bk; ++bi) {
                            const int woff = bi * 3;
                            acc += x_pack[0][bi][j] * w0[woff + 0]
                                 + x_pack[1][bi][j] * w0[woff + 1]
                                 + x_pack[2][bi][j] * w0[woff + 2];
                        }
                        if (is_last) {
                            Out[static_cast<size_t>(co) * T_out + t0 + j] =
                                0.5f * acc * (1.0f + std::erff(acc * inv_sqrt2));
                        } else {
                            out_tile[static_cast<size_t>(co) * BT + j] = acc;
                        }
                    }
                }
            }
        }
    }
}

} // namespace northstar::kernels::v26
