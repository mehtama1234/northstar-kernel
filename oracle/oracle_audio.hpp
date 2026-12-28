#pragma once
// Exact FP64-accumulated reference oracles and naive scalar FP32 baselines
// for NorthStar-Kernel v9.0 Track 1:
//   Whisper / Speech AI Front-End Pipeline
//     30s 16kHz audio (480,000 samples) -> 3,000 STFT frames (N_WIN=400, N_FFT=512, HOP=160)
//     -> 80-bin Log-Mel Spectrogram [80, 3000]
//     -> Conv1D + GELU Stem 1 (80 -> 384, k=3, pad=1, s=1) -> [384, 3000]
//     -> Conv1D + GELU Stem 2 (384 -> 384, k=3, pad=1, s=2) -> [384, 1500]
//
// Tensor layouts (channel-major, matching Whisper / PyTorch Conv1d):
//   Audio:     [n_samples]                   (16kHz PCM float32)
//   Mel FB:    [n_mels, n_fft/2 + 1]         ([80, 257])
//   Log-Mel:   [n_mels, n_frames]            ([80, 3000])
//   Conv1D X:  [C_in, T_in]
//   Conv1D W:  [C_out, C_in, 3]
//   Conv1D b:  [C_out]
//   Conv1D Y:  [C_out, T_out]

#include "oracle_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include <omp.h>

namespace northstar::oracle {

constexpr int WHISPER_SAMPLE_RATE = 16000;
constexpr int WHISPER_AUDIO_SECS  = 30;
constexpr int WHISPER_N_SAMPLES   = WHISPER_SAMPLE_RATE * WHISPER_AUDIO_SECS; // 480,000
constexpr int WHISPER_N_WIN       = 400;
constexpr int WHISPER_N_FFT       = 512;
constexpr int WHISPER_N_FREQ      = WHISPER_N_FFT / 2 + 1; // 257
constexpr int WHISPER_HOP         = 160;
constexpr int WHISPER_N_FRAMES    = 3000;
constexpr int WHISPER_N_MELS      = 80;
constexpr double WHISPER_LOG_FLOOR = 1e-10;
constexpr double WHISPER_PI        = 3.14159265358979323846264338327950288;

// Build periodic Hann window of length n_win: 0.5 * (1 - cos(2*pi*n / n_win))
inline void build_hann_window_fp64(int n_win, std::vector<double>& win) {
    win.resize(static_cast<size_t>(n_win));
    for (int n = 0; n < n_win; ++n) {
        win[n] = 0.5 * (1.0 - std::cos(2.0 * WHISPER_PI * static_cast<double>(n) / static_cast<double>(n_win)));
    }
}

// Build Slaney-style triangular Mel filterbank [n_mels, n_fft/2 + 1]
inline void build_mel_filterbank_fp32(
    int n_mels, int n_fft, int sample_rate,
    std::vector<float>& mel_fb
) {
    const int n_freq = n_fft / 2 + 1;
    mel_fb.assign(static_cast<size_t>(n_mels) * n_freq, 0.0f);

    auto hz_to_mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };

    const double f_min = 0.0;
    const double f_max = static_cast<double>(sample_rate) * 0.5;
    const double m_min = hz_to_mel(f_min);
    const double m_max = hz_to_mel(f_max);

    std::vector<double> f_pts(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        double m = m_min + (m_max - m_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        f_pts[i] = mel_to_hz(m);
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_freq));
    for (int k = 0; k < n_freq; ++k) {
        fft_freqs[k] = (static_cast<double>(sample_rate) * static_cast<double>(k)) / static_cast<double>(n_fft);
    }

    for (int m = 0; m < n_mels; ++m) {
        const double f_left   = f_pts[m];
        const double f_center = f_pts[m + 1];
        const double f_right  = f_pts[m + 2];
        const double enorm    = 2.0 / std::max(f_right - f_left, 1e-12);

        for (int k = 0; k < n_freq; ++k) {
            const double f = fft_freqs[k];
            double w = 0.0;
            if (f >= f_left && f <= f_center && f_center > f_left) {
                w = (f - f_left) / (f_center - f_left);
            } else if (f > f_center && f <= f_right && f_right > f_center) {
                w = (f_right - f) / (f_right - f_center);
            }
            mel_fb[static_cast<size_t>(m) * n_freq + k] = static_cast<float>(w * enorm);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Exact FP64 References
// ---------------------------------------------------------------------------

// Exact FP64 Log-Mel Spectrogram:
//   Hann window (N_WIN=400, zero-padded to N_FFT=512, HOP=160, n_frames=3000)
//   -> Exact FP64 DFT power spectrum (257 bins)
//   -> [n_mels x 257] Mel filterbank matmul
//   -> log10(max(val, 1e-10))
//   Output layout: out[m * n_frames + t]
inline void ref_log_mel_fp64(
    const float* audio,
    int n_samples,
    const float* mel_fb,
    int n_mels,
    int n_frames,
    int n_win,
    int n_fft,
    int hop,
    float* out
) {
    const int n_freq = n_fft / 2 + 1;
    std::vector<double> win;
    build_hann_window_fp64(n_win, win);

    // Precompute exact FP64 DFT cosine/sine tables: [n_freq, n_win]
    // (samples n_win .. n_fft-1 are zero-padded so they contribute 0)
    std::vector<double> cos_tbl(static_cast<size_t>(n_freq) * n_win);
    std::vector<double> sin_tbl(static_cast<size_t>(n_freq) * n_win);
    for (int k = 0; k < n_freq; ++k) {
        const double ang_step = 2.0 * WHISPER_PI * static_cast<double>(k) / static_cast<double>(n_fft);
        for (int n = 0; n < n_win; ++n) {
            const double ang = ang_step * static_cast<double>(n);
            cos_tbl[static_cast<size_t>(k) * n_win + n] = std::cos(ang);
            sin_tbl[static_cast<size_t>(k) * n_win + n] = std::sin(ang);
        }
    }

    #pragma omp parallel
    {
        std::vector<double> frame(static_cast<size_t>(n_win));
        std::vector<double> power(static_cast<size_t>(n_freq));

        #pragma omp for schedule(static)
        for (int t = 0; t < n_frames; ++t) {
            const int base = t * hop;
            for (int n = 0; n < n_win; ++n) {
                const int idx = base + n;
                const double s = (idx >= 0 && idx < n_samples) ? static_cast<double>(audio[idx]) : 0.0;
                frame[n] = s * win[n];
            }

            for (int k = 0; k < n_freq; ++k) {
                const double* ck = cos_tbl.data() + static_cast<size_t>(k) * n_win;
                const double* sk = sin_tbl.data() + static_cast<size_t>(k) * n_win;
                double re = 0.0;
                double im = 0.0;
                for (int n = 0; n < n_win; ++n) {
                    const double x = frame[n];
                    re += x * ck[n];
                    im -= x * sk[n];
                }
                power[k] = re * re + im * im;
            }

            for (int m = 0; m < n_mels; ++m) {
                const float* fb_row = mel_fb + static_cast<size_t>(m) * n_freq;
                double mel_val = 0.0;
                for (int k = 0; k < n_freq; ++k) {
                    mel_val += static_cast<double>(fb_row[k]) * power[k];
                }
                const double clamped = std::max(mel_val, WHISPER_LOG_FLOOR);
                out[static_cast<size_t>(m) * n_frames + t] = static_cast<float>(std::log10(clamped));
            }
        }
    }
}

// Exact FP64 1D Convolution (kernel=3, pad=1, stride=s) + bias + exact GELU:
//   GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2)))
//   X: [C_in, T_in], W: [C_out, C_in, 3], bias: [C_out], Out: [C_out, T_out]
inline void ref_conv1d_gelu_fp64(
    int C_in, int C_out, int T_in, int stride,
    const float* X,
    const float* W,
    const float* bias,
    float* Out
) {
    constexpr int K = 3;
    constexpr int PAD = 1;
    constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
    const int T_out = (T_in + 2 * PAD - K) / stride + 1;

    #pragma omp parallel for schedule(static)
    for (int co = 0; co < C_out; ++co) {
        const float* w_co = W + static_cast<size_t>(co) * C_in * K;
        float* out_co = Out + static_cast<size_t>(co) * T_out;
        const double b = static_cast<double>(bias[co]);

        for (int to = 0; to < T_out; ++to) {
            const int ti_base = to * stride - PAD;
            double acc = b;
            for (int ci = 0; ci < C_in; ++ci) {
                const float* x_ci = X + static_cast<size_t>(ci) * T_in;
                const float* w_ci = w_co + static_cast<size_t>(ci) * K;
                for (int k = 0; k < K; ++k) {
                    const int ti = ti_base + k;
                    if (ti >= 0 && ti < T_in) {
                        acc += static_cast<double>(x_ci[ti]) * static_cast<double>(w_ci[k]);
                    }
                }
            }
            const double gelu = 0.5 * acc * (1.0 + std::erf(acc * inv_sqrt2));
            out_co[to] = static_cast<float>(gelu);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Naive Scalar FP32 Baselines (Single-Threaded, No AVX2, No OpenMP)
// ---------------------------------------------------------------------------

// Naive scalar FP32 Cooley-Tukey radix-2 512-pt FFT + Mel filterbank + log10
inline void baseline_log_mel_scalar_fp32(
    const float* audio,
    int n_samples,
    const float* mel_fb,
    int n_mels,
    int n_frames,
    int n_win,
    int n_fft,
    int hop,
    float* out
) {
    const int n_freq = n_fft / 2 + 1;
    std::vector<float> win(static_cast<size_t>(n_win));
    for (int n = 0; n < n_win; ++n) {
        win[n] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(WHISPER_PI) * static_cast<float>(n) / static_cast<float>(n_win)));
    }

    // Bit-reversal table for n_fft (power of 2)
    int log2n = 0;
    while ((1 << log2n) < n_fft) ++log2n;
    std::vector<int> bitrev(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i) {
        int r = 0;
        for (int b = 0; b < log2n; ++b) {
            r = (r << 1) | ((i >> b) & 1);
        }
        bitrev[i] = r;
    }

    // Twiddle tables per butterfly stage
    std::vector<float> tw_re(static_cast<size_t>(n_fft / 2));
    std::vector<float> tw_im(static_cast<size_t>(n_fft / 2));
    for (int k = 0; k < n_fft / 2; ++k) {
        double ang = -2.0 * WHISPER_PI * static_cast<double>(k) / static_cast<double>(n_fft);
        tw_re[k] = static_cast<float>(std::cos(ang));
        tw_im[k] = static_cast<float>(std::sin(ang));
    }

    std::vector<float> re(static_cast<size_t>(n_fft));
    std::vector<float> im(static_cast<size_t>(n_fft));
    std::vector<float> power(static_cast<size_t>(n_freq));

    for (int t = 0; t < n_frames; ++t) {
        const int base = t * hop;
        for (int i = 0; i < n_fft; ++i) {
            int br = bitrev[i];
            float val = 0.0f;
            if (br < n_win) {
                int idx = base + br;
                if (idx >= 0 && idx < n_samples) {
                    val = audio[idx] * win[br];
                }
            }
            re[i] = val;
            im[i] = 0.0f;
        }

        // Radix-2 DIT Cooley-Tukey FFT
        for (int s = 1; s <= log2n; ++s) {
            const int m = 1 << s;
            const int half = m >> 1;
            const int step = n_fft >> s;
            for (int k = 0; k < n_fft; k += m) {
                for (int j = 0; j < half; ++j) {
                    const float wr = tw_re[j * step];
                    const float wi = tw_im[j * step];
                    const int i0 = k + j;
                    const int i1 = i0 + half;
                    const float tr = wr * re[i1] - wi * im[i1];
                    const float ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] = re[i0] + tr;
                    im[i0] = im[i0] + ti;
                }
            }
        }

        for (int k = 0; k < n_freq; ++k) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        for (int m = 0; m < n_mels; ++m) {
            const float* fb_row = mel_fb + static_cast<size_t>(m) * n_freq;
            float mel_val = 0.0f;
            for (int k = 0; k < n_freq; ++k) {
                mel_val += fb_row[k] * power[k];
            }
            const float clamped = (mel_val > 1e-10f) ? mel_val : 1e-10f;
            out[static_cast<size_t>(m) * n_frames + t] = std::log10(clamped);
        }
    }
}

// Naive scalar FP32 Conv1D (kernel=3, pad=1, stride=s) + bias + GELU
inline void baseline_conv1d_gelu_scalar_fp32(
    int C_in, int C_out, int T_in, int stride,
    const float* X,
    const float* W,
    const float* bias,
    float* Out
) {
    constexpr int K = 3;
    constexpr int PAD = 1;
    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    const int T_out = (T_in + 2 * PAD - K) / stride + 1;

    for (int co = 0; co < C_out; ++co) {
        const float* w_co = W + static_cast<size_t>(co) * C_in * K;
        float* out_co = Out + static_cast<size_t>(co) * T_out;
        const float b = bias[co];

        for (int to = 0; to < T_out; ++to) {
            const int ti_base = to * stride - PAD;
            float acc = b;
            for (int ci = 0; ci < C_in; ++ci) {
                const float* x_ci = X + static_cast<size_t>(ci) * T_in;
                const float* w_ci = w_co + static_cast<size_t>(ci) * K;
                for (int k = 0; k < K; ++k) {
                    const int ti = ti_base + k;
                    if (ti >= 0 && ti < T_in) {
                        acc += x_ci[ti] * w_ci[k];
                    }
                }
            }
            out_co[to] = 0.5f * acc * (1.0f + std::erff(acc * inv_sqrt2));
        }
    }
}

} // namespace northstar::oracle
