#include "spatial.hpp"
#include "hrir_ku100.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>

namespace ally {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kSilence = 1e-5f;
constexpr double kSurroundHold = 1.0;
constexpr float kAmbienceDelaySec = 0.015f;
constexpr float kRoomSeconds = 0.45f;
constexpr float kSurroundTrim = 0.65313055f;       // 10^(-3.7/20)
// Was +4.4 dB: with it Game and Music on headphones came out ~5 dB louder
// than the input, every master louder than about -12 dBFS RMS ran into the
// limiter (block-wise gain, audible as pumping), and the bypass A/B compared
// against a louder signal. -0.6 dB puts pink noise back at unity.
constexpr float kStereoTrim = 0.9332543f;          // 10^(-0.6/20)
constexpr float kSpeakerTrimStereo = 0.7762471f;   // 10^(-2.2/20)
constexpr float kSpeakerTrimSurround = 0.3981072f; // 10^(-8.0/20)

#ifdef ALLY_ENABLE_NPU
// The host application provides both paths through Renderer::set_model_paths.
#endif
constexpr float kGlassesBassGain = 0.2589254f;     // 10^(2.0/20) - 1
constexpr float kUpmixMakeup = 1.3182567f;         // 10^(2.4/20)

struct ProfileParams {
    float dialogue;      // centre gain for the separated voice / STFT scene centre
    float passive_centre; // centre gain without the separator (Speech mono path)
    float room;
    float rt60;
    bool compress;
    float side_gain;
    float rear_gain;
};

ProfileParams get_profile_params(Profile p) {
    switch (p) {
        case Profile::Movie:
            // Listener in the middle of a warm cinema hall (0.40s, 0.21 mix).
            return {1.2589254f, 2.0f, 0.21f, 0.40f, true, 0.44f, 0.36f};
        case Profile::Music:
            // Smooth, enveloping concert hall (0.42s, 0.24 mix). Center (0°) is trimmed
            // to 0.80 (-1.9 dB) to compensate for binaural 0° summation and frontal pinna
            // gain so lead vocals sit naturally with the band instead of spiking on high notes.
            return {0.80f, 0.80f, 0.24f, 0.42f, false, 0.34f, 0.24f};
        case Profile::Speech:
            return {1.20f, 1.8f, 0.20f, 0.22f, true, 0.30f, 0.18f};
        case Profile::Game:
        default:
            // Tight, natural 3D room (0.28s, 0.17 mix) for out-of-head spatial awareness.
            return {1.0f, 1.0f, 0.17f, 0.28f, false, 0.40f, 0.32f};
    }
}

std::vector<float> convolve_poly(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> out(a.size() + b.size() - 1, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            out[i + j] += a[i] * b[j];
        }
    }
    return out;
}

// Deterministic xorshift32 PRNG + Box-Muller for synthetic room tail.
class Rng {
public:
    explicit Rng(uint32_t seed) : state_(seed ? seed : 1) {}
    uint32_t next_u32() {
        uint32_t x = state_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state_ = x;
        return x;
    }
    float uniform(float lo, float hi) {
        float t = static_cast<float>(next_u32() & 0xFFFFFF) / static_cast<float>(0x1000000);
        return lo + t * (hi - lo);
    }
    float normal() {
        float u1 = std::max(1e-7f, uniform(0.0f, 1.0f));
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * static_cast<float>(kPi) * u2);
    }

private:
    uint32_t state_;
};

std::vector<float> generate_room_response(float rt60, float sample_rate, uint32_t seed) {
    const int length = static_cast<int>(kRoomSeconds * sample_rate);
    std::vector<float> resp(4 * length, 0.0f); // (2 sends, 2 ears, length)

    BiquadFilter low_f, air_f;
    low_f.configure_lowpass_2nd(2500.0f, sample_rate, 1);
    // 2nd-order warm roll-off (3.8 kHz, -12 dB/oct) keeps direct >4 kHz treble 100%
    // pure and natural with zero comb-filter / plastic coloration from room reflections.
    air_f.configure_lowpass_2nd(3800.0f, sample_rate, 1);

    Rng rng(seed);
    std::vector<float> noise(length);
    std::vector<float> low(length);
    std::vector<float> tail(length);

    struct EarlyRef {
        float delay_s;
        float itd_s;
        float near_gain;
        float far_gain;
        float sign;
    };
    constexpr EarlyRef kEarlyRefs[] = {
        {0.0052f, 0.00000f, 0.78f, 0.78f,  1.0f},
        {0.0080f, 0.00036f, 0.68f, 0.44f, -1.0f},
        {0.0110f, 0.00004f, 0.62f, 0.60f,  1.0f},
        {0.0140f, -0.00038f, 0.42f, 0.58f, -1.0f},
        {0.0180f, 0.00030f, 0.40f, 0.32f,  1.0f},
        {0.0235f, -0.00024f, 0.28f, 0.32f, -1.0f},
        {0.0290f, 0.00008f, 0.24f, 0.22f,  1.0f},
    };

    double energy_sum = 0.0;
    for (int send = 0; send < 2; ++send) {
        for (int ear = 0; ear < 2; ++ear) {
            low_f.reset();
            air_f.reset();
            for (int i = 0; i < length; ++i) {
                noise[i] = rng.normal();
            }
            low_f.process(noise.data(), low.data(), 0, length);
            for (int i = 0; i < length; ++i) {
                float t = static_cast<float>(i) / sample_rate;
                float high = noise[i] - low[i];
                float d_low = std::exp(-6.91f * t / rt60);
                float d_high = std::exp(-6.91f * t / (rt60 * 0.45f));
                tail[i] = low[i] * d_low + high * d_high;
            }
            for (int i = 0; i < length; ++i) {
                float t = static_cast<float>(i) / sample_rate;
                float onset = std::clamp((t - 0.012f) / 0.022f, 0.0f, 1.0f);
                tail[i] *= onset;
            }
            const bool same_side = (send == ear);
            for (const auto& r : kEarlyRefs) {
                const float ear_delay = r.delay_s + (same_side ? 0.0f : r.itd_s) -
                                        (same_side && r.itd_s < 0.0f ? r.itd_s : 0.0f);
                const float gain = same_side ? r.near_gain : r.far_gain;
                const int idx = std::clamp(static_cast<int>(ear_delay * sample_rate), 1, length - 2);
                const float amp = gain * r.sign * 4.2f;
                tail[idx - 1] += amp * 0.25f;
                tail[idx]     += amp * 0.50f;
                tail[idx + 1] += amp * 0.25f;
            }
            air_f.process_inplace(tail.data(), 0, length);
            float* dst = &resp[(send * 2 + ear) * length];
            double path_e = 0.0;
            for (int i = 0; i < length; ++i) {
                dst[i] = tail[i];
                path_e += static_cast<double>(tail[i]) * tail[i];
            }
            energy_sum += path_e;
        }
    }
    float norm = static_cast<float>(std::sqrt(energy_sum / 4.0 + 1e-12));
    for (float& v : resp) {
        v /= norm;
    }
    return resp;
}

} // namespace

// --- BiquadFilter ---

void BiquadFilter::configure_lowpass_2nd(float cutoff_hz, float sample_rate, int channels) {
    double w0 = 2.0 * kPi * cutoff_hz / sample_rate;
    double c = std::cos(w0);
    double s = std::sin(w0);
    double alpha = s / std::sqrt(2.0);
    double a0 = 1.0 + alpha;
    b_ = {
        static_cast<float>(((1.0 - c) * 0.5) / a0),
        static_cast<float>((1.0 - c) / a0),
        static_cast<float>(((1.0 - c) * 0.5) / a0),
    };
    a_ = {1.0f, static_cast<float>((-2.0 * c) / a0), static_cast<float>((1.0 - alpha) / a0)};
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_highpass_2nd(float cutoff_hz, float sample_rate, int channels) {
    double w0 = 2.0 * kPi * cutoff_hz / sample_rate;
    double c = std::cos(w0);
    double s = std::sin(w0);
    double alpha = s / std::sqrt(2.0);
    double a0 = 1.0 + alpha;
    b_ = {
        static_cast<float>(((1.0 + c) * 0.5) / a0),
        static_cast<float>(-(1.0 + c) / a0),
        static_cast<float>(((1.0 + c) * 0.5) / a0),
    };
    a_ = {1.0f, static_cast<float>((-2.0 * c) / a0), static_cast<float>((1.0 - alpha) / a0)};
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_high_shelf(float freq_hz, float gain_db, float sample_rate,
                                       int channels) {
    const double A = std::pow(10.0, gain_db / 40.0);
    const double w0 = 2.0 * kPi * freq_hz / sample_rate;
    const double c = std::cos(w0);
    const double s = std::sin(w0);
    const double alpha = s / 2.0 * std::sqrt(2.0);
    const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
    const double a0 = (A + 1.0) - (A - 1.0) * c + two_sqrt_a_alpha;
    b_ = {
        static_cast<float>((A * ((A + 1.0) + (A - 1.0) * c + two_sqrt_a_alpha)) / a0),
        static_cast<float>((-2.0 * A * ((A - 1.0) + (A + 1.0) * c)) / a0),
        static_cast<float>((A * ((A + 1.0) + (A - 1.0) * c - two_sqrt_a_alpha)) / a0),
    };
    a_ = {
        1.0f,
        static_cast<float>((2.0 * ((A - 1.0) - (A + 1.0) * c)) / a0),
        static_cast<float>(((A + 1.0) - (A - 1.0) * c - two_sqrt_a_alpha) / a0),
    };
    channels_ = channels;
    order_ = 2;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::configure_highpass_1st(float cutoff_hz, float sample_rate, int channels) {
    double k = std::tan(kPi * cutoff_hz / sample_rate);
    double a0 = 1.0 + k;
    b_ = {static_cast<float>(1.0 / a0), static_cast<float>(-1.0 / a0)};
    a_ = {1.0f, static_cast<float>((k - 1.0) / a0)};
    channels_ = channels;
    order_ = 1;
    state_.assign(channels_ * order_, 0.0f);
}

void BiquadFilter::reset() {
    std::fill(state_.begin(), state_.end(), 0.0f);
}

void BiquadFilter::process(const float* in, float* out, int ch, int frames) {
    float* z = &state_[ch * order_];
    const int nb = static_cast<int>(b_.size());
    const int na = static_cast<int>(a_.size());
    for (int i = 0; i < frames; ++i) {
        float x = in[i];
        float y = b_[0] * x + (order_ > 0 ? z[0] : 0.0f);
        for (int k = 1; k < order_; ++k) {
            float bk = (k < nb) ? b_[k] : 0.0f;
            float ak = (k < na) ? a_[k] : 0.0f;
            z[k - 1] = z[k] + bk * x - ak * y;
        }
        if (order_ > 0) {
            float blast = (order_ < nb) ? b_[order_] : 0.0f;
            float alast = (order_ < na) ? a_[order_] : 0.0f;
            z[order_ - 1] = blast * x - alast * y;
        }
        out[i] = y;
    }
}

void BiquadFilter::process_inplace(float* buf, int ch, int frames) {
    process(buf, buf, ch, frames);
}

// --- DelayLine ---

void DelayLine::init(int channels, int delay_samples) {
    channels_ = channels;
    delay_ = std::max(1, delay_samples);
    pos_ = 0;
    buffer_.assign(channels_ * delay_, 0.0f);
}

void DelayLine::reset() {
    pos_ = 0;
    std::fill(buffer_.begin(), buffer_.end(), 0.0f);
}

void DelayLine::process(const float* in, float* out, int frames) {
    for (int i = 0; i < frames; ++i) {
        for (int c = 0; c < channels_; ++c) {
            float& slot = buffer_[c * delay_ + pos_];
            float delayed = slot;
            slot = in[c * frames + i];
            out[c * frames + i] = delayed;
        }
        pos_ = (pos_ + 1) % delay_;
    }
}

// --- Convolver ---

void Convolver::init(int sources, int ears, int length, const float* responses, bool diagonal) {
    sources_ = sources;
    ears_ = ears;
    diagonal_ = diagonal;
    length_ = length;
    parts_ = (length + kHop - 1) / kHop;
    const size_t bins = fft_.bins();
    sets_.clear();
    active_ = 0;
    history_.assign(parts_ * sources_ * bins, {0.0f, 0.0f});
    previous_.assign(sources_ * kHop, 0.0f);
    accum_.assign(ears_ * bins, {0.0f, 0.0f});
    frame_buf_.assign(2 * kHop, 0.0f);
    add_response_set(length, responses);
}

int Convolver::add_response_set(int length, const float* responses) {
    const size_t bins = fft_.bins();
    sets_.emplace_back(static_cast<size_t>(parts_) * sources_ * ears_ * bins, std::complex<float>{0.0f, 0.0f});
    auto& spectra = sets_.back();
    length = std::min(length, length_);
    std::vector<float> part_buf(2 * kHop, 0.0f);
    for (int s = 0; s < sources_; ++s) {
        for (int e = 0; e < ears_; ++e) {
            const float* src = &responses[(s * ears_ + e) * length];
            for (int p = 0; p < parts_; ++p) {
                std::fill(part_buf.begin(), part_buf.end(), 0.0f);
                int start = p * kHop;
                int count = std::min(kHop, length - start);
                if (count > 0) {
                    std::memcpy(part_buf.data(), src + start, count * sizeof(float));
                }
                std::complex<float>* dst = &spectra[((p * sources_ + s) * ears_ + e) * bins];
                fft_.forward(part_buf.data(), dst);
            }
        }
    }
    return static_cast<int>(sets_.size()) - 1;
}

void Convolver::reset() {
    hist_pos_ = 0;
    std::fill(history_.begin(), history_.end(), std::complex<float>{0.0f, 0.0f});
    std::fill(previous_.begin(), previous_.end(), 0.0f);
}

// Complex multiply-accumulate over an interleaved spectrum.
// Written on raw floats instead of std::complex: with std::complex the compiler
// keeps the operands in separate scalars and refuses to vectorise, which costs
// ~2.8x on the partitioned convolution (it is 84% of the DSP budget).
static inline void complex_mac(std::complex<float>* acc, const std::complex<float>* h,
                               const std::complex<float>* sp, size_t bins) {
    float* a = reinterpret_cast<float*>(acc);
    const float* x = reinterpret_cast<const float*>(h);
    const float* y = reinterpret_cast<const float*>(sp);
    for (size_t b = 0; b < bins; ++b) {
        const float xr = x[2 * b], xi = x[2 * b + 1];
        const float yr = y[2 * b], yi = y[2 * b + 1];
        a[2 * b] += xr * yr - xi * yi;
        a[2 * b + 1] += xr * yi + xi * yr;
    }
}

void Convolver::process(const float* in, float* out) {
    const size_t bins = fft_.bins();
    // History lives in a ring: shifting it down a partition every hop moved
    // 348 KB per block for the room convolver and cost more than the multiply.
    const size_t slice = sources_ * bins;
    std::complex<float>* newest = &history_[static_cast<size_t>(hist_pos_) * slice];
    for (int s = 0; s < sources_; ++s) {
        std::memcpy(frame_buf_.data(), &previous_[s * kHop], kHop * sizeof(float));
        std::memcpy(frame_buf_.data() + kHop, &in[s * kHop], kHop * sizeof(float));
        std::memcpy(&previous_[s * kHop], &in[s * kHop], kHop * sizeof(float));
        fft_.forward(frame_buf_.data(), &newest[s * bins]);
    }

    std::fill(accum_.begin(), accum_.end(), std::complex<float>{0.0f, 0.0f});
    const std::complex<float>* spectra = sets_[static_cast<size_t>(active_)].data();
    // Walk the ring backwards from the newest frame: partition p lives in slot
    // (hist_pos_ - p). One wrap-around, no per-iteration modulo.
    int slot = hist_pos_;
    if (diagonal_) {
        for (int p = 0; p < parts_; ++p) {
            for (int s = 0; s < sources_; ++s) {
                const auto* h = &history_[static_cast<size_t>(slot) * slice + s * bins];
                const auto* sp = &spectra[((p * sources_ + s) * ears_ + 0) * bins];
                complex_mac(&accum_[s * bins], h, sp, bins);
            }
            if (--slot < 0) slot = parts_ - 1;
        }
    } else {
        for (int p = 0; p < parts_; ++p) {
            for (int s = 0; s < sources_; ++s) {
                const auto* h = &history_[static_cast<size_t>(slot) * slice + s * bins];
                for (int e = 0; e < ears_; ++e) {
                    const auto* sp = &spectra[((p * sources_ + s) * ears_ + e) * bins];
                    complex_mac(&accum_[e * bins], h, sp, bins);
                }
            }
            if (--slot < 0) slot = parts_ - 1;
        }
    }
    hist_pos_ = (hist_pos_ + 1) % parts_;

    for (int e = 0; e < ears_; ++e) {
        fft_.inverse(&accum_[e * bins], frame_buf_.data());
        std::memcpy(&out[e * kHop], frame_buf_.data() + kHop, kHop * sizeof(float));
    }
}

// --- Dynamics ---

void Dynamics::init(float sample_rate) {
    sample_rate_ = sample_rate;
    k_high_.configure_highpass_2nd(100.0f, sample_rate, 2);
    k_shelf_.configure_highpass_1st(2000.0f, sample_rate, 2);
    lookahead_.init(2, kHop);
    momentary_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.4f));
    grow_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 10.0f));
    fall_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 8.0f));
    relax_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.5f));
    attack_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.003f));
    release_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.120f));
    reset();
}

void Dynamics::reset() {
    k_high_.reset();
    k_shelf_.reset();
    lookahead_.reset();
    mean_square_ = std::pow(10.0f, -20.0f / 10.0f);
    level_gain_db_ = 0.0f;
    envelope_db_ = -90.0f;
    pending_ = 1.0f;
    gain_ = 1.0f;
}

void Dynamics::update_leveler(const float* left, const float* right, bool enabled) {
    if (!enabled) {
        level_gain_db_ *= relax_;
        return;
    }
    k_high_.process(left, w_left_.data(), 0, kHop);
    k_high_.process(right, w_right_.data(), 1, kHop);
    k_shelf_.process(w_left_.data(), s_left_.data(), 0, kHop);
    k_shelf_.process(w_right_.data(), s_right_.data(), 1, kHop);

    double sum_l = 0.0, sum_r = 0.0;
    for (int i = 0; i < kHop; ++i) {
        float wl = w_left_[i] + 0.585f * s_left_[i];
        float wr = w_right_[i] + 0.585f * s_right_[i];
        sum_l += wl * wl;
        sum_r += wr * wr;
    }
    float power = static_cast<float>((sum_l + sum_r) / static_cast<double>(kHop));
    mean_square_ = momentary_ * mean_square_ + (1.0f - momentary_) * power;
    float loudness = -0.691f + 10.0f * std::log10(mean_square_ + 1e-12f);
    if (loudness <= -50.0f) {
        return;
    }
    float wanted = std::clamp(-20.0f - loudness, -12.0f, 12.0f);
    float coeff = (wanted > level_gain_db_) ? grow_ : fall_;
    level_gain_db_ = coeff * level_gain_db_ + (1.0f - coeff) * wanted;
}

float Dynamics::compute_compressor(const float* left, const float* right, float gain_db) {
    double sum = 0.0;
    for (int i = 0; i < kHop; ++i) {
        sum += left[i] * left[i] + right[i] * right[i];
    }
    float ms = static_cast<float>(sum / (2.0 * kHop));
    float level = 10.0f * std::log10(ms + 1e-12f) + gain_db;
    float coeff = (level > envelope_db_) ? attack_ : release_;
    envelope_db_ = coeff * envelope_db_ + (1.0f - coeff) * level;
    constexpr float kThresholdDb = -14.0f;
    constexpr float kRatio = 3.0f;
    constexpr float kKneeDb = 6.0f;
    float over = envelope_db_ - kThresholdDb;
    float half = kKneeDb * 0.5f;
    float slope = 1.0f - 1.0f / kRatio;
    if (over <= -half) return 0.0f;
    if (over < half) return slope * (over + half) * (over + half) / (2.0f * kKneeDb);
    return slope * over;
}

void Dynamics::process(float* left, float* right, bool leveler, bool compress) {
    update_leveler(left, right, leveler);
    float gain_db = level_gain_db_;
    if (compress) {
        gain_db -= compute_compressor(left, right, gain_db);
    }
    float incoming = std::pow(10.0f, gain_db / 20.0f);

    std::memcpy(del_in_.data(), left, kHop * sizeof(float));
    std::memcpy(del_in_.data() + kHop, right, kHop * sizeof(float));
    lookahead_.process(del_in_.data(), del_out_.data(), kHop);

    float own_peak = 1e-12f;
    float next_peak = 1e-12f;
    for (int i = 0; i < 2 * kHop; ++i) {
        own_peak = std::max(own_peak, std::abs(del_out_[i]));
        next_peak = std::max(next_peak, std::abs(del_in_[i]));
    }
    constexpr float kCeiling = 0.89f;
    float end = std::min({pending_, kCeiling / own_peak, kCeiling / next_peak});
    if (end > gain_) {
        end = gain_ + (end - gain_) * 0.05f;
    }
    float step = (end - gain_) / static_cast<float>(std::max(1, kHop - 1));
    for (int i = 0; i < kHop; ++i) {
        float g = gain_ + step * static_cast<float>(i);
        float l = del_out_[i] * g;
        float r = del_out_[kHop + i] * g;
        auto softclip = [](float x) {
            float ax = std::abs(x);
            if (ax > 0.95f) {
                float s = (x >= 0.0f) ? 1.0f : -1.0f;
                return s * (0.95f + 0.05f * std::tanh((ax - 0.95f) / 0.05f));
            }
            return x;
        };
        left[i] = softclip(l);
        right[i] = softclip(r);
    }
    gain_ = end;
    pending_ = incoming;
}

// --- CrosstalkWidener ---

void CrosstalkWidener::init(float sample_rate) {
    BiquadFilter hp, lp;
    hp.configure_highpass_2nd(250.0f, sample_rate, 1);
    lp.configure_lowpass_2nd(6000.0f, sample_rate, 1);
    auto b_bp = convolve_poly(hp.b_, lp.b_);
    auto a_bp = convolve_poly(hp.a_, lp.a_);

    constexpr float kDelay = 75e-6f;
    constexpr float kGain = 0.55f;
    std::vector<float> taps(16, 0.0f);
    for (int order = 1; order <= 2; ++order) {
        float weight = (order == 1) ? kGain : (kGain * kGain);
        float pos = order * kDelay * sample_rate;
        int whole = std::min(14, static_cast<int>(pos));
        float frac = pos - whole;
        taps[whole] += weight * (1.0f - frac);
        taps[whole + 1] += weight * frac;
    }
    filter_.b_ = convolve_poly(b_bp, taps);
    filter_.a_ = a_bp;
    filter_.channels_ = 1;
    filter_.order_ = static_cast<int>(std::max(filter_.a_.size(), filter_.b_.size())) - 1;
    filter_.state_.assign(filter_.order_, 0.0f);
}

void CrosstalkWidener::reset() {
    filter_.reset();
}

void CrosstalkWidener::process(float* left, float* right) {
    for (int i = 0; i < kHop; ++i) {
        side_[i] = 0.5f * (left[i] - right[i]);
    }
    filter_.process(side_.data(), extra_.data(), 0, kHop);
    for (int i = 0; i < kHop; ++i) {
        left[i] += extra_[i];
        right[i] -= extra_[i];
    }
}

// --- CoherenceUpmix ---

void CoherenceUpmix::init(float sample_rate) {
    sample_rate_ = sample_rate;
    constexpr double kTwoPi = 2.0 * kPi;
    window_.resize(kN);
    for (int i = 0; i < kN; ++i) {
        window_[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(kTwoPi * i / kN)));
    }
    alpha_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.06f));
    for (auto& h : history_) h.assign(kN, 0.0f);
    for (auto& s : spec_) s.assign(kBins, {0.0f, 0.0f});
    for (auto& s : out_spec_) s.assign(kBins, {0.0f, 0.0f});
    for (auto& o : ola_) o.assign(kN, 0.0f);
    frame_.assign(kN, 0.0f);
    pll_.assign(kBins, 0.0f);
    prr_.assign(kBins, 0.0f);
    plr_.assign(kBins, {0.0f, 0.0f});
}

void CoherenceUpmix::reset() {
    for (auto& h : history_) std::fill(h.begin(), h.end(), 0.0f);
    for (auto& o : ola_) std::fill(o.begin(), o.end(), 0.0f);
    std::fill(pll_.begin(), pll_.end(), 0.0f);
    std::fill(prr_.begin(), prr_.end(), 0.0f);
    std::fill(plr_.begin(), plr_.end(), std::complex<float>{0.0f, 0.0f});
}

void CoherenceUpmix::process_scene(const float* l, const float* r, Profile profile,
                                   float* front_l, float* front_r, float* centre,
                                   float* side_l, float* side_r, float* rear_l, float* rear_r) {
    const float* in[2] = {l, r};
    for (int c = 0; c < 2; ++c) {
        auto& h = history_[c];
        std::memmove(h.data(), h.data() + kHop, (kN - kHop) * sizeof(float));
        std::memcpy(h.data() + kN - kHop, in[c], kHop * sizeof(float));
        for (int i = 0; i < kN; ++i) frame_[i] = h[i] * window_[i];
        fft_.forward(frame_.data(), spec_[c].data());
    }
    const float a = alpha_;
    const float bin_hz = sample_rate_ / static_cast<float>(kN);
    const bool is_speech = (profile == Profile::Speech);
    const bool is_movie = (profile == Profile::Movie);
    const bool is_music = (profile == Profile::Music);
    const float max_side_send = is_speech ? 0.08f : (is_music ? 0.16f : (is_movie ? 0.26f : 0.24f));
    const float amb_side_gain = is_speech ? 0.14f : (is_music ? 0.46f : (is_movie ? 0.52f : 0.48f));
    const float front_edge_gain = is_speech ? 1.0f : (is_music ? 1.06f : 1.08f);

    for (int k = 0; k < kBins; ++k) {
        const std::complex<float> L = spec_[0][k], R = spec_[1][k];
        const float nl = std::norm(L), nr = std::norm(R);
        pll_[k] = a * pll_[k] + (1.0f - a) * nl;
        prr_[k] = a * prr_[k] + (1.0f - a) * nr;
        plr_[k] = a * plr_[k] + (1.0f - a) * (L * std::conj(R));

        const float total = pll_[k] + prr_[k];
        const float coherence = std::min(1.0f, std::abs(plr_[k]) / std::sqrt(pll_[k] * prr_[k] + 1e-24f));
        const float pan = (pll_[k] - prr_[k]) / (total + 1e-24f);
        const float abs_pan = std::abs(pan);
        const float centred = (1.0f - abs_pan) * (1.0f - abs_pan);
        const float ambient = (1.0f - coherence) * (1.0f - abs_pan);
        const float direct = 1.0f - ambient;

        const float freq = k * bin_hz;
        const float sub_w = std::clamp((130.0f - freq) / 50.0f, 0.0f, 1.0f);
        const float inst_lo = std::clamp((freq - 180.0f) / 140.0f, 0.0f, 1.0f);
        const float inst_hi = std::clamp((5000.0f - freq) / 1800.0f, 0.0f, 1.0f);
        const float inst_w = inst_lo * inst_hi;

        const std::complex<float> dl = direct * L;
        const std::complex<float> dr = direct * R;

        float centre_w = centred;
        if (is_speech) {
            centre_w = 0.65f + 0.35f * centred;
        } else if (is_movie && freq >= 200.0f && freq <= 4500.0f) {
            centre_w = 1.0f - abs_pan;
        } else if (is_music) {
            centre_w = 0.85f * centred;
        }
        const std::complex<float> mid = 0.5f * (1.0f - sub_w) * centre_w * (dl + dr);
        const std::complex<float> fl_base = dl - mid;
        const std::complex<float> fr_base = dr - mid;
        float centre_pinna_trim = 1.0f;
        if (is_music && freq > 600.0f && freq < 5000.0f) {
            const float mid_up = std::clamp((freq - 600.0f) / 600.0f, 0.0f, 1.0f);
            const float hi_up  = std::clamp((freq - 1600.0f) / 800.0f, 0.0f, 1.0f);
            const float dn     = std::clamp((5000.0f - freq) / 1000.0f, 0.0f, 1.0f);
            centre_pinna_trim = 1.0f - (0.10f * mid_up + 0.09f * hi_up) * dn;
        }

        const float send = max_side_send * abs_pan * inst_w;
        const float keep = std::sqrt(std::max(0.0f, 1.0f - send * send));

        const float amb_scale = is_speech ? 0.12f : (1.0f - 0.80f * sub_w);
        const std::complex<float> stereo_diff = 0.5f * (L - R);
        const float wrap_base = is_speech ? 0.0f : (is_music ? 0.14f : (is_movie ? 0.10f : 0.08f));
        const float wrap_send = wrap_base * inst_w;
        const std::complex<float> al = (ambient * amb_scale) * L + wrap_send * stereo_diff;
        const std::complex<float> ar = (ambient * amb_scale) * R - wrap_send * stereo_diff;

        out_spec_[0][k] = fl_base * (keep * front_edge_gain);
        out_spec_[1][k] = fr_base * (keep * front_edge_gain);
        out_spec_[2][k] = mid * centre_pinna_trim;
        out_spec_[3][k] = al * amb_side_gain + fl_base * send;
        out_spec_[4][k] = ar * amb_side_gain + fr_base * send;
        out_spec_[5][k] = al;
        out_spec_[6][k] = ar;
    }

    float* outs[kOut] = {front_l, front_r, centre, side_l, side_r, rear_l, rear_r};
    for (int o = 0; o < kOut; ++o) {
        fft_.inverse(out_spec_[o].data(), frame_.data());
        auto& acc = ola_[o];
        for (int i = 0; i < kN; ++i) acc[i] += frame_[i] * window_[i] * 0.5f;
        std::memcpy(outs[o], acc.data(), kHop * sizeof(float));
        std::memmove(acc.data(), acc.data() + kHop, (kN - kHop) * sizeof(float));
        std::fill(acc.end() - kHop, acc.end(), 0.0f);
    }
}

// --- SceneProcessor ---

void SceneProcessor::init(float sample_rate) {
    sample_rate_ = sample_rate;
    constexpr float kCutoffs[kBands - 1] = {100.0f, 250.0f, 550.0f, 2200.0f, 5500.0f};
    for (int i = 0; i < kBands - 1; ++i) {
        xover_[i].configure_lowpass_2nd(kCutoffs[i], sample_rate, 2);
    }
    rms_alpha_ = std::exp(-static_cast<float>(kHop) / (sample_rate * 0.70f));
    gain_slew_ = 1.0f - std::exp(-static_cast<float>(kHop) / (sample_rate * 0.30f));
    fast_att_ = std::exp(-1.0f / (sample_rate * 0.0015f));
    fast_rel_ = std::exp(-1.0f / (sample_rate * 0.020f));
    slow_att_ = std::exp(-1.0f / (sample_rate * 0.030f));
    slow_rel_ = std::exp(-1.0f / (sample_rate * 0.140f));
    reset();
}

void SceneProcessor::reset() {
    for (auto& f : xover_) f.reset();
    band_power_.fill(1e-4f);
    band_gain_.fill(1.0f);
    low_fast_ = 0.0f;
    low_slow_ = 0.0f;
}

void SceneProcessor::process(float* left, float* right, Profile profile) {
    if (profile == Profile::Speech || profile == Profile::Off) return;
    std::array<float, kHop> prev_l{}, prev_r{}, lp_l{}, lp_r{};
    for (int b = 0; b < kBands - 1; ++b) {
        xover_[b].process(left, lp_l.data(), 0, kHop);
        xover_[b].process(right, lp_r.data(), 1, kHop);
        if (b == 0) {
            b_left_[0] = lp_l;
            b_right_[0] = lp_r;
        } else {
            for (int i = 0; i < kHop; ++i) {
                b_left_[b][i] = lp_l[i] - prev_l[i];
                b_right_[b][i] = lp_r[i] - prev_r[i];
            }
        }
        prev_l = lp_l;
        prev_r = lp_r;
    }
    for (int i = 0; i < kHop; ++i) {
        b_left_[kBands - 1][i] = left[i] - prev_l[i];
        b_right_[kBands - 1][i] = right[i] - prev_r[i];
    }

    float total_energy = 0.0f;
    std::array<float, kBands> cur_power{};
    for (int b = 0; b < kBands; ++b) {
        double sum = 0.0;
        for (int i = 0; i < kHop; ++i) {
            sum += static_cast<double>(b_left_[b][i]) * b_left_[b][i] +
                   static_cast<double>(b_right_[b][i]) * b_right_[b][i];
        }
        cur_power[b] = static_cast<float>(sum / (2.0 * kHop));
        total_energy += cur_power[b];
    }

    std::array<float, kBands> target_rel{};
    std::array<float, kBands> base_db{};
    float adapt_strength = 0.14f;
    float min_db = -2.2f, max_db = 2.0f, max_hi_db = 0.0f;
    float low_trans = 0.14f;
    float mid_punch_lift = 1.0f;
    switch (profile) {
        case Profile::Music:
            target_rel = {-0.5f, 1.2f, 1.2f, 1.0f, -3.0f, -4.2f};
            base_db    = { 1.6f, 1.0f, 0.0f, -0.5f, -1.2f, -1.5f};
            adapt_strength = 0.14f;
            min_db = -2.5f; max_db = 2.2f; max_hi_db = -0.3f;
            low_trans = 0.18f;
            mid_punch_lift = 1.04f;
            break;
        case Profile::Movie:
            target_rel = {-0.4f, 1.0f, 1.2f, 2.0f, -2.6f, -4.0f};
            base_db    = { 1.2f, 0.6f, -0.2f, 0.0f, -0.8f, -1.0f};
            adapt_strength = 0.15f;
            min_db = -2.2f; max_db = 2.0f; max_hi_db = 0.0f;
            low_trans = 0.14f;
            break;
        case Profile::Game:
        default:
            target_rel = {-0.6f, 1.0f, 1.2f, 1.8f, -2.6f, -3.8f};
            base_db    = { 1.0f, 0.5f, -0.2f, 0.0f, -0.6f, -0.8f};
            adapt_strength = 0.15f;
            min_db = -2.2f; max_db = 2.0f; max_hi_db = 0.0f;
            low_trans = 0.15f;
            break;
    }

    std::array<float, kBands> target_gain{};
    if (total_energy > 1e-8f) {
        float mean_db = 0.0f;
        std::array<float, kBands> band_db{};
        for (int b = 0; b < kBands; ++b) {
            band_power_[b] = rms_alpha_ * band_power_[b] + (1.0f - rms_alpha_) * cur_power[b];
            band_db[b] = 10.0f * std::log10(band_power_[b] + 1e-12f);
            mean_db += band_db[b];
        }
        mean_db /= static_cast<float>(kBands);
        for (int b = 0; b < kBands; ++b) {
            const float rel_db = band_db[b] - mean_db;
            const float corr_db = base_db[b] + (target_rel[b] - rel_db) * adapt_strength;
            const float hi_cap = (b >= 4) ? max_hi_db : max_db;
            const float clamped_db = std::clamp(corr_db, min_db, hi_cap);
            target_gain[b] = std::pow(10.0f, clamped_db / 20.0f);
        }
    } else {
        target_gain.fill(1.0f);
    }

    std::array<float, kBands> step{};
    for (int b = 0; b < kBands; ++b) {
        const float next = band_gain_[b] + (target_gain[b] - band_gain_[b]) * gain_slew_;
        step[b] = (next - band_gain_[b]) / static_cast<float>(kHop);
    }

    for (int i = 0; i < kHop; ++i) {
        float low_boost = 1.0f;
        if (low_trans > 0.0f) {
            const float amp = 0.5f * (std::abs(b_left_[0][i] + b_left_[1][i]) +
                                      std::abs(b_right_[0][i] + b_right_[1][i]));
            const float fc = (amp > low_fast_) ? fast_att_ : fast_rel_;
            const float sc = (amp > low_slow_) ? slow_att_ : slow_rel_;
            low_fast_ = fc * low_fast_ + (1.0f - fc) * amp;
            low_slow_ = sc * low_slow_ + (1.0f - sc) * amp;
            const float ratio = low_fast_ / (low_slow_ + 1e-5f);
            if (ratio > 1.08f) {
                low_boost = 1.0f + low_trans * std::min(1.0f, (ratio - 1.08f));
            }
        }
        float ol = 0.0f, or_ = 0.0f;
        for (int b = 0; b < kBands; ++b) {
            float g = band_gain_[b] + step[b] * static_cast<float>(i + 1);
            if (b == 1) g *= low_boost;
            float bl = b_left_[b][i] * g;
            float br = b_right_[b][i] * g;
            if (b == 1 && mid_punch_lift != 1.0f) {
                const float m = 0.5f * (bl + br) * mid_punch_lift;
                const float s = 0.5f * (bl - br);
                bl = m + s;
                br = m - s;
            }
            ol += bl;
            or_ += br;
        }
        left[i] = ol;
        right[i] = or_;
    }

    for (int b = 0; b < kBands; ++b) {
        band_gain_[b] += step[b] * static_cast<float>(kHop);
    }
}

// --- Renderer ---

void Renderer::init(float sample_rate) {
    sample_rate_ = sample_rate;

    // Flatten kHrirKu100 [7][2][256]
    direct_.init(kNumSpeakers, 2, kHrirLength, &kHrirKu100[0][0][0], false);

    // All three rooms are transformed once, here. Switching profile is then
    // only an index change on the audio thread; recomputing the spectra on the
    // control thread raced with the convolver and its FFT scratch (audible clicks).
    const int room_len = static_cast<int>(kRoomSeconds * sample_rate);
    {
        const auto game = generate_room_response(0.28f, sample_rate, 7);
        room_.init(2, 2, room_len, game.data(), false);
        room_set_game_ = 0;
    }
    room_set_movie_ = room_.add_response_set(room_len, generate_room_response(0.40f, sample_rate, 7).data());
    room_set_music_ = room_.add_response_set(room_len, generate_room_response(0.42f, sample_rate, 7).data());

    ambience_delay_.init(2, static_cast<int>(kAmbienceDelaySec * sample_rate));
    speaker_delay_.init(1, static_cast<int>(0.012f * sample_rate));
    lfe_filter_.configure_lowpass_2nd(120.0f, sample_rate, 1);
    speaker_lfe_.configure_lowpass_2nd(120.0f, sample_rate, 1);
    glasses_bass_.configure_lowpass_2nd(220.0f, sample_rate, 2);
    cinema_air_.configure_highpass_2nd(4500.0f, sample_rate, 2);
    speech_hp_.configure_highpass_2nd(95.0f, sample_rate, 2);
    speech_presence_.configure_high_shelf(2800.0f, 2.8f, sample_rate, 2);
    speech_presence_hp_.configure_high_shelf(3000.0f, 1.5f, sample_rate, 2);
    speech_tame_.configure_lowpass_2nd(11000.0f, sample_rate, 2);
    speech_lift_lp_.configure_lowpass_2nd(3000.0f, sample_rate, 2);
    glasses_air_.configure_high_shelf(4000.0f, 2.5f, sample_rate, 2);
    small_hp_.configure_highpass_2nd(75.0f, sample_rate, 2);
    small_presence_.configure_high_shelf(2200.0f, 4.5f, sample_rate, 2);
    widener_.init(sample_rate);
    upmix_.init(sample_rate);
    scene_proc_.init(sample_rate);
    dynamics_.init(sample_rate);

    take_snapshot();
    reset();
}

void Renderer::reset() {
    direct_.reset();
    room_.reset();
    ambience_delay_.reset();
    speaker_delay_.reset();
    lfe_filter_.reset();
    speaker_lfe_.reset();
    glasses_bass_.reset();
    cinema_air_.reset();
    speech_hp_.reset();
    speech_presence_.reset();
    speech_presence_hp_.reset();
    speech_tame_.reset();
    speech_lift_lp_.reset();
    glasses_air_.reset();
    small_hp_.reset();
    small_presence_.reset();
    widener_.reset();
    upmix_.reset();
    scene_proc_.reset();
    dynamics_.reset();
    mono_weight_ = 0.0f;
    clock_ = 0.0;
    surround_seen_ = -1e9;
    is_surround_ = false;
    surround_flag_.store(false, std::memory_order_relaxed);
    fifo_fill_ = 0;
    out_read_pos_ = 0;
    out_avail_ = 0;
}

void Renderer::set_profile(Profile p) {
    req_profile_.store(p, std::memory_order_relaxed);
    maybe_start_neural();
}

void Renderer::set_neural(bool enabled) {
    req_neural_.store(enabled, std::memory_order_relaxed);
    maybe_start_neural();
}

void Renderer::set_runtime_dir(const char* dir) {
    runtime_dir_ = dir ? dir : "";
    if (runtime_dir_.empty()) {
        ort_library_.clear();
    } else {
#ifdef __APPLE__
        ort_library_ = runtime_dir_ + "/libonnxruntime.dylib";
#else
        ort_library_ = runtime_dir_ + "/libonnxruntime.so";
#endif
    }
    maybe_start_neural();
}

void Renderer::set_model_paths(const char* vocals, const char* speech) {
    vocals_model_ = vocals ? vocals : "";
    speech_model_ = speech && *speech ? speech : vocals_model_;
    maybe_start_neural();
}

// The separator is only used by Movie with the neural switch on. Loading it
// (dlopen, session, warm-up) takes hundreds of milliseconds, so it happens on
// a background thread; the audio thread runs the passive matrix until ready.
void Renderer::maybe_start_neural() {
#ifdef ALLY_ENABLE_NPU
    if (!req_neural_.load(std::memory_order_relaxed)) return;
    if (req_profile_.load(std::memory_order_relaxed) != Profile::Movie) return;
    if (vocals_model_.empty()) return;
    // CPU only: CoreML compiles the model only as an MLProgram, and then it
    // is slower than the CPU in every respect - 1.08 vs 0.48 ms per run and
    // 1.21 vs 0.47 ms of CPU time (15 partitions, copies at every boundary).
    vocals_.load_async(vocals_model_, false, ort_library_);
#endif
}

bool Renderer::prepare_neural() {
#ifdef ALLY_ENABLE_NPU
    if (!req_neural_.load(std::memory_order_relaxed) || vocals_model_.empty()) return false;
    return vocals_.ensure_loaded(vocals_model_.c_str(), false,
                                 ort_library_.empty() ? nullptr : ort_library_.c_str());
#else
    return false;
#endif
}

int Renderer::latency_frames() const {
    int frames = kHop - 1;
#ifdef ALLY_ENABLE_NPU
    if (req_neural_.load(std::memory_order_relaxed) &&
        req_profile_.load(std::memory_order_relaxed) == Profile::Movie && vocals_.is_ready()) {
        frames += (1 + PipelinedVocals::kBufferHops) * kHop;
    }
#endif
    return frames;
}

void Renderer::take_snapshot() {
    const Profile wanted = req_profile_.load(std::memory_order_relaxed);
    if (wanted != profile_ || tick_ == 0) {
        switch (wanted) {
            case Profile::Movie: room_.select_set(room_set_movie_); break;
            case Profile::Music: room_.select_set(room_set_music_); break;
            // Speech borrows the short game room: a podcast should sound like a
            // small room, not a hall, but it must be audible when switched on.
            default: room_.select_set(room_set_game_); break;
        }
        profile_ = wanted;
    }
    device_ = req_device_.load(std::memory_order_relaxed);
    neural_ = req_neural_.load(std::memory_order_relaxed);
    reverb_ = req_reverb_.load(std::memory_order_relaxed);
    bypass_ = req_bypass_.load(std::memory_order_relaxed);
}

void Renderer::stats(float* model_ms, uint64_t* drops) {
#ifdef ALLY_ENABLE_NPU
    vocals_.stats(model_ms, drops);
#else
    if (model_ms) *model_ms = 0.0f;
    if (drops) *drops = 0;
#endif
}

bool Renderer::detect_surround() {
    clock_ += static_cast<double>(kHop) / static_cast<double>(sample_rate_);
    for (int ch = 2; ch < 8; ++ch) {
        double sum = 0.0;
        const float* p = &block_[ch * kHop];
        for (int i = 0; i < kHop; ++i) {
            sum += p[i] * p[i];
        }
        if (std::sqrt(sum / kHop) > kSilence) {
            surround_seen_ = clock_;
            break;
        }
    }
    is_surround_ = (clock_ - surround_seen_) < kSurroundHold;
    surround_flag_.store(is_surround_, std::memory_order_relaxed);
    return is_surround_;
}

void Renderer::make_stereo_feeds(bool& has_lfe) {
    const auto cfg = get_profile_params(profile_);
    const float* fl = &block_[0 * kHop];
    const float* fr = &block_[1 * kHop];
    has_lfe = false;

    // Whether the source carries a stereo image is decided on the input, not on
    // the separated signal: a vocal model can centre the voice hard, and a
    // speech profile must not mistake that for a mono podcast.
    double source_difference = 0.0;
    double source_magnitude = 0.0;
    for (int i = 0; i < kHop; ++i) {
        source_difference += std::fabs(fl[i] - fr[i]);
        source_magnitude += std::fabs(fl[i]) + std::fabs(fr[i]);
    }
    const bool source_is_mono = source_difference < 0.02 * source_magnitude + 1e-9;

    std::array<float, 2 * kHop> amb{};
    std::array<float, 2 * kHop> rear{};

#ifdef ALLY_ENABLE_NPU
    // Speech keeps its own audio path: the model's copy of the signal is not
    // transparent (measured 10 dB below the signal overall, and as loud as the
    // signal above 4 kHz, where speech itself has almost nothing). On a podcast
    // that layer is audible as a crackle, and the separation buys only 1.7 dB of
    // presence - which the static EQ already provides, cleanly. So the model is
    // not used in this profile; the voice lift is done with a shelf instead.
    if (neural_ && profile_ == Profile::Movie && vocals_.is_ready()) {
        std::array<float, 2 * kHop> dry{};
        std::array<float, 2 * kHop> sep_rest{};
        vocals_.process(&block_[0], dry.data(), sep_rest.data(), tick_);

        std::array<float, kHop> air_l{}, air_r{};
        cinema_air_.process(&sep_rest[0], air_l.data(), 0, kHop);
        cinema_air_.process(&sep_rest[kHop], air_r.data(), 1, kHop);

        for (int i = 0; i < kHop; ++i) {
            float vl = (dry[i] - sep_rest[i]) * 0.75f;
            float vr = (dry[kHop + i] - sep_rest[kHop + i]) * 0.75f;
            float al = air_l[i] * 0.10f;
            float ar = air_r[i] * 0.10f;
            float rl = dry[i] - vl + al;
            float rr = dry[kHop + i] - vr + ar;
            float amb_l = sep_rest[i] + al;
            float amb_r = sep_rest[kHop + i] + ar;
            feeds_[0 * kHop + i] = rl;
            feeds_[1 * kHop + i] = rr;
            feeds_[2 * kHop + i] = 0.5f * (vl + vr) * cfg.dialogue;
            amb[0 * kHop + i] = amb_l - 0.7f * amb_r;
            amb[1 * kHop + i] = amb_r - 0.7f * amb_l;
            lfe_[i] = 0.5f * (sep_rest[i] + sep_rest[kHop + i]) * 0.25f;
        }
        has_lfe = true;
        ambience_delay_.process(amb.data(), rear.data(), kHop);
        for (int i = 0; i < kHop; ++i) {
            feeds_[3 * kHop + i] = rear[0 * kHop + i] * 0.52f;
            feeds_[4 * kHop + i] = rear[1 * kHop + i] * 0.52f;
            feeds_[5 * kHop + i] = amb[0 * kHop + i] * 0.58f;
            feeds_[6 * kHop + i] = amb[1 * kHop + i] * 0.58f;
        }
        return;
    }
#endif

    if (profile_ != Profile::Speech) {
        std::array<float, kHop> centre{}, side_l{}, side_r{};
        upmix_.process_scene(fl, fr, profile_, &feeds_[0 * kHop], &feeds_[1 * kHop],
                             centre.data(), side_l.data(), side_r.data(),
                             &amb[0 * kHop], &amb[1 * kHop]);
        const float scene_side_gain = (profile_ == Profile::Music) ? 0.55f : 0.65f;
        for (int i = 0; i < kHop; ++i) {
            feeds_[0 * kHop + i] *= kUpmixMakeup;
            feeds_[1 * kHop + i] *= kUpmixMakeup;
            feeds_[2 * kHop + i] = centre[i] * kUpmixMakeup * cfg.dialogue;
            feeds_[5 * kHop + i] = side_l[i] * kUpmixMakeup * scene_side_gain;
            feeds_[6 * kHop + i] = side_r[i] * kUpmixMakeup * scene_side_gain;
            amb[0 * kHop + i] *= kUpmixMakeup;
            amb[1 * kHop + i] *= kUpmixMakeup;
        }
        const float scene_rear_gain = (profile_ == Profile::Music) ? 0.28f
                                    : (profile_ == Profile::Movie ? 0.36f : 0.32f);
        ambience_delay_.process(amb.data(), rear.data(), kHop);
        for (int i = 0; i < kHop; ++i) {
            feeds_[3 * kHop + i] = rear[0 * kHop + i] * scene_rear_gain;
            feeds_[4 * kHop + i] = rear[1 * kHop + i] * scene_rear_gain;
        }
        const float lfe_scale = (profile_ == Profile::Music) ? 0.24f
                              : (profile_ == Profile::Movie ? 0.20f : 0.16f);
        for (int i = 0; i < kHop; ++i) {
            lfe_[i] = (fl[i] + fr[i]) * lfe_scale;
        }
        has_lfe = true;
        return;
    }

    for (int i = 0; i < kHop; ++i) {
        float mid = 0.5f * (fl[i] + fr[i]);
        float voice = 0.5f * mid;
        float rest_l = fl[i] - voice;
        float rest_r = fr[i] - voice;
        feeds_[0 * kHop + i] = rest_l;
        feeds_[1 * kHop + i] = rest_r;
        feeds_[2 * kHop + i] = voice * cfg.passive_centre;
        amb[0 * kHop + i] = rest_l - 0.7f * rest_r;
        amb[1 * kHop + i] = rest_r - 0.7f * rest_l;
    }

    ambience_delay_.process(amb.data(), rear.data(), kHop);
    for (int i = 0; i < kHop; ++i) {
        feeds_[3 * kHop + i] = rear[0 * kHop + i] * cfg.rear_gain;
        feeds_[4 * kHop + i] = rear[1 * kHop + i] * cfg.rear_gain;
        feeds_[5 * kHop + i] = amb[0 * kHop + i] * cfg.side_gain;
        feeds_[6 * kHop + i] = amb[1 * kHop + i] * cfg.side_gain;
    }

    // Podcasts, YouTube talks and audiobooks are usually mono: there is nothing
    // to place, so the voice goes dead centre and the ambience spread is skipped
    // instead of inventing a stereo image from nothing. The decision is smoothed
    // over ~250 ms: a real podcast hovers around the threshold and a per-block
    // switch flipped the routing 83 times a second (median run 2 blocks, 5 ms),
    // and every flip cut the HRTF and the delay lines - heard as crackle.
    if (profile_ == Profile::Speech) {
        const float target = source_is_mono ? 1.0f : 0.0f;
        const float coeff = 1.0f - std::exp(-static_cast<float>(kHop) / (0.25f * sample_rate_));
        mono_weight_ += (target - mono_weight_) * coeff;
        if (mono_weight_ > 0.001f) {
            for (int i = 0; i < kHop; ++i) {
                const float mid = 0.5f * (fl[i] + fr[i]) * cfg.passive_centre;
                const float keep = 1.0f - mono_weight_;
                for (int ch = 0; ch < 7; ++ch) {
                    feeds_[ch * kHop + i] *= keep;
                }
                feeds_[2 * kHop + i] += mid * mono_weight_;
            }
        }
    }
}

void Renderer::make_surround_feeds(bool& has_lfe) {
    const auto cfg = get_profile_params(profile_);
    // block_ channels: 0=FL, 1=FR, 2=FC, 3=LFE, 4=RL, 5=RR, 6=SL, 7=SR
    // feeds_ channels: 0=FL, 1=FR, 2=FC, 3=RL, 4=RR, 5=SL, 6=SR
    std::memcpy(&feeds_[0 * kHop], &block_[0 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[1 * kHop], &block_[1 * kHop], kHop * sizeof(float));
    for (int i = 0; i < kHop; ++i) {
        feeds_[2 * kHop + i] = block_[2 * kHop + i] * cfg.dialogue;
    }
    std::memcpy(&feeds_[3 * kHop], &block_[4 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[4 * kHop], &block_[5 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[5 * kHop], &block_[6 * kHop], kHop * sizeof(float));
    std::memcpy(&feeds_[6 * kHop], &block_[7 * kHop], kHop * sizeof(float));

    double side_e = 0.0;
    for (int i = 0; i < kHop; ++i) {
        side_e += block_[6 * kHop + i] * block_[6 * kHop + i] + block_[7 * kHop + i] * block_[7 * kHop + i];
    }
    if (std::sqrt(side_e / (2.0 * kHop)) <= kSilence) {
        // 5.1: move RL/RR into SL/SR (~110 deg) and zero RL/RR
        std::memcpy(&feeds_[5 * kHop], &feeds_[3 * kHop], 2 * kHop * sizeof(float));
        std::memset(&feeds_[3 * kHop], 0, 2 * kHop * sizeof(float));
    }
    std::memcpy(lfe_.data(), &block_[3 * kHop], kHop * sizeof(float));
    has_lfe = true;
}

void Renderer::apply_speech_eq(float* out_l, float* out_r) {
    if (profile_ != Profile::Speech) return;
    BiquadFilter& shelf = (device_ == DeviceKind::Speakers) ? speech_presence_ : speech_presence_hp_;
    std::array<float, kHop> tmp{};
    speech_hp_.process(out_l, tmp.data(), 0, kHop);
    shelf.process(tmp.data(), out_l, 0, kHop);
    speech_tame_.process(out_l, tmp.data(), 0, kHop);
    std::copy(tmp.begin(), tmp.end(), out_l);
    std::fill(tmp.begin(), tmp.end(), 0.0f);
    speech_hp_.process(out_r, tmp.data(), 1, kHop);
    shelf.process(tmp.data(), out_r, 1, kHop);
    speech_tame_.process(out_r, tmp.data(), 1, kHop);
    std::copy(tmp.begin(), tmp.end(), out_r);
}

void Renderer::render_headphones(bool has_lfe, float* out_l, float* out_r) {
    const auto cfg = get_profile_params(profile_);
    direct_.process(feeds_.data(), ears_.data());

    if (reverb_) {
        const float surr_send = (profile_ == Profile::Music) ? 0.25f : 0.35f;
        const float rear_send = (profile_ == Profile::Music) ? 0.15f : 0.25f;
        for (int i = 0; i < kHop; ++i) {
            room_send_[0 * kHop + i] = 0.5f * (1.05f * feeds_[0 * kHop + i] + 0.90f * feeds_[2 * kHop + i] + surr_send * feeds_[5 * kHop + i] + rear_send * feeds_[3 * kHop + i]);
            room_send_[1 * kHop + i] = 0.5f * (1.05f * feeds_[1 * kHop + i] + 0.90f * feeds_[2 * kHop + i] + surr_send * feeds_[6 * kHop + i] + rear_send * feeds_[4 * kHop + i]);
        }
        room_.process(room_send_.data(), room_out_.data());
        for (int i = 0; i < 2 * kHop; ++i) {
            ears_[i] += room_out_[i] * cfg.room;
        }
    }
    if (has_lfe) {
        std::array<float, kHop> low{};
        lfe_filter_.process(lfe_.data(), low.data(), 0, kHop);
        for (int i = 0; i < kHop; ++i) {
            float l = low[i] * 1.4f;
            ears_[i] += l;
            ears_[kHop + i] += l;
        }
    }
    for (int i = 0; i < kHop; ++i) {
        out_l[i] = ears_[i] * 0.85f;
        out_r[i] = ears_[kHop + i] * 0.85f;
    }
    if (device_ == DeviceKind::Glasses) {
        // Music, film and games want the lift: it is what makes the glasses sound
        // bigger than they are. Speech does not - a podcast is already compressed
        // and loud, and the lift is exactly what cracked on it. So the lift stays
        // for everything except Speech, and the air shelf stays for everything.
        if (profile_ != Profile::Speech) {
            std::array<float, kHop> bass_l{}, bass_r{};
            glasses_bass_.process(out_l, bass_l.data(), 0, kHop);
            glasses_bass_.process(out_r, bass_r.data(), 1, kHop);
            for (int i = 0; i < kHop; ++i) {
                out_l[i] += bass_l[i] * kGlassesBassGain;
                out_r[i] += bass_r[i] * kGlassesBassGain;
            }
        }
        if (profile_ != Profile::Speech) {
            std::array<float, kHop> air_l{}, air_r{};
            glasses_air_.process(out_l, air_l.data(), 0, kHop);
            glasses_air_.process(out_r, air_r.data(), 1, kHop);
            std::copy(air_l.begin(), air_l.end(), out_l);
            std::copy(air_r.begin(), air_r.end(), out_r);
        }
    }
    apply_speech_eq(out_l, out_r);
}

void Renderer::render_speakers(bool has_lfe, float* out_l, float* out_r) {
    const auto cfg = get_profile_params(profile_);
    std::array<float, kHop> s_mid{}, late{};
    for (int i = 0; i < kHop; ++i) {
        float sl = feeds_[5 * kHop + i] + 0.8f * feeds_[3 * kHop + i];
        float sr = feeds_[6 * kHop + i] + 0.8f * feeds_[4 * kHop + i];
        s_mid[i] = 0.5f * (sl + sr);
    }
    speaker_delay_.process(s_mid.data(), late.data(), kHop);
    for (int i = 0; i < kHop; ++i) {
        // Small speakers cannot reproduce the side image, so the centre is worth
        // more than the width: voice up, side down, room untouched.
        float voice = 0.98f * feeds_[2 * kHop + i];
        float sl = feeds_[5 * kHop + i] + 0.8f * feeds_[3 * kHop + i];
        float sr = feeds_[6 * kHop + i] + 0.8f * feeds_[4 * kHop + i];
        float s_side = 0.32f * (sl - sr);
        float lt = late[i] * 0.6f;
        out_l[i] = feeds_[0 * kHop + i] + voice + lt + s_side;
        out_r[i] = feeds_[1 * kHop + i] + voice + lt - s_side;
    }
    // The crosstalk widener only makes sense when the drivers are far apart and
    // aimed at the listener; on a laptop it just costs mono compatibility.
    if (is_surround_) {
        widener_.process(out_l, out_r);
    }
    if (reverb_) {
        for (int i = 0; i < kHop; ++i) {
            room_send_[i] = out_l[i] * 0.5f;
            room_send_[kHop + i] = out_r[i] * 0.5f;
        }
        room_.process(room_send_.data(), room_out_.data());
        float rg = cfg.room * 0.5f;
        for (int i = 0; i < kHop; ++i) {
            out_l[i] += room_out_[i] * rg;
            out_r[i] += room_out_[kHop + i] * rg;
        }
    }
    if (has_lfe) {
        std::array<float, kHop> low{};
        speaker_lfe_.process(lfe_.data(), low.data(), 0, kHop);
        for (int i = 0; i < kHop; ++i) {
            float l = low[i] * 0.7f;
            out_l[i] += l;
            out_r[i] += l;
        }
    }
    apply_speech_eq(out_l, out_r);

    // Small-speaker tuning, after the mix so it also shapes the room and the LFE.
    // Speech already applies its own 95 Hz high-pass and 2.8 kHz presence shelf,
    // so do not stack a second presence shelf on top of it.
    if (profile_ != Profile::Speech) {
        std::array<float, kHop> hp_l{}, hp_r{};
        small_hp_.process(out_l, hp_l.data(), 0, kHop);
        small_hp_.process(out_r, hp_r.data(), 1, kHop);
        small_presence_.process(hp_l.data(), out_l, 0, kHop);
        small_presence_.process(hp_r.data(), out_r, 1, kHop);
    }
}

void Renderer::downmix(float* out_l, float* out_r) {
    if (!is_surround_) {
        std::memcpy(out_l, &block_[0 * kHop], kHop * sizeof(float));
        std::memcpy(out_r, &block_[1 * kHop], kHop * sizeof(float));
        return;
    }
    for (int i = 0; i < kHop; ++i) {
        float c = 0.707f * block_[2 * kHop + i];
        out_l[i] = (block_[0 * kHop + i] + c + 0.707f * (block_[6 * kHop + i] + block_[4 * kHop + i])) * 0.6f;
        out_r[i] = (block_[1 * kHop + i] + c + 0.707f * (block_[7 * kHop + i] + block_[5 * kHop + i])) * 0.6f;
    }
}

void Renderer::process_hop() {
    take_snapshot();
    tick_++;
    if (profile_ == Profile::Off) {
        std::memcpy(out_fifo_[0].data(), &block_[0 * kHop], kHop * sizeof(float));
        std::memcpy(out_fifo_[1].data(), &block_[1 * kHop], kHop * sizeof(float));
        out_read_pos_ = 0;
        out_avail_ = kHop;
        return;
    }

    // Silence gate. The process tap keeps delivering zeroed buffers when no app
    // is playing, and running the separator plus seven HRTF convolutions on that
    // costs about a third of a core for nothing. The hangover is long enough for
    // the room tail to decay before the renderer goes quiet, so there is no cut.
    constexpr int kSilenceHangoverHops = 220;  // ~0.6 s at 48 kHz
    float block_peak = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < kHop; ++i) {
            const float v = std::fabs(block_[c * kHop + i]);
            if (v > block_peak) block_peak = v;
        }
    }
    if (block_peak < kSilence) {
        if (silent_hops_ < kSilenceHangoverHops) ++silent_hops_;
    } else if (silent_hops_ >= kSilenceHangoverHops) {
        // Coming back from a long gap: drop stale filter and model state so the
        // first block after silence does not carry the tail of the old one.
        reset();
        silent_hops_ = 0;
    } else {
        silent_hops_ = 0;
    }
    if (silent_hops_ >= kSilenceHangoverHops) {
        std::fill(out_fifo_[0].begin(), out_fifo_[0].end(), 0.0f);
        std::fill(out_fifo_[1].begin(), out_fifo_[1].end(), 0.0f);
        out_read_pos_ = 0;
        out_avail_ = kHop;
        return;
    }

    bool surround = detect_surround();
    float* out_l = out_fifo_[0].data();
    float* out_r = out_fifo_[1].data();

    if (bypass_) {
        downmix(out_l, out_r);
    } else {
        bool has_lfe = false;
        if (surround) {
            make_surround_feeds(has_lfe);
        } else {
            make_stereo_feeds(has_lfe);
        }
        float trim = 1.0f;
        if (device_ == DeviceKind::Speakers) {
            trim = surround ? kSpeakerTrimSurround : kSpeakerTrimStereo;
            render_speakers(has_lfe, out_l, out_r);
        } else {
            trim = surround ? kSurroundTrim : kStereoTrim;
            render_headphones(has_lfe, out_l, out_r);
        }
        for (int i = 0; i < kHop; ++i) {
            out_l[i] *= trim;
            out_r[i] *= trim;
        }
        scene_proc_.process(out_l, out_r, profile_);
    }

    const auto cfg = get_profile_params(profile_);
    // Small speakers and glasses get the leveler and the compressor in every
    // profile except Music: music keeps its mastered dynamics everywhere (it
    // was squeezed from 34 dB of range to 16 dB on glasses). The peak limiter
    // inside Dynamics always runs.
    const bool small_device = device_ != DeviceKind::Headphones;
    const bool dynamic = profile_ != Profile::Music && (cfg.compress || small_device);
    dynamics_.process(out_l, out_r, dynamic, dynamic);
    out_read_pos_ = 0;
    out_avail_ = kHop;
}

void Renderer::process_interleaved(const float* in, float* out, int frames, int in_channels) {
    // No pass-through shortcut for Off: it skipped the hop FIFO, so switching
    // Off <-> on jumped the latency by a hop and clicked. Off runs through the
    // FIFO like everything else (a plain copy inside process_hop).
    for (int i = 0; i < frames; ++i) {
        const float* src = in + i * in_channels;
        if (in_channels == 2) {
            in_fifo_[0][fifo_fill_] = src[0];
            in_fifo_[1][fifo_fill_] = src[1];
            for (int c = 2; c < 8; ++c) in_fifo_[c][fifo_fill_] = 0.0f;
        } else if (in_channels == 6) {
            // 5.1: FL FR FC LFE RL RR -> put RL/RR in 4/5, zero 6/7
            for (int c = 0; c < 6; ++c) in_fifo_[c][fifo_fill_] = src[c];
            in_fifo_[6][fifo_fill_] = 0.0f;
            in_fifo_[7][fifo_fill_] = 0.0f;
        } else {
            int copy_ch = std::min(8, in_channels);
            for (int c = 0; c < copy_ch; ++c) in_fifo_[c][fifo_fill_] = src[c];
            for (int c = copy_ch; c < 8; ++c) in_fifo_[c][fifo_fill_] = 0.0f;
        }
        fifo_fill_++;

        if (fifo_fill_ == kHop) {
            for (int c = 0; c < 8; ++c) {
                std::memcpy(&block_[c * kHop], in_fifo_[c].data(), kHop * sizeof(float));
            }
            process_hop();
            fifo_fill_ = 0;
        }

        if (out_avail_ > 0) {
            out[2 * i + 0] = out_fifo_[0][out_read_pos_];
            out[2 * i + 1] = out_fifo_[1][out_read_pos_];
            out_read_pos_++;
            out_avail_--;
        } else {
            // Initial kHop latency priming (2.67 ms at 48 kHz)
            out[2 * i + 0] = 0.0f;
            out[2 * i + 1] = 0.0f;
        }
    }
}

} // namespace ally
