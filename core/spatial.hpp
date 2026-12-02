#pragma once

#include "fft.hpp"
#ifdef ALLY_ENABLE_NPU
#include "vocals.hpp"
#endif
#include <array>
#include <atomic>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace ally {

constexpr int kHop = 128;
constexpr int kNumSpeakers = 7; // FL, FR, FC, RL, RR, SL, SR

enum class Profile : int {
    Off = 0,
    Game = 1,
    Movie = 2,
    Music = 3,
    Speech = 4,  // podcast / audiobook: dry, forward, compression instead of space
};

enum class DeviceKind : int {
    Headphones = 0,
    Speakers = 1,
    Glasses = 2,
};

// Direct-Form II Transposed biquad / IIR filter for multi-channel HOP blocks.
class BiquadFilter {
public:
    BiquadFilter() = default;
    void configure_lowpass_2nd(float cutoff_hz, float sample_rate, int channels);
    void configure_highpass_2nd(float cutoff_hz, float sample_rate, int channels);
    void configure_highpass_1st(float cutoff_hz, float sample_rate, int channels);
    void configure_bandpass_crosstalk(float sample_rate);
    void configure_high_shelf(float freq_hz, float gain_db, float sample_rate, int channels);
    void reset();
    void process(const float* in, float* out, int ch, int frames);
    void process_inplace(float* buf, int ch, int frames);

private:
    // Generic IIR up to order 4 (for cascaded 2nd+2nd + FIR taps in crosstalk)
    std::vector<float> b_;
    std::vector<float> a_;
    std::vector<float> state_; // channels * max_order
    int channels_ = 0;
    int order_ = 0;

    friend class CrosstalkWidener;
};

class DelayLine {
public:
    DelayLine() = default;
    void init(int channels, int delay_samples);
    void reset();
    void process(const float* in, float* out, int frames);

private:
    int channels_ = 0;
    int delay_ = 0;
    int pos_ = 0;
    std::vector<float> buffer_;
};

class Convolver {
public:
    Convolver() = default;
    // responses: [sources * ears * length]. Becomes response set 0.
    void init(int sources, int ears, int length, const float* responses, bool diagonal = false);
    // Precomputes another response set (same geometry) and returns its index.
    // Call before audio starts: it allocates and runs the FFT.
    int add_response_set(int length, const float* responses);
    // Switching is a pointer swap: no FFT, no allocation, safe per block.
    void select_set(int index) {
        if (index >= 0 && index < static_cast<int>(sets_.size())) active_ = index;
    }
    void reset();
    // in: [sources * kHop], out: [ears * kHop] (added or overwritten)
    void process(const float* in, float* out);

private:
    int sources_ = 0;
    int ears_ = 0;
    int parts_ = 0;
    bool diagonal_ = false;
    int length_ = 0;
    int active_ = 0;
    RealFFT fft_{2 * kHop};
    std::vector<std::vector<std::complex<float>>> sets_;  // each [parts, sources, ears, bins]
    std::vector<std::complex<float>> history_;  // ring: [parts, sources, bins]
    int hist_pos_ = 0;                          // newest frame slot
    std::vector<float> previous_;               // [sources, kHop]
    std::vector<std::complex<float>> accum_;    // [ears, bins]
    std::vector<float> frame_buf_;              // [2 * kHop]
};

class Dynamics {
public:
    void init(float sample_rate);
    void reset();
    // stereo: 2 * kHop planar
    void process(float* left, float* right, bool leveler, bool compress);

private:
    float sample_rate_ = 48000.0f;
    BiquadFilter k_high_;
    BiquadFilter k_shelf_;
    DelayLine lookahead_;
    float mean_square_ = 0.01f;
    float momentary_ = 0.0f;
    float grow_ = 0.0f;
    float fall_ = 0.0f;
    float relax_ = 0.0f;
    float level_gain_db_ = 0.0f;
    float envelope_db_ = -90.0f;
    float attack_ = 0.0f;
    float release_ = 0.0f;
    float pending_ = 1.0f;
    float gain_ = 1.0f;

    std::array<float, kHop> w_left_{};
    std::array<float, kHop> w_right_{};
    std::array<float, kHop> s_left_{};
    std::array<float, kHop> s_right_{};
    std::array<float, 2 * kHop> del_in_{};
    std::array<float, 2 * kHop> del_out_{};

    void update_leveler(const float* left, const float* right, bool enabled);
    float compute_compressor(const float* left, const float* right, float gain_db);
};

class CrosstalkWidener {
public:
    void init(float sample_rate);
    void reset();
    void process(float* left, float* right);

private:
    BiquadFilter filter_;
    std::array<float, kHop> side_{};
    std::array<float, kHop> extra_{};
};

// Coherence-based stereo upmix (2.0 -> 7.1) with front-stage focus and warm midband envelopment.
class CoherenceUpmix {
public:
    static constexpr int kN = 4 * kHop;
    static constexpr int kBins = kN / 2 + 1;

    void init(float sample_rate);
    void reset();
    void process_scene(const float* l, const float* r, Profile profile,
                       float* front_l, float* front_r, float* centre,
                       float* side_l, float* side_r, float* rear_l, float* rear_r);

private:
    static constexpr int kOut = 7;
    RealFFT fft_{kN};
    float sample_rate_ = 48000.0f;
    float alpha_ = 0.9f;
    std::vector<float> window_;
    std::array<std::vector<float>, 2> history_;
    std::array<std::vector<std::complex<float>>, 2> spec_;
    std::array<std::vector<std::complex<float>>, kOut> out_spec_;
    std::array<std::vector<float>, kOut> ola_;
    std::vector<float> frame_;
    std::vector<float> pll_, prr_;
    std::vector<std::complex<float>> plr_;
};

// 6-band warm-neutral adaptive scene EQ + gentle low-end pulse (zero treble harshness).
class SceneProcessor {
public:
    static constexpr int kBands = 6;

    void init(float sample_rate);
    void reset();
    void process(float* left, float* right, Profile profile);

private:
    float sample_rate_ = 48000.0f;
    float rms_alpha_ = 0.99f;
    float gain_slew_ = 0.01f;
    float fast_att_ = 0.0f;
    float fast_rel_ = 0.0f;
    float slow_att_ = 0.0f;
    float slow_rel_ = 0.0f;
    float low_fast_ = 0.0f;
    float low_slow_ = 0.0f;

    std::array<BiquadFilter, kBands - 1> xover_;
    std::array<float, kBands> band_power_{};
    std::array<float, kBands> band_gain_{};
    std::array<std::array<float, kHop>, kBands> b_left_{};
    std::array<std::array<float, kHop>, kBands> b_right_{};
};

class Renderer {
public:
    void init(float sample_rate);
    void reset();

    // Setters are safe to call from any thread while audio runs: they only
    // store a request, and the audio thread picks it up at the next hop.
    void set_profile(Profile p);
    void set_device(DeviceKind d) { req_device_.store(d, std::memory_order_relaxed); }
    void set_neural(bool enabled);
    void set_reverb(bool enabled) { req_reverb_.store(enabled, std::memory_order_relaxed); }
    void set_bypass(bool bypass) { req_bypass_.store(bypass, std::memory_order_relaxed); }

    // Where the ONNX Runtime library and the separator models live. The host
    // app owns these paths; the DSP never guesses them. Call from the control
    // thread, not from the audio thread.
    void set_runtime_dir(const char* dir);
    void set_model_paths(const char* vocals, const char* speech);
    // Blocks until the separator is loaded (or failed). For offline use: the
    // live path loads it on a background thread and runs passive until ready.
    bool prepare_neural();
    // Frames between input and output inside the renderer: the hop FIFO, plus
    // the separator pipeline while it is actually in use (Movie + neural).
    int latency_frames() const;
    bool source_is_surround() const { return surround_flag_.load(std::memory_order_relaxed); }
    // Average neural inference time per hop and fallback count since last call.
    void stats(float* model_ms, uint64_t* drops);

    Profile profile() const { return req_profile_.load(std::memory_order_relaxed); }
    DeviceKind device() const { return req_device_.load(std::memory_order_relaxed); }
    bool neural() const { return req_neural_.load(std::memory_order_relaxed); }
    bool reverb() const { return req_reverb_.load(std::memory_order_relaxed); }
    bool npu_active() const {
#ifdef ALLY_ENABLE_NPU
        return vocals_.using_npu();
#else
        return false;
#endif
    }
    bool neural_ready() const {
#ifdef ALLY_ENABLE_NPU
        return vocals_.is_ready();
#else
        return false;
#endif
    }

    // Process arbitrary number of interleaved float frames (2, 6, or 8 channels).
    // Output is always interleaved stereo float frames.
    void process_interleaved(const float* in, float* out, int frames, int in_channels);

private:
    float sample_rate_ = 48000.0f;
    // 0 = full stereo routing, 1 = mono source routed to the centre; smoothed so
    // a podcast that hovers around the mono threshold does not flip the routing.
    float mono_weight_ = 0.0f;
    std::string runtime_dir_;
    std::string vocals_model_;
    std::string speech_model_;
    std::string ort_library_;

    // Requested by the control thread.
    std::atomic<Profile> req_profile_{Profile::Game};
    std::atomic<DeviceKind> req_device_{DeviceKind::Headphones};
    std::atomic<bool> req_neural_{false};
    std::atomic<bool> req_reverb_{true};
    std::atomic<bool> req_bypass_{false};
    std::atomic<bool> surround_flag_{false};

    // Snapshot taken by the audio thread at the start of every hop, so one
    // block never mixes two settings. Only the audio thread touches these.
    Profile profile_ = Profile::Game;
    DeviceKind device_ = DeviceKind::Headphones;
    bool reverb_ = true;
    bool bypass_ = false;
    int room_set_game_ = 0;
    int room_set_movie_ = 0;
    int room_set_music_ = 0;
    // Hops of digital silence seen so far; once it passes the hangover the
    // renderer short-circuits instead of running the separator on nothing.
    int silent_hops_ = 0;
    bool neural_ = false;
    uint64_t tick_ = 0;

#ifdef ALLY_ENABLE_NPU
    PipelinedVocals vocals_;
#endif
    BiquadFilter cinema_air_;
    BiquadFilter speech_hp_;
    BiquadFilter speech_presence_;
    BiquadFilter speech_presence_hp_;
    BiquadFilter speech_tame_;
    BiquadFilter speech_lift_lp_;
    // Built-in laptop speakers: the side channel dies in the acoustic crosstalk
    // of two drivers 20 cm apart, so the speakers path spends its budget on the
    // centre (voice) and on presence instead of on width.
    BiquadFilter glasses_air_;
    BiquadFilter small_hp_;
    BiquadFilter small_presence_;

    Convolver direct_;
    Convolver room_;

    DelayLine ambience_delay_;
    DelayLine speaker_delay_;
    BiquadFilter lfe_filter_;
    BiquadFilter speaker_lfe_;
    BiquadFilter glasses_bass_;
    CrosstalkWidener widener_;
    CoherenceUpmix upmix_;
    SceneProcessor scene_proc_;
    Dynamics dynamics_;

    double clock_ = 0.0;
    double surround_seen_ = -1e9;
    bool is_surround_ = false;

    // Residual FIFO so arbitrary Android frame counts (e.g. 192, 240, 256, 480)
    // are processed in exact kHop (128) blocks with zero artifacts.
    int fifo_fill_ = 0;
    std::array<std::array<float, kHop>, 8> in_fifo_{};
    std::array<std::array<float, kHop>, 2> out_fifo_{};
    int out_read_pos_ = 0;
    int out_avail_ = 0;

    // Scratch buffers for one kHop block
    std::array<float, 8 * kHop> block_{};
    std::array<float, 7 * kHop> feeds_{};
    std::array<float, kHop> lfe_{};
    std::array<float, 2 * kHop> ears_{};
    std::array<float, 2 * kHop> room_send_{};
    std::array<float, 2 * kHop> room_out_{};

    void process_hop();
    void take_snapshot();
    void maybe_start_neural();
    bool detect_surround();
    void make_stereo_feeds(bool& has_lfe);
    void make_surround_feeds(bool& has_lfe);
    void render_headphones(bool has_lfe, float* out_l, float* out_r);
    void render_speakers(bool has_lfe, float* out_l, float* out_r);
    void apply_speech_eq(float* out_l, float* out_r);
    void downmix(float* out_l, float* out_r);
};

} // namespace ally
