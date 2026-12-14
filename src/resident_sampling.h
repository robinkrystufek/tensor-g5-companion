#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "resident_greedy.h"

namespace forge_g5 {

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 40;  // Zero retains the entire vocabulary.
    double top_p = 0.95;

    bool deterministic() const { return temperature == 0 || top_k == 1 || top_p == 0; }
    void validate(int vocab) const {
        if (!std::isfinite(temperature) || temperature < 0 || top_k < 0 || top_k > vocab ||
            !std::isfinite(top_p) || top_p < 0 || top_p > 1)
            throw std::invalid_argument("require temperature >= 0, top_k in [0, vocabulary], top_p in [0, 1]");
    }
};

enum class SamplingStrategy { greedy_assistant, probabilistic };

// The integer generator and the conversion to [0, 1) are platform independent.
struct SamplingRng {
    uint64_t state;

    double uniform() {
        uint64_t bits = (state += UINT64_C(0x9e3779b97f4a7c15));
        bits = (bits ^ (bits >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)) * UINT64_C(0x94d049bb133111eb);
        return static_cast<double>((bits ^ (bits >> 31)) >> 11) * 0x1.0p-53;
    }
};

struct SamplingStreams {
    SamplingRng target, assistant;
    explicit SamplingStreams(uint64_t seed = 0)
        : target{seed}, assistant{seed ^ UINT64_C(0xf872c0774b9ec0b5)} {}
};

struct SamplingRequest {
    SamplingParams target, assistant;
    SamplingStrategy strategy = SamplingStrategy::probabilistic;
    SamplingStreams streams;
};

struct Candidate {
    int id;
    float logit;
    double mass;
};

using Distribution = std::vector<Candidate>;

inline bool higher_logit(const Candidate& a, const Candidate& b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

inline void validate_sample_logit(float value) {
    // Negative infinity represents a masked token.
    if (!(value < std::numeric_limits<float>::infinity()))
        throw std::runtime_error("invalid sampling logit");
}

inline void exact_top_k(const float* values, int count, int k, Distribution& out) {
    out.clear();
    out.reserve(k);
    for (int id = 0; id < k; ++id) {
        validate_sample_logit(values[id]);
        out.push_back({id, values[id], 0});
    }
    if (k < count) {
        std::make_heap(out.begin(), out.end(), higher_logit);
        const auto consider = [&](int id) {
            const float value = values[id];
            validate_sample_logit(value);
            // Candidates arrive in increasing ID order. Equal scores cannot
            // replace the current worst candidate.
            if (value <= out.front().logit) return;
            std::pop_heap(out.begin(), out.end(), higher_logit);
            out.back() = {id, value, 0};
            std::push_heap(out.begin(), out.end(), higher_logit);
        };
        int id = k;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const auto infinity = vdupq_n_f32(std::numeric_limits<float>::infinity());
        auto valid = vdupq_n_u32(UINT32_MAX);
        for (; id <= count - 16; id += 16) {
            const auto a = vld1q_f32(values + id);
            const auto b = vld1q_f32(values + id + 4);
            const auto c = vld1q_f32(values + id + 8);
            const auto d = vld1q_f32(values + id + 12);
            valid = vandq_u32(valid, vandq_u32(
                vandq_u32(vcltq_f32(a, infinity), vcltq_f32(b, infinity)),
                vandq_u32(vcltq_f32(c, infinity), vcltq_f32(d, infinity))));
            const auto maximum = vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d));
            if (vmaxvq_f32(maximum) > out.front().logit) {
                for (int lane = 0; lane < 16; ++lane) consider(id + lane);
            }
        }
        if (vminvq_u32(valid) != UINT32_MAX) throw std::runtime_error("invalid sampling logit");
#endif
        for (; id < count; ++id) consider(id);
        std::sort_heap(out.begin(), out.end(), higher_logit);
    } else {
        std::sort(out.begin(), out.end(), higher_logit);
    }
}

inline void sampling_distribution(const float* values, int count, const SamplingParams& params,
                                  Distribution& out) {
    if (!values || count <= 0) throw std::invalid_argument("empty sampling logits");
    params.validate(count);
    const int k = params.deterministic() ? 1 : params.top_k ? params.top_k : count;
    exact_top_k(values, count, k, out);
    const double peak = out.front().logit;
    if (!std::isfinite(peak)) throw std::runtime_error("all sampling tokens are masked");
    if (k == 1) {
        out.front().mass = 1.0;
        return;
    }
    const double temperature = std::max(params.temperature, std::numeric_limits<float>::epsilon());
    double total = 0;
    for (auto& candidate : out) {
        candidate.mass = std::exp((candidate.logit - peak) / temperature);
        total += candidate.mass;
    }
    const double threshold = total * params.top_p;
    double nucleus = 0;
    size_t retained = 0;
    for (const auto& candidate : out) {
        if (candidate.mass == 0) break;
        nucleus += candidate.mass;
        ++retained;
        if (params.top_p < 1 && nucleus >= threshold) break;
    }
    out.resize(retained);
    for (auto& candidate : out) candidate.mass /= nucleus;
}

inline int draw_weighted(const Distribution& candidates, double uniform, double total = 1.0) {
    const double threshold = uniform * total;
    double cumulative = 0;
    int last = -1;
    for (const auto& candidate : candidates) {
        if (candidate.mass <= 0) continue;
        last = candidate.id;
        cumulative += candidate.mass;
        if (threshold < cumulative) return last;
    }
    if (last < 0) throw std::logic_error("empty sampling distribution");
    return last;
}

inline int draw_token(const Distribution& candidates, SamplingRng& rng) {
    return candidates.size() == 1 ? candidates.front().id : draw_weighted(candidates, rng.uniform());
}

inline void order_by_token(Distribution& candidates) {
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
}

inline double mass_by_token(const Distribution& ordered, int id) {
    const auto match = std::lower_bound(ordered.begin(), ordered.end(), id,
        [](const Candidate& candidate, int token) { return candidate.id < token; });
    return match == ordered.end() || match->id != id ? 0 : match->mass;
}

inline bool accept_proposal(const Distribution& target, const Distribution& assistant,
                            int token, SamplingRng& rng) {
    const double q = mass_by_token(assistant, token);
    if (!(q > 0)) throw std::logic_error("proposal has zero assistant mass");
    const auto candidate = std::find_if(target.begin(), target.end(),
        [token](const Candidate& item) { return item.id == token; });
    const double p = candidate == target.end() ? 0 : candidate->mass;
    // Avoid division and draws when the decision is deterministic.
    return p >= q || (p > 0 && rng.uniform() * q < p);
}

inline int draw_residual(Distribution& target, const Distribution& assistant, SamplingRng& rng) {
    // Only the target support can contain positive residual mass.
    double total = 0;
    for (auto& candidate : target) {
        candidate.mass = std::max(0.0, candidate.mass - mass_by_token(assistant, candidate.id));
        total += candidate.mass;
    }
    return draw_weighted(target, rng.uniform(), total);
}

}  // namespace forge_g5
