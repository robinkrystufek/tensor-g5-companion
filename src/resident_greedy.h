#ifndef FORGE_G5_RESIDENT_GREEDY_H
#define FORGE_G5_RESIDENT_GREEDY_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace forge_g5 {

inline int scalar_argmax(const float* values, int count) {
    if (!values || count < 1) throw std::invalid_argument("empty logit row");
    int best = 0;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) throw std::runtime_error("non-finite logit");
        if (values[i] > values[best]) best = i;
    }
    return best;
}

// Numerical greater-than mirrors the scalar comparison, including signed zeros.
// Within each lane ties retain their earliest index. The final merge includes
// the absolute index so equal values in different lanes keep the first index.
inline int vector_argmax(const float* values, int count) {
    if (!values || count < 1) throw std::invalid_argument("empty logit row");
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count < 4) return scalar_argmax(values, count);
    float32x4_t maxima = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    uint32x4_t indices = vdupq_n_u32(0);
    uint32x4_t lanes = {0, 1, 2, 3};
    uint32x4_t nonfinite = vdupq_n_u32(0);
    const uint32x4_t exponent = vdupq_n_u32(0x7f800000u);
    int i = 0;
    for (; i <= count - 4; i += 4) {
        const float32x4_t block = vld1q_f32(values + i);
        const auto replace = vcgtq_f32(block, maxima);
        maxima = vbslq_f32(replace, block, maxima);
        indices = vbslq_u32(replace, lanes, indices);
        nonfinite = vorrq_u32(nonfinite, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(block), exponent), exponent));
        lanes = vaddq_u32(lanes, vdupq_n_u32(4));
    }
    if (vmaxvq_u32(nonfinite)) throw std::runtime_error("non-finite logit");
    float candidate[4];
    uint32_t index[4];
    vst1q_f32(candidate, maxima);
    vst1q_u32(index, indices);
    int winner = 0;
    for (int lane = 1; lane < 4; ++lane) {
        if (candidate[lane] > candidate[winner] ||
            (candidate[lane] == candidate[winner] && index[lane] < index[winner])) winner = lane;
    }
    int best = static_cast<int>(index[winner]);
    for (; i < count; ++i) {
        if (!std::isfinite(values[i])) throw std::runtime_error("non-finite logit");
        if (values[i] > values[best]) best = i;
    }
    return best;
#else
    return scalar_argmax(values, count);
#endif
}

}  // namespace forge_g5

#endif
