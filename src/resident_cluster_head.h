#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

class ClusterHead {
public:
    static constexpr int kFeatures = 256;
    static constexpr int kCentroids = 2048;
    static constexpr int kGroup = 128;
    static constexpr int kTokens = kCentroids * kGroup;
    using Hidden = std::array<float, kFeatures>;

    explicit ClusterHead(int clusters)
        : clusters_(clusters), centroids_(kCentroids), ids_(kTokens),
          scales_(kTokens), packed_(kTokens) {
        if (clusters_ < 1 || clusters_ > 64) throw std::runtime_error("cluster count must be 1 through 64");
        std::ifstream input("cluster.bin", std::ios::binary);
        read(input, centroids_);
        read(input, ids_);
        read(input, scales_);
        read(input, packed_);
        if (input.peek() != EOF) throw std::runtime_error("unexpected cluster.bin trailer");
        auto permutation = ids_;
        std::sort(permutation.begin(), permutation.end());
        for (int i = 0; i < kTokens; ++i) {
            if (permutation[i] != i || !std::isfinite(scales_[i]) || scales_[i] <= 0)
                throw std::runtime_error("invalid clustered INT4 rows");
        }
    }

    int rank(const Hidden& hidden, bool vector = true) const {
        std::array<Score, kCentroids> scores;
        for (int c = 0; c < kCentroids; ++c) {
            const float score = centroid(hidden, centroids_[c], vector);
            if (!std::isfinite(score)) throw std::runtime_error("nonfinite centroid score");
            scores[c] = {score, c};
        }
        std::partial_sort(scores.begin(), scores.begin() + clusters_, scores.end(), better);
        Hidden separated;
        for (int i = 0; i < kFeatures / 2; ++i) {
            separated[i] = hidden[i * 2];
            separated[kFeatures / 2 + i] = hidden[i * 2 + 1];
        }
        Score best{-std::numeric_limits<float>::infinity(), kTokens};
        for (int c = 0; c < clusters_; ++c) {
            const int start = scores[c].index * kGroup;
            for (int row = start; row < start + kGroup; ++row) {
                const float dot = embedding(separated, packed_[row], vector);
                const Score candidate{30.0f * std::tanh((dot * scales_[row]) * (1.0f / 30.0f)), ids_[row]};
                if (!std::isfinite(candidate.value)) throw std::runtime_error("nonfinite embedding score");
                if (better(candidate, best)) best = candidate;
            }
        }
        return best.index;
    }

private:
    using Packed = std::array<uint8_t, kFeatures / 2>;
    struct Score { float value; int index; };

    static bool better(const Score& a, const Score& b) {
        return a.value != b.value ? a.value > b.value : a.index < b.index;
    }

    template <typename T>
    static void read(std::istream& input, std::vector<T>& output) {
        if (!input.read(reinterpret_cast<char*>(output.data()), output.size() * sizeof(T)))
            throw std::runtime_error("missing or truncated cluster.bin");
    }

    static float centroid(const Hidden& hidden, const Hidden& weight, bool vector) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (vector) {
            auto a = vdupq_n_f32(0);
            auto b = a;
            for (int i = 0; i < kFeatures; i += 8) {
                a = vfmaq_f32(a, vld1q_f32(&hidden[i]), vld1q_f32(&weight[i]));
                b = vfmaq_f32(b, vld1q_f32(&hidden[i + 4]), vld1q_f32(&weight[i + 4]));
            }
            return vaddvq_f32(vaddq_f32(a, b));
        }
#endif
        float sum = 0;
        for (int i = 0; i < kFeatures; ++i) sum += hidden[i] * weight[i];
        return sum;
    }

    static float embedding(const Hidden& split, const Packed& codes, bool vector) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (vector) {
            auto a = vdupq_n_f32(0);
            auto b = a;
            auto c = a;
            auto d = a;
            for (int i = 0; i < kFeatures / 2; i += 8) {
                const auto packed = vld1_u8(&codes[i]);
                const auto even = vshrq_n_s16(vmovl_s8(vreinterpret_s8_u8(vshl_n_u8(packed, 4))), 4);
                const auto odd = vshrq_n_s16(vmovl_s8(vreinterpret_s8_u8(packed)), 4);
                a = vfmaq_f32(a, vld1q_f32(&split[i]), vcvtq_f32_s32(vmovl_s16(vget_low_s16(even))));
                b = vfmaq_f32(b, vld1q_f32(&split[i + 4]), vcvtq_f32_s32(vmovl_high_s16(even)));
                c = vfmaq_f32(c, vld1q_f32(&split[kFeatures / 2 + i]), vcvtq_f32_s32(vmovl_s16(vget_low_s16(odd))));
                d = vfmaq_f32(d, vld1q_f32(&split[kFeatures / 2 + i + 4]), vcvtq_f32_s32(vmovl_high_s16(odd)));
            }
            return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
        }
#endif
        float sum = 0;
        for (int i = 0; i < kFeatures / 2; ++i) {
            const int even = ((codes[i] & 15) ^ 8) - 8;
            const int odd = ((codes[i] >> 4) ^ 8) - 8;
            sum += split[i] * even + split[kFeatures / 2 + i] * odd;
        }
        return sum;
    }

    int clusters_;
    std::vector<Hidden> centroids_;
    std::vector<int32_t> ids_;
    std::vector<float> scales_;
    std::vector<Packed> packed_;
};
