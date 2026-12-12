#pragma once

#include <algorithm>

// Positive so the compact session mirrors the dense assistant's full-width histories.
inline constexpr int kAdaptiveDraftDepth = 8;

class AdaptiveDraftDepth {
    int consecutive_empty_ = 0;
    int consecutive_full_ = 0;

public:
    int proposals(int remaining_rows, int remaining_output) const {
        int depth = 3;
        if (consecutive_empty_ >= 2) depth = 1;
        else if (consecutive_full_ >= 2) depth = 7;
        return std::min({depth, remaining_rows - 1, remaining_output - 1});
    }

    void observe(int proposed, int accepted) {
        if (proposed == 0) return;
        consecutive_empty_ = accepted == 0 ? std::min(2, consecutive_empty_ + 1) : 0;
        // A one-token match does not predict that a long chain will match.
        consecutive_full_ = accepted >= 3 && accepted == proposed
            ? std::min(2, consecutive_full_ + 1) : 0;
    }
};
