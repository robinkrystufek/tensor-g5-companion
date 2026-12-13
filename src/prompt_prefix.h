#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

class PromptPrefix {
    std::vector<int> committed_;
    size_t prefill_rows_ = 0;

public:
    int reusable(const std::vector<int>& prompt) const {
        // Leave the last prompt row for the ordinary initial logit/activation path.
        if (committed_.size() >= prompt.size() ||
            !std::equal(committed_.begin(), committed_.end(), prompt.begin())) return 0;
        return static_cast<int>(committed_.size());
    }

    // After eviction only an unchanged leading part of the old rendered
    // request is reusable. Every surviving turn after the cut is re-prefilled
    // with its new absolute positions and causal history.
    int reuse_after_eviction(const std::vector<int>& prompt) const {
        if (prompt.empty()) return 0;
        const auto count = std::min(prefill_rows_, prompt.size() - 1);
        return static_cast<int>(std::mismatch(committed_.begin(), committed_.begin() + count,
                                              prompt.begin()).first - committed_.begin());
    }

    int committed_rows() const { return static_cast<int>(committed_.size()); }

    void clear() {
        committed_.clear();
        prefill_rows_ = 0;
    }

    void publish(const std::vector<int>& prompt, const std::vector<int>& output,
                 int committed, int pending) {
        if (prompt.empty() || output.empty() || output.back() != pending ||
            static_cast<std::size_t>(committed) != prompt.size() + output.size() - 1)
            throw std::runtime_error("invalid committed chat chronology");
        committed_ = prompt;
        committed_.insert(committed_.end(), output.begin(), output.end() - 1);
        prefill_rows_ = prompt.size() - 1;
    }
};
