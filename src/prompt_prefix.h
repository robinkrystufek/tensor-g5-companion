#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

class PromptPrefix {
    std::vector<int> committed_;

public:
    int reusable(const std::vector<int>& prompt) const {
        // Leave the last prompt row for the ordinary initial logit/activation path.
        if (committed_.size() >= prompt.size() ||
            !std::equal(committed_.begin(), committed_.end(), prompt.begin())) return 0;
        return static_cast<int>(committed_.size());
    }

    void clear() { committed_.clear(); }

    void publish(const std::vector<int>& prompt, const std::vector<int>& output,
                 int committed, int pending) {
        if (output.empty() || output.back() != pending ||
            static_cast<std::size_t>(committed) != prompt.size() + output.size() - 1)
            throw std::runtime_error("invalid committed chat chronology");
        committed_ = prompt;
        committed_.insert(committed_.end(), output.begin(), output.end() - 1);
    }
};
