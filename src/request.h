#pragma once

#include <sstream>
#include <stdexcept>
#include <string>
#include "resident_draft_depth.h"

struct RequestOptions {
    std::string label, prompt_file, evidence;
    int depth = 0, limit = 0, prefill_width = 128;
    bool use_short = true;
    bool use_ring = false;
};

// Each record can end in an optional route name followed by an optional
// prefill width. The five-column records used by existing fixtures stay valid.
inline bool parse_request(const std::string& line, RequestOptions& result) {
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof()) return false;
    result = {};
    std::string depth;
    if (!(row >> result.label >> result.prompt_file >> depth >> result.limit >> result.evidence)
            || result.limit <= 0)
        throw std::runtime_error("invalid request fields");
    if (depth == "adaptive") {
        result.depth = kAdaptiveDraftDepth;
    } else {
        std::istringstream number(depth);
        if (!(number >> result.depth) || !number.eof() ||
            (result.depth != 0 && result.depth != 1 && result.depth != 3 && result.depth != 7))
            throw std::runtime_error("invalid draft depth");
    }
    std::string option;
    if (!(row >> option)) return true;
    if (option == "full" || option == "short" || option == "ring") {
        result.use_short = option == "short";
        result.use_ring = option == "ring";
        if (!(row >> option)) return true;
    }
    if (option == "8") result.prefill_width = 8;
    else if (option != "128") throw std::runtime_error("invalid prefill width");
    if (row >> option) throw std::runtime_error("unexpected request field");
    return true;
}
