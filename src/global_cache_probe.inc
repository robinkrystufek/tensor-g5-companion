// Diagnostic only. Keep the production cache and the trained target untouched.
struct FourBitGroup {
    _Float16 scale;
    uint8_t codes[16];
};
static_assert(sizeof(FourBitGroup) == 18);

void repack_globals(Graph& graph, int begin, int count) {
    for (int owner : {5, 11, 17, 23}) {
        for (char side : {'k', 'v'}) {
            std::string name = "kv_cache_" + std::string(1, side) + "_" + std::to_string(owner);
            auto& edge = graph.get(name);
            if (edge.type != 9 || edge.size != 2 * kCapacity * 512)
                throw std::runtime_error("unexpected global history geometry");
            std::vector<FourBitGroup> packed(count * 2 * 16);
            auto address = [&](int pos, int head, int dim) {
                return side == 'k' ? (head * kCapacity + pos) * 512 + dim
                                   : (head * 512 + dim) * kCapacity + pos;
            };
            auto start = Clock::now();
            {
                Mapping mapped(edge, false);
                auto* data = reinterpret_cast<const int8_t*>(mapped.data);
                for (int i = 0; i < count; ++i) for (int h = 0; h < 2; ++h)
                    for (int g = 0; g < 16; ++g) {
                        auto& block = packed[(i * 2 + h) * 16 + g];
                        int maxval = 0;
                        for (int j = 0; j < 32; ++j)
                            maxval = std::max(maxval, std::abs(int(data[address(i + begin, h, 32*g+j)])));
                        block.scale = float(maxval) / 7;
                        for (int j = 0; j < 32; j += 2) {
                            auto code = [&](int channel) {
                                int v = data[address(i + begin, h, 32*g+channel)];
                                return 8 + (maxval ? std::clamp(int(std::nearbyint(v / float(block.scale))), -7, 7) : 0);
                            };
                            block.codes[j/2] = code(j) | (code(j+1) << 4);
                        }
                    }
            }
            auto pack_us = micros(start);
            start = Clock::now();
            {
                Mapping mapped(edge, true);
                auto* data = reinterpret_cast<int8_t*>(mapped.data);
                for (int i = 0; i < count; ++i) for (int h = 0; h < 2; ++h)
                    for (int g = 0; g < 16; ++g) {
                        const auto& block = packed[(i * 2 + h) * 16 + g];
                        for (int j = 0; j < 32; ++j) {
                            int q = ((block.codes[j/2] >> (4*(j%2))) & 15) - 8;
                            data[address(i + begin, h, g*32+j)] =
                                std::clamp(int(std::nearbyint(q * float(block.scale))), -128, 127);
                        }
                    }
            }
            std::cout << "PACK edge=" << name << " rows=" << count << " bytes=" << packed.size()*18
                      << " pack_map_us=" << pack_us << " unpack_map_us=" << micros(start) << '\n';
        }
    }
}

void global_probe(Api& api, Graph& target, Features& features, int start, int last) {
    constexpr int count = 4;
    if (start + count > kCapacity) throw std::runtime_error("probe exceeds context");
    auto original = target.snapshot();
    Ids ids{last};
    std::vector<Graph::History> reference, singles;
    for (int i = 0; i < count; ++i) {
        features.target(target, start+i, Ids(kWidth, ids.back()), 1, kCapacity);
        target.run(api);
        reference.push_back(target.active(0));
        RankTiming rank;
        ids.push_back(target.rank(1, true, rank).front());
        target.commit(start+i, 1, kCapacity, kWidth);
    }
    target.restore(original);
    repack_globals(target, 0, start);
    auto compressed = target.snapshot();
    for (int i = 0; i < count; ++i) {
        features.target(target, start+i, Ids(kWidth, ids[i]), 1, kCapacity);
        target.run(api);
        singles.push_back(target.active(0));
        RankTiming rank;
        int predicted = target.rank(1, true, rank).front();
        auto floats = [](const std::vector<char>& bytes) {
            if (bytes.size() % sizeof(float)) throw std::runtime_error("unaligned FP32 extent");
            std::vector<float> out(bytes.size()/sizeof(float));
            memcpy(out.data(), bytes.data(), bytes.size());
            return out;
        };
        auto orig = floats(reference[i].at("logits"));
        auto alt = floats(singles.back().at("logits"));
        double am = *std::max_element(orig.begin(), orig.end()), bm = *std::max_element(alt.begin(), alt.end());
        double az = 0, bz = 0, diff = 0;
        for (size_t j = 0; j < orig.size(); ++j) {
            double p = std::exp(orig[j]-am);
            az += p;
            bz += std::exp(alt[j]-bm);
            diff += p*((orig[j]-am)-(alt[j]-bm));
        }
        auto base = floats(reference[i].at("activations")), changed = floats(singles.back().at("activations"));
        double error = 0, signal = 0;
        for (size_t j = 0; j < base.size(); ++j) {
            error += std::pow(double(base[j])-changed[j], 2);
            signal += double(base[j])*base[j];
        }
        std::cout << "FIDELITY position=" << start+i << " reference=" << ids[i+1] << " candidate=" << predicted
                  << " kl=" << diff/az + std::log(bz/az) << " hidden_relative_rms=" << std::sqrt(error/signal) << '\n';
        target.commit(start+i, 1, kCapacity, kWidth);
        repack_globals(target, start+i, 1);
    }
    auto endpoint = target.snapshot();
    target.restore(compressed);
    ids.resize(kWidth, last);
    features.target(target, start, ids, count, kCapacity);
    target.run(api);
    for (int i = 0; i < count; ++i) {
        auto active = target.active(i);
        for (auto& [name, bytes] : active) if (bytes != singles[i].at(name))
            std::cout << "CAUSAL_MISMATCH row=" << i << " edge=" << name << '\n';
    }
    target.commit(start, count, kCapacity, kWidth);
    repack_globals(target, start, count);
    std::cout << "GLOBAL_PROBE rows=" << count << " histories_equal=" << (target.snapshot() == endpoint) << std::endl;
}
