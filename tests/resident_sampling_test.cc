#include "resident_sampling.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

#ifdef FORGE_LITERT_CPU_REFERENCE
#include "runtime/components/sampling_cpu_util.h"
#endif

namespace {
using namespace forge_g5;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void top_k_matches_sort() {
    std::mt19937 random(20261213);
    std::vector<float> logits(262147);
    std::vector<int> order(logits.size());
    Distribution candidates;
    for (int test = 0; test < 8; ++test) {
        for (auto& value : logits) value = static_cast<int>(random() % 401) - 200;
        logits[21] = 0.0f;
        logits[42] = -0.0f;
        logits[128] = 512.0f;
        logits.back() = std::nextafter(512.0f, 513.0f);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        for (int k : {1, 2, 17, 40, 256, 4096, static_cast<int>(logits.size())}) {
            exact_top_k(logits.data(), logits.size(), k, candidates);
            for (int j = 0; j < k; ++j)
                require(candidates[j].id == order[j], "top-k differed from full stable ordering");
        }
    }
    const auto inf = std::numeric_limits<float>::infinity();
    std::vector<float> masked(33, -inf);
    masked[32] = 10;
    sampling_distribution(masked.data(), masked.size(), {1, 0, 1}, candidates);
    require(candidates.size() == 1 && candidates[0].id == 32, "mask retained probability");
    for (float invalid : {inf, std::numeric_limits<float>::quiet_NaN()}) {
        masked[16] = invalid;
        bool failed = false;
        try {
            sampling_distribution(masked.data(), masked.size(), {1, 2, 1}, candidates);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        require(failed, "invalid logits accepted");
    }
}

void statistical_parity() {
    const Distribution p = {{0, 0, 0.50}, {1, 0, 0.30}, {2, 0, 0.20}};
    const Distribution q = {{0, 0, 0.20}, {2, 0, 0.45}, {3, 0, 0.35}};
    SamplingStreams streams(20261213);
    constexpr int samples = 500000;
    std::array<int, 4> frequencies{}, residual{}, proposed{}, accepted{};
    Distribution work;
    for (int i = 0; i < samples; ++i) {
        const int draft = draw_token(q, streams.assistant);
        ++proposed[draft];
        if (accept_proposal(p, q, draft, streams.target)) {
            ++accepted[draft];
            ++frequencies[draft];
        } else {
            work = p;
            const int id = draw_residual(work, q, streams.target);
            ++residual[id];
            ++frequencies[id];
        }
    }
    const auto within = [](int count, int total, double expectation) {
        const auto bound = 6 * std::sqrt(total * expectation * (1 - expectation));
        require(std::abs(count - total * expectation) <= bound, "observed mass outside six sigma");
    };
    for (const auto& item : p) within(frequencies[item.id], samples, item.mass);
    require(frequencies[3] == 0 && residual[2] == 0 && residual[3] == 0,
            "accepted or residual support was incorrect");
    require(accepted[0] == proposed[0] && accepted[3] == 0, "deterministic decisions diverged");
    within(accepted[2], proposed[2], 0.20 / 0.45);
    within(residual[0], residual[0] + residual[1], 0.5);
    std::cout << "observations=" << frequencies[0] << ',' << frequencies[1] << ','
              << frequencies[2] << " accepted=" << accepted[0] + accepted[2]
              << " residual=" << residual[0] << ',' << residual[1] << '\n';
}

void rng_state() {
    SamplingStreams state(UINT64_MAX), retry = state;
    for (int i = 0; i < 100; ++i) state.assistant.uniform();
    for (int i = 0; i < 100; ++i)
        require(state.target.uniform() == retry.target.uniform(), "assistant changed target stream");
    const Distribution certain = {{0, 0, 1}};
    require(draw_token(certain, state.target) == 0, "point mass did not draw its token");
    require(state.target.state == retry.target.state, "point mass advanced RNG");
}

void logits_distributions(int count, char** paths) {
    constexpr size_t vocab = 262144;
    std::vector<float> logits(vocab);
    Distribution distribution;
    const SamplingParams profiles[] = {{.35f, 32, .85}, {.75f, 48, .92}, {1.25f, 96, .97}};
    std::cout << std::setprecision(17);
    for (int i = 0; i < count; ++i) {
        std::ifstream input(paths[i], std::ios::binary);
        require(static_cast<bool>(input), "could not open captured logits");
        int row = 0;
        while (input.read(reinterpret_cast<char*>(logits.data()), vocab * sizeof(float))) {
            for (const auto& profile : profiles) {
                sampling_distribution(logits.data(), vocab, profile, distribution);
                std::cout << i << ' ' << row << ' ' << profile.top_k;
                for (const auto& candidate : distribution)
                    std::cout << ' ' << candidate.id << ' ' << candidate.mass;
                std::cout << '\n';
            }
            ++row;
        }
        require(row > 0 && input.eof() && input.gcount() == 0, "incomplete captured logit row");
    }
}

void replay_distributions(const char* path) {
    std::ifstream input(path);
    require(static_cast<bool>(input), "could not open real p and q distributions");
    size_t count = 0;
    SamplingStreams streams(20261213);
    Distribution p, q, residual;
    const auto read = [&](Distribution& out, size_t size) {
        out.resize(size);
        for (auto& item : out) {
            input >> item.id >> item.mass;
            require(static_cast<bool>(input) && item.mass > 0, "invalid captured distribution");
        }
    };
    int row = 0;
    double expected_accepted = 0;
    int observed_accepted = 0;
    constexpr int samples = 32768;
    while (input >> count) {
        read(p, count);
        require(static_cast<bool>(input >> count), "missing captured proposal distribution");
        read(q, count);
        order_by_token(q);
        std::vector<int> frequencies(262144);
        double overlap = 0;
        for (const auto& item : p) overlap += std::min(item.mass, mass_by_token(q, item.id));
        expected_accepted += overlap * samples;
        for (int trial = 0; trial < samples; ++trial) {
            int id = draw_token(q, streams.assistant);
            if (accept_proposal(p, q, id, streams.target)) {
                ++observed_accepted;
            } else {
                residual = p;
                id = draw_residual(residual, q, streams.target);
            }
            ++frequencies.at(id);
        }
        int counted = 0;
        for (const auto& item : p) {
            const double expected = item.mass * samples;
            const double sigma = std::sqrt(expected * (1 - item.mass));
            require(std::abs(frequencies.at(item.id) - expected) <= 7 * sigma + 5,
                    "captured-row observed mass diverged from target");
            counted += frequencies.at(item.id);
        }
        require(counted == samples, "output token outside the captured target support");
        ++row;
    }
    require(row > 0, "no paired captures");
    std::cout << "paired_rows=" << row << " draws=" << row * samples
              << " observed_accepted=" << observed_accepted
              << " expected_accepted=" << expected_accepted << '\n';
}

#ifdef FORGE_LITERT_CPU_REFERENCE
void litert_cpu_parity() {
    std::mt19937 random(19);
    Distribution candidates;
    std::vector<float> logits(1021);
    std::vector<std::vector<float>> peaks, scores;
    int comparisons = 0;
    double max_error = 0;
    for (int test = 0; test < 12; ++test) {
        // Distinct logits avoid the reference heap's unspecified cutoff ties.
        std::iota(logits.begin(), logits.end(), -200.0f);
        std::shuffle(logits.begin(), logits.end(), random);
        for (float& value : logits) value *= .012f;
        for (float temperature : {.35f, .75f, 1.3f}) {
            for (int k : {1, 17, 40, 128}) {
                for (float p : {.70f, .90f, 1.0f}) {
                    auto top = litert::lm::TopKTokenIds(logits, k);
                    require(top.ok(), "LiteRT TopKTokenIds");
                    auto cpu = litert::lm::Softmax(logits, top.value()[0], temperature, 1, 1, peaks);
                    require(cpu.ok(), "LiteRT Softmax");
                    sampling_distribution(logits.data(), logits.size(), {temperature, k, p}, candidates);
                    double mass = 0;
                    int kept = 0;
                    do {
                        mass += cpu.value()[0][kept++];
                    } while (kept < k && mass < p);
                    require(static_cast<int>(candidates.size()) == kept, "LiteRT nucleus support differed");
                    for (int i = 0; i < kept; ++i) {
                        require(candidates[i].id == top.value()[0][i], "LiteRT nucleus order differed");
                        max_error = std::max(max_error, std::abs(candidates[i].mass - cpu.value()[0][i] / mass));
                    }
                    float uniform = static_cast<float>(random() >> 9) * 0x1.0p-23f;
                    const auto sampled = litert::lm::TopKTopPSampling(logits, k, p, temperature,
                        absl::MakeConstSpan(&uniform, 1), 1, 1, scores);
                    require(sampled.ok(), "LiteRT TopKTopPSampling");
                    require(draw_weighted(candidates, uniform) == (*sampled)[0][0], "LiteRT uniform draw differed");
                    ++comparisons;
                }
            }
        }
    }
    require(max_error < 1e-6, "LiteRT probability tolerance exceeded");
    std::cout << "LiteRT CPU comparisons=" << comparisons << " max_probability_error=" << max_error << '\n';
}
#endif
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--dump") {
        logits_distributions(argc - 2, argv + 2);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--replay") {
        replay_distributions(argv[2]);
        return 0;
    }
    top_k_matches_sort();
    statistical_parity();
    rng_state();
#ifdef FORGE_LITERT_CPU_REFERENCE
    litert_cpu_parity();
#endif
    std::cout << "sampling tests passed\n";
}
