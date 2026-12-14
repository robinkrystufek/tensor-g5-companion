// Native persistent decode from an observed stock prefill boundary.
#define main warm_runner_main
#include "warm_runner.cc"
#undef main
#include "resident_greedy.h"
#include "resident_sampling.h"
#include "resident_cluster_head.h"
#include "tensorflow/lite/c/c_api.h"
#include <array>
#include <iomanip>
#include <optional>

namespace {
constexpr int kContext = 640, kWidth = 8, kHidden = 2560, kVocab = 262144;
constexpr float kMasked = -1e9f;
int64_t micros(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}
struct Mapping {
    AHardwareBuffer* buffer;
    char* data;
    int64_t* unlock_ns;
    explicit Mapping(AHardwareBuffer* buffer, uint64_t cpu_usage, int64_t* lock_ns = nullptr,
                     int64_t* unlock_ns = nullptr) : buffer(buffer), unlock_ns(unlock_ns) {
        void* ptr = nullptr;
        const auto begin = Clock::now();
        CALL(AHardwareBuffer_lock(buffer, cpu_usage, -1, nullptr, &ptr));
        if (lock_ns) *lock_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        data = static_cast<char*>(ptr);
    }
    Mapping(Edge& edge, bool write, int64_t* lock_ns = nullptr, int64_t* unlock_ns = nullptr)
        : Mapping(edge.buffer, edge.cpu_usage(write), lock_ns, unlock_ns) { data += edge.offset; }
    ~Mapping() {
        const auto begin = Clock::now();
        AHardwareBuffer_unlock(buffer, nullptr);
        if (unlock_ns)
            *unlock_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};
struct RankTiming { int64_t map_us = 0, scan_us = 0; int rows = 0; };
struct CommitTiming {
    int64_t read_lock = 0, read_unlock = 0, write_lock = 0, write_unlock = 0;
    int64_t plan = 0, key = 0, value = 0;
    int64_t activation_lock = 0, activation_copy = 0, activation_unlock = 0;
};
struct InvokeTiming { int64_t prepare_us = 0, submit_us = 0, fence_us = 0; };
struct LocalCacheView { int slots = 0, origin = 0; };
int64_t nanos(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
struct Graph {
    using History = std::map<std::string, std::vector<char>>;
    Plan plan;
    std::map<std::string, int> ports;
    Set alias;
    int fd;
    ThrInvocationContext* invocation = nullptr;
    AHardwareBuffer* history_arena = nullptr;
    AHardwareBuffer* output_arena = nullptr;
    explicit Graph(const std::string& name) : plan(read_plan((name + ".tsv").c_str())),
        fd(open((name + ".bin").c_str(), O_RDONLY | O_CLOEXEC)) {
        std::ifstream input(name + ".ports");
        for (std::string port; input >> port;) {
            int id;
            if (!(input >> id) || !ports.emplace(port, id).second || !plan.edges.count(id))
                throw std::runtime_error("invalid graph binding " + port);
        }
        if (fd < 0 || ports.size() != plan.in.size() + plan.out.size())
            throw std::runtime_error("incomplete graph plan " + name);
    }
    Graph(Plan graph, std::map<std::string, int> named_ports, int package_fd)
        : plan(std::move(graph)), ports(std::move(named_ports)), fd(dup(package_fd)) {
        if (fd < 0 || ports.size() != plan.in.size() + plan.out.size())
            throw std::runtime_error("incomplete packaged graph");
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() { close(fd); }
    Edge& get(const std::string& name) { return plan.edges.at(ports.at(name)); }
    int rank_candidates(RankTiming& timing) {
        constexpr size_t count = 4096;
        std::array<float, count> scores;
        std::array<int32_t, count> tokens;
        if (get("candidate_scores").type != 0 || get("candidate_scores").size != sizeof(scores)
                || get("candidate_token_ids").type != 2 || get("candidate_token_ids").size != sizeof(tokens))
            throw std::runtime_error("native candidate head output mismatch");
        auto begin = Clock::now();
        read("candidate_scores", scores.data(), sizeof(scores));
        read("candidate_token_ids", tokens.data(), sizeof(tokens));
        timing.map_us += micros(begin);
        begin = Clock::now();
        float best = -std::numeric_limits<float>::infinity();
        int token = kVocab;
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] < 0 || tokens[i] >= kVocab || !std::isfinite(scores[i]))
                throw std::runtime_error("invalid native candidate token or score");
            const float score = 30.0f * std::tanh(scores[i] * (1.0f / 30.0f));
            if (score > best || (score == best && tokens[i] < token)) {
                best = score;
                token = tokens[i];
            }
        }
        timing.scan_us += micros(begin);
        ++timing.rows;
        return token;
    }
    AHardwareBuffer* pack(Api& a, ThrContext* ctx, const std::vector<Edge*>& edges) {
        // Pixel uses 16 KiB pages. Each Tachyon registration owns only its
        // logical tensor and alignment padding within the shared allocation.
        constexpr size_t alignment = 16384;
        AHardwareBuffer_Desc desc{};
        desc.height = desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
        desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                     AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        size_t bytes = 0;
        for (const auto* edge : edges) {
            if (edge->buffer) throw std::runtime_error("cache arena already registered");
            bytes += (edge->size + alignment - 1) / alignment * alignment;
        }
        desc.width = bytes;
        if (!bytes || desc.width != bytes) throw std::runtime_error("cache arena size out of bounds");
        AHardwareBuffer* buffer = nullptr;
        CALL(AHardwareBuffer_allocate(&desc, &buffer));
        size_t offset = 0;
        for (auto* edge : edges) {
            const size_t registered = (edge->size + 63) / 64 * 64;
            step = "cache arena registration offset " + std::to_string(offset);
            CALL(a.thrRegisterBufferWithOffset(ctx, kThrBufferTypeAHardwareBuffer, buffer, offset, registered,
                                               &edge->handle));
            AHardwareBuffer_acquire(buffer);
            edge->buffer = buffer;
            edge->offset = offset;
            offset += (registered + alignment - 1) / alignment * alignment;
        }
        AHardwareBuffer_release(buffer);
        return buffer;
    }
    void setup_cache(Api& a, ThrContext* ctx, const std::string& mode, bool history_only = false) {
        if (mode != "1" && mode != "rare" && mode != "output" && mode != "history")
            throw std::runtime_error("invalid cache mapping mode");
        std::vector<Edge*> history, output;
        for (const auto& [name, id] : ports) {
            if (name.rfind("kv_cache_", 0) == 0) history.push_back(&plan.edges.at(id));
            if (name.rfind("kv_slice_", 0) == 0 || name == "activations") output.push_back(&plan.edges.at(id));
        }
        if (history.size() != 48 || output.size() != 49)
            throw std::runtime_error("unexpected packed cache ports");
        if (mode == "1" || mode == "history") history_arena = pack(a, ctx, history);
        if (!history_only && (mode == "1" || mode == "output")) output_arena = pack(a, ctx, output);
        if (mode == "rare")
            for (auto* edge : history) edge->rare_cpu_access = true;
    }
    void share(Graph& target) {
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            auto& edge = plan.edges.at(id);
            auto& resident = target.get(name);
            if (!resident.buffer || edge.size != resident.size || edge.type != resident.type)
                throw std::runtime_error("assistant resident cache mismatch");
            edge = resident;
            alias.insert(id);
        }
    }
    void rebind_view(Api& api, ThrContext* context, int port, size_t offset) {
        auto& edge = plan.edges.at(port);
        const auto& id = edge_id(port);
        CALL(api.thrInvocationContextDetachBuffer(invocation, context, id.c_str(), edge.handle));
        CALL(api.thrUnregisterBuffer(context, edge.handle));
        edge.offset = offset;
        CALL(api.thrRegisterBufferWithOffset(context, kThrBufferTypeAHardwareBuffer, edge.buffer,
                                             offset, edge.size, &edge.handle));
        CALL(api.thrInvocationContextAttachBuffer(invocation, context, id.c_str(), edge.handle));
    }
    void dispose(Api& a, ThrContext* ctx) {
        for (const auto& [id, edge] : plan.edges) if (edge.buffer && !alias.count(id)) {
            CALL(a.thrUnregisterBuffer(ctx, edge.handle));
            AHardwareBuffer_release(edge.buffer);
        }
    }
    void write(const std::string& name, const void* data, size_t bytes, size_t offset = 0) {
        auto& edge = get(name);
        if (offset + bytes > edge.size) throw std::runtime_error("wrong input size " + name);
        Mapping map(edge, true);
        memcpy(map.data + offset, data, bytes);
    }
    void read(const std::string& name, void* data, size_t bytes, size_t offset = 0) {
        auto& edge = get(name);
        if (offset + bytes > edge.size) throw std::runtime_error("wrong output size " + name);
        Mapping map(edge, false);
        memcpy(data, map.data + offset, bytes);
    }
    void load(const std::string& path) {
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            auto& edge = plan.edges.at(id);
            Mapping map(edge, true);
            std::ifstream file(path + "/" + name + ".bin", std::ios::binary);
            if (!file.read(map.data, edge.size) || file.peek() != EOF)
                throw std::runtime_error("wrong prefill cache " + name);
        }
    }
    void clear_history() {
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            auto& edge = plan.edges.at(id);
            if (edge.type != 9) throw std::runtime_error("expected symmetric INT8 history");
            Mapping map(edge, true);
            memset(map.data, 0, edge.size);
        }
    }
    void dump(const std::string& path) {
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            auto& edge = plan.edges.at(id);
            Mapping map(edge, false);
            std::ofstream file(path + "/" + name + ".bin", std::ios::binary);
            if (!file.write(map.data, edge.size))
                throw std::runtime_error("could not retain signed end state " + name);
        }
    }
    History snapshot() {
        History history;
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            auto& bytes = history[name];
            bytes.resize(plan.edges.at(id).size);
            read(name, bytes.data(), bytes.size());
        }
        return history;
    }
    void restore(const History& history) {
        for (const auto& [name, bytes] : history) write(name, bytes.data(), bytes.size());
    }
    History active(int row) {
        History result;
        for (const auto& [name, id] : ports) {
            const bool signed_slice = name.rfind("kv_slice_", 0) == 0;
            if (!signed_slice && name != "logits" && name != "activations") continue;
            auto& edge = plan.edges.at(id);
            auto& bytes = result[name];
            bytes.resize(edge.size / kWidth);
            Mapping map(edge, false);
            if (!signed_slice) {
                memcpy(bytes.data(), map.data + row * bytes.size(), bytes.size());
            } else if (name[9] == 'k') {
                const size_t stride = bytes.size() / 2;
                for (int head = 0; head < 2; ++head)
                    memcpy(bytes.data() + head * stride, map.data + (head * kWidth + row) * stride, stride);
            } else {
                for (size_t channel = 0; channel < bytes.size(); ++channel)
                    bytes[channel] = map.data[channel * kWidth + row];
            }
        }
        if (result.size() != 50) throw std::runtime_error("expected all 50 active outputs");
        return result;
    }
    int64_t run(Api& a, InvokeTiming* timing = nullptr) {
        auto start = Clock::now();
        CALL(a.thrInvocationContextPrepareForInvoke(invocation, false));
        const auto prepared = Clock::now();
        CALL(a.thrInvocationContextInvokeOnce(invocation));
        const auto submitted = Clock::now();
        CALL(a.thrInvocationContextWait(invocation));
        if (timing) {
            timing->prepare_us += std::chrono::duration_cast<std::chrono::microseconds>(prepared - start).count();
            timing->submit_us += std::chrono::duration_cast<std::chrono::microseconds>(submitted - prepared).count();
            timing->fence_us += micros(submitted);
        }
        return micros(start);
    }
    template <typename Consumer>
    void visit_ranks(int width, bool vector, RankTiming& timing, Consumer consume) {
        auto& edge = get("logits");
        if (width < 1 || width > kWidth || edge.type != 0 ||
            edge.size < static_cast<size_t>(width) * kVocab * sizeof(float))
            throw std::runtime_error("wrong logit shape");
        auto map_begin = Clock::now();
        Clock::time_point unmap_begin;
        {
            Mapping map(edge, false);
            timing.map_us += micros(map_begin);
            const auto* values = reinterpret_cast<const float*>(map.data);
            consume([&](int row) {
                if (row < 0 || row >= width) throw std::runtime_error("requested logit row out of bounds");
                const auto scan_begin = Clock::now();
                const auto* row_values = values + static_cast<size_t>(row) * kVocab;
                const int best = vector ? forge_g5::vector_argmax(row_values, kVocab)
                                        : forge_g5::scalar_argmax(row_values, kVocab);
                timing.scan_us += micros(scan_begin);
                ++timing.rows;
                return best;
            });
            unmap_begin = Clock::now();
        }
        timing.map_us += micros(unmap_begin);
    }
    Ids rank(int width, bool vector, RankTiming& timing) {
        Ids result;
        visit_ranks(width, vector, timing, [&](const auto& row_rank) {
            for (int row = 0; row < width; ++row) result.push_back(row_rank(row));
        });
        return result;
    }
    Ids rank(int width) {
        RankTiming diagnostic;
        return rank(width, false, diagnostic);
    }
    template <typename Consumer>
    void visit_distributions(int width, RankTiming& timing, Consumer consume) {
        auto& edge = get("logits");
        if (width < 1 || width > kWidth || edge.type != 0 ||
            edge.size < static_cast<size_t>(width) * kVocab * sizeof(float))
            throw std::runtime_error("wrong sampling logit shape");
        const auto map_begin = Clock::now();
        Clock::time_point unmap_begin;
        {
            Mapping map(edge, false);
            timing.map_us += micros(map_begin);
            const auto* values = reinterpret_cast<const float*>(map.data);
            consume([&](int row, const forge_g5::SamplingParams& params, forge_g5::Distribution& out) {
                if (row < 0 || row >= width) throw std::runtime_error("requested sampling row out of bounds");
                const auto scan_begin = Clock::now();
                forge_g5::sampling_distribution(values + static_cast<size_t>(row) * kVocab,
                                                kVocab, params, out);
                timing.scan_us += micros(scan_begin);
                ++timing.rows;
            });
            unmap_begin = Clock::now();
        }
        timing.map_us += micros(unmap_begin);
    }
    void log_proposal_scores(int position, const Ids& proposals, int valid, int accepted, int target) {
        if (accepted + 1 >= valid) return;
        auto& edge = get("logits");
        if (edge.type != 0 || edge.size < static_cast<size_t>(valid) * kVocab * sizeof(float))
            throw std::runtime_error("wrong diagnostic logit shape");
        Mapping map(edge, false);
        const auto* values = reinterpret_cast<const float*>(map.data);
        for (int row = accepted; row + 1 < valid; ++row) {
            const auto* scores = values + static_cast<size_t>(row) * kVocab;
            const int draft = proposals.at(row + 1);
            int winner = -1, runner = -1, rank = 1;
            for (int id = 0; id < kVocab; ++id) {
                if (winner < 0 || scores[id] > scores[winner]) {
                    runner = winner;
                    winner = id;
                } else if (runner < 0 || scores[id] > scores[runner]) {
                    runner = id;
                }
                rank += scores[id] > scores[draft] || (scores[id] == scores[draft] && id < draft);
            }
            if (row == accepted && winner != target)
                throw std::runtime_error("native score scan disagrees with verifier");
            std::cout << std::setprecision(9) << "PROPOSAL_SCORE position=" << position
                      << " depth=" << row + 1 << " winner=" << winner << " runner=" << runner
                      << " draft=" << draft << " winner_logit=" << scores[winner]
                      << " runner_logit=" << scores[runner] << " draft_logit=" << scores[draft]
                      << " draft_rank=" << rank << '\n';
        }
    }
    void commit(int position, int count, int capacity = kContext, int width = kWidth,
                float* activation = nullptr, CommitTiming* timing = nullptr,
                const Set* externally_committed = nullptr, LocalCacheView local = {}, Graph* absolute_mirror = nullptr) {
        if (count < 1 || count > width || position < 0 || position > capacity - count)
            throw std::runtime_error("invalid committed prefix");
        const auto plan_begin = Clock::now();
        const size_t activation_offset = (count - 1) * kHidden * sizeof(float);
        Edge* activation_edge = activation ? &get("activations") : nullptr;
        if (activation_edge && activation_offset + kHidden * sizeof(float) > activation_edge->size)
            throw std::runtime_error("wrong retained activation size");
        auto extract = [&](const char* src) {
            const auto begin = Clock::now();
            memcpy(activation, src + activation_offset, kHidden * sizeof(float));
            if (timing) timing->activation_copy += nanos(begin);
        };
        if (timing) timing->plan += nanos(plan_begin);
        std::optional<Mapping> arena_read, arena_write;
        if (output_arena)
            arena_read.emplace(output_arena, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, timing ? &timing->read_lock : nullptr,
                               timing ? &timing->read_unlock : nullptr);
        if (history_arena)
            arena_write.emplace(history_arena, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, timing ? &timing->write_lock : nullptr,
                                timing ? &timing->write_unlock : nullptr);
        for (const auto& [name, id] : ports) if (name.rfind("kv_cache_", 0) == 0) {
            if (externally_committed && externally_committed->count(id)) continue;
            const auto port_begin = Clock::now();
            auto& old = plan.edges.at(id);
            auto& current = get("kv_slice_" + name.substr(9));
            const size_t channels = current.size / width;
            const bool compact = local.slots && old.size == channels * local.slots;
            const int extent = compact ? local.slots : capacity;
            const int slot = compact ? position - local.origin : position;
            if (!channels || old.type != 9 || current.type != 9 || channels % 2 ||
                current.size != channels * width || old.size != channels * extent ||
                slot < 0 || slot > extent - count) throw std::runtime_error("invalid signed ABI");
            if (timing) timing->plan += nanos(port_begin);
            std::optional<Mapping> from, to;
            if (!arena_read)
                from.emplace(current, false, timing ? &timing->read_lock : nullptr,
                             timing ? &timing->read_unlock : nullptr);
            if (!arena_write)
                to.emplace(old, true, timing ? &timing->write_lock : nullptr,
                           timing ? &timing->write_unlock : nullptr);
            const char* src = arena_read ? arena_read->data + current.offset : from->data;
            char* dst = arena_write ? arena_write->data + old.offset : to->data;
            const auto copy_begin = Clock::now();
            auto store_rows = [&](char* dst, int extent, int slot) {
                if (name[9] == 'k') {
                    const size_t stride = channels / 2;
                    for (int h = 0; h < 2; ++h)
                        memcpy(dst + (h * extent + slot) * stride,
                               src + h * width * stride, count * stride);
                } else {
                    for (size_t j = 0; j < channels; ++j)
                        memcpy(dst + j * extent + slot, src + j * width, count);
                }
            };
            store_rows(dst, extent, slot);
            if (compact && absolute_mirror) {
                auto& full = absolute_mirror->get(name);
                Mapping mirror(full, true);
                store_rows(mirror.data, capacity, position);
            }
            if (timing) (name[9] == 'k' ? timing->key : timing->value) += nanos(copy_begin);
        }
        if (!activation) return;
        if (arena_read) {
            extract(arena_read->data + activation_edge->offset);
        } else {
            Mapping activation_map(*activation_edge, false, timing ? &timing->activation_lock : nullptr,
                                   timing ? &timing->activation_unlock : nullptr);
            extract(activation_map.data);
        }
    }
};
struct CpuModel {
    TfLiteModel* model;
    TfLiteInterpreter* interpreter;
    std::map<std::string, TfLiteSignatureRunner*> signatures;
    explicit CpuModel(const char* path, const void* data = nullptr, size_t size = 0)
        : model(data ? TfLiteModelCreate(data, size) : TfLiteModelCreateFromFile(path)) {
        auto* options = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(options, 1);
        interpreter = model ? TfLiteInterpreterCreate(model, options) : nullptr;
        TfLiteInterpreterOptionsDelete(options);
        if (!interpreter) throw std::runtime_error(std::string("initialize CPU support ") + path);
    }
    ~CpuModel() {
        for (const auto& [name, runner] : signatures) TfLiteSignatureRunnerDelete(runner);
        TfLiteInterpreterDelete(interpreter);
        TfLiteModelDelete(model);
    }
    TfLiteSignatureRunner* run(const std::string& name,
                               const std::map<std::string, std::pair<const void*, size_t>>& inputs) {
        auto it = signatures.find(name);
        if (it == signatures.end()) {
            auto* runner = TfLiteInterpreterGetSignatureRunner(interpreter, name.c_str());
            if (!runner || TfLiteSignatureRunnerAllocateTensors(runner) != kTfLiteOk)
                throw std::runtime_error("allocate CPU signature " + name);
            it = signatures.emplace(name, runner).first;
        }
        auto* runner = it->second;
        for (const auto& [key, data] : inputs) {
            auto* tensor = TfLiteSignatureRunnerGetInputTensor(runner, key.c_str());
            if (!tensor || TfLiteTensorCopyFromBuffer(tensor, data.first, data.second) != kTfLiteOk)
                throw std::runtime_error("write CPU signature " + name + "/" + key);
        }
        if (TfLiteSignatureRunnerInvoke(runner) != kTfLiteOk)
            throw std::runtime_error("invoke CPU signature " + name);
        return runner;
    }
};
const TfLiteTensor* output(TfLiteSignatureRunner* runner, const std::string& name) {
    auto* value = TfLiteSignatureRunnerGetOutputTensor(runner, name.c_str());
    if (!value || !TfLiteTensorData(value)) throw std::runtime_error("missing CPU output " + name);
    return value;
}
struct Support {
    CpuModel embed{"embed.tflite"}, ple{"ple.tflite"}, aux{"aux.tflite"}, mtp{"mtp-aux.tflite"};
    void target(Graph& graph, int position, const Ids& ids, int valid, int capacity = kContext) {
        if (ids.size() != kWidth || valid < 1 || valid > kWidth || position + valid > capacity)
            throw std::runtime_error("invalid resident timeline");
        const bool use_absolute = graph.ports.count("cache_position_k");
        if (capacity != kContext && !use_absolute)
            throw std::runtime_error("Extended context requires absolute-position attention");
        std::map<std::string, std::vector<float>> masks;
        for (int half = 0; half < 2; ++half) {
            const int start = std::min(position + 4 * half, capacity - 1);
            int absolute[4];
            for (int j = 0; j < 4; ++j) absolute[j] = std::min(start + j, capacity - 1);
            const auto tokens = std::make_pair(static_cast<const void*>(ids.data() + 4 * half), 4 * sizeof(int));
            auto put = [&](TfLiteSignatureRunner* runner, const char* source, const char* dest) {
                auto* value = output(runner, source);
                const size_t bytes = TfLiteTensorByteSize(value);
                if (bytes * 2 != graph.get(dest).size) throw std::runtime_error("wrong W4 auxiliary shape");
                graph.write(dest, TfLiteTensorData(value), bytes, half * bytes);
            };
            put(embed.run("verify_embedder", {{"token_ids", tokens}}), "embeddings", "embeddings");
            put(ple.run("verify_per_layer_embedder", {{"token_ids", tokens}}), "embeddings", "per_layer_embeddings");
            auto* rope = aux.run("verify_rope", {{"input_pos", {absolute, sizeof(absolute)}}});
            for (const char* name : {"pos_emb_cos", "pos_emb_local_cos", "pos_emb_local_sin", "pos_emb_sin"})
                put(rope, name, name);
            if (capacity != kContext) continue;
            auto* masked = aux.run("verify_mask_cache_640", {{"input_tokens", tokens},
                                                             {"time_step", {&start, sizeof(start)}}});
            for (const char* name : {"mask_local", "mask_global"}) {
                auto* tensor = output(masked, name);
                if (TfLiteTensorByteSize(tensor) != 4 * (kContext + 4) * sizeof(float))
                    throw std::runtime_error("wrong W4 mask shape");
                const auto* values = static_cast<const float*>(TfLiteTensorData(tensor));
                auto& mask = masks[name];
                for (int i = 0; i < 4; ++i) {
                    const int last = std::min(4 * half + i, valid - 1);
                    for (int j = 0; j < kContext; ++j) {
                        const bool visible = j < position ? values[i * (kContext + 4) + j] == 0
                                                          : use_absolute && j - position <= last;
                        mask.push_back(visible ? 0 : kMasked);
                    }
                    if (!use_absolute) for (int j = 0; j < kWidth; ++j)
                        mask.push_back(j <= last ? 0 : kMasked);
                }
            }
        }
        if (capacity != kContext) {
            for (bool local : {false, true}) {
                auto& mask = masks[local ? "mask_local" : "mask_global"];
                mask.assign(kWidth * capacity, kMasked);
                for (int row = 0; row < kWidth; ++row) {
                    const int last = position + std::min(row, valid - 1);
                    const int first = local ? std::max(0, last - 511) : 0;
                    std::fill(mask.begin() + row * capacity + first, mask.begin() + row * capacity + last + 1, 0.f);
                }
            }
        }
        for (const auto& [name, mask] : masks) {
            if (graph.get(name).size != mask.size() * sizeof(float)) throw std::runtime_error("wrong W8 mask shape");
            graph.write(name, mask.data(), mask.size() * sizeof(float));
        }
        if (use_absolute) {
            const int key[4] = {0, 0, position, 0}, value[4] = {0, 0, 0, position};
            graph.write("cache_position_k", key, sizeof(key));
            graph.write("cache_position_v", value, sizeof(value));
        }
    }
    void assistant_aux(Graph& graph, int pos, int capacity = kContext) {
        for (const auto& [signature, key] : {std::pair{std::string("rope"), "input_pos"},
                                            std::pair{"mask_cache_" + std::to_string(capacity), "time_step"}}) {
            auto* runner = mtp.run(signature, {{key, {&pos, sizeof(pos)}}});
            for (size_t i = 0; i < TfLiteSignatureRunnerGetOutputCount(runner); ++i) {
                const char* name = TfLiteSignatureRunnerGetOutputName(runner, i);
                auto* tensor = output(runner, name);
                const size_t bytes = TfLiteTensorByteSize(tensor);
                if (bytes != graph.get(name).size) throw std::runtime_error("assistant auxiliary shape differs");
                graph.write(name, TfLiteTensorData(tensor), bytes);
            }
        }
    }
    void assistant_embed(Graph& graph, int token, const std::vector<float>& hidden) {
        auto* runner = embed.run("decode_embedder", {{"token_ids", {&token, sizeof(token)}}});
        const auto* tensor = output(runner, "embeddings");
        if (TfLiteTensorByteSize(tensor) != kHidden * sizeof(float) || hidden.size() != kHidden)
            throw std::runtime_error("assistant conditioning shape differs");
        graph.write("activations", TfLiteTensorData(tensor), kHidden * sizeof(float));
        graph.write("activations", hidden.data(), hidden.size() * sizeof(float), kHidden * sizeof(float));
    }
};

template <class Features>
void prefill(Api& api, Graph& target, Features& support, const char* path, int position, int last_token,
             int capacity = kContext) {
    std::ifstream stream(path);
    Ids ids;
    for (int token; stream >> token;) {
        if (token < 0 || token >= kVocab) throw std::runtime_error("out-of-range native prompt token");
        ids.push_back(token);
    }
    if (!stream.eof() || ids.size() != position + 1 || ids.back() != last_token)
        throw std::runtime_error("frozen prompt differs from the last-token cap");
    const auto begin = Clock::now();
    target.clear_history();
    int64_t aux = 0, native = 0, commits = 0;
    int calls = 0;
    const int batch = std::getenv("FORGE_PREFILL_SINGLETON") ? 1 : kWidth;
    for (int at = 0; at < position; at += batch) {
        const int count = std::min(batch, position - at);
        Ids chunk(ids.begin() + at, ids.begin() + at + count);
        chunk.resize(kWidth, chunk.back());
        const auto make = Clock::now();
        support.target(target, at, chunk, count, capacity);
        aux += micros(make);
        native += target.run(api);
        const auto record = Clock::now();
        target.commit(at, count, capacity);
        commits += micros(record);
        ++calls;
    }
    std::cout << "PREFILL tokens=" << position << " calls=" << calls << " aux_us=" << aux
              << " target_us=" << native << " commit_us=" << commits << " prefill_us=" << micros(begin) << '\n';
    if (const char* path = std::getenv("FORGE_PREFILL_STATE_DIR")) target.dump(path);
}

void log_cache_phases(const CommitTiming& phases, const InvokeTiming& invoke, int position,
                      const std::vector<float>& activation) {
    uint64_t hash = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(activation.data());
    for (size_t i = 0; i < activation.size() * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    std::cout << "CACHE_PHASES physical=" << position
              << " prepare_us=" << invoke.prepare_us << " submit_us=" << invoke.submit_us
              << " fence_us=" << invoke.fence_us << " read_lock_ns=" << phases.read_lock
              << " read_unlock_ns=" << phases.read_unlock << " write_lock_ns=" << phases.write_lock
              << " write_unlock_ns=" << phases.write_unlock << " plan_ns=" << phases.plan
              << " key_copy_ns=" << phases.key << " value_copy_ns=" << phases.value
              << " activation_lock_ns=" << phases.activation_lock << " activation_copy_ns=" << phases.activation_copy
              << " activation_unlock_ns=" << phases.activation_unlock << " activation_fnv64=" << hash << '\n';
}

#include "resident_short_bucket.h"
#include "resident_ordered_ring.h"

struct GenerationObserver {
    virtual void checkpoint() = 0;
    virtual void generated(const Ids& ids) = 0;
    virtual void initial_logits(Graph&) {}
    virtual ~GenerationObserver() = default;
};
#include "resident_draft_depth.h"

// Extend three dense guesses using only tokens already present in this request.
int append_lookup_tail(Ids& block, const Ids& history, int room) {
    if (room <= 0 || block.size() != 4 || history.empty() || history.back() != block[0]) return 0;
    const int end = static_cast<int>(history.size());
    const int limit = std::min(16, end+3);
    int best = 3, source = -1;
    for (int after = end-room; after >= 4; --after) {
        int length = 0;
        while (length < std::min(limit, after)) {
            const int id = length < 3 ? block[3-length] : history[end+2-length];
            if (history[after-1-length] != id) break;
            ++length;
        }
        if (length > best) {
            best = length;
            source = after;
            if (best == limit) break;
        }
    }
    if (source < 0) return 0;
    block.insert(block.end(), history.begin()+source, history.begin()+source+room);
    return room;
}

struct GenerationEnd {
    int committed;
    int pending;
};

void trace_distribution(const char* source, int position, int width, int row,
                        const forge_g5::Distribution& distribution) {
    const auto precision = std::cout.precision();
    std::cout << "DISTRIBUTION source=" << source << " physical=" << position
              << " width=" << width << " row=" << row << " candidates=";
    const char* separator = "";
    std::cout << std::setprecision(17);
    for (const auto& item : distribution) {
        std::cout << separator << item.id << ':' << item.logit << ':' << item.mass;
        separator = ",";
    }
    std::cout << '\n';
    std::cout.precision(precision);
}

template <bool Sample = false, class Features>
GenerationEnd generate(Api& api, Graph& full_target, Graph& assistant, Features& support, const std::string& seed,
              int position, int token, int depth, int limit, const Set& stop,
              const ClusterHead* cluster = nullptr, int capacity = kContext, bool history_ready = false,
              ShortBucket* bucket = nullptr, GenerationObserver* observer = nullptr,
              bool retain_history = false, OrderedRing* ring = nullptr, const Ids* prompt = nullptr,
              forge_g5::SamplingRequest* sampling = nullptr) {
    if (position < 1 || position >= capacity || token < 0 || token >= kVocab)
        throw std::runtime_error("invalid last prompt token");
    const bool full_output_budget = capacity != kContext || limit == capacity - position - 1;
    if (bucket && (!history_ready || capacity != ShortBucket::full_capacity))
        throw std::runtime_error("short bucket requires initialized 4096-capacity state");
    if (ring && (!history_ready || bucket || capacity != OrderedRing::capacity))
        throw std::runtime_error("ordered ring requires its initialized absolute anchor");
    if (!history_ready) {
        if (const char* prompt = std::getenv("FORGE_PREFILL_FILE"))
            prefill(api, full_target, support, prompt, position, token, capacity);
        else full_target.load(seed);
    }
    auto run_target = [&](int position, int width) -> Graph& {
        if (ring) return ring->select(position, width);
        return bucket ? bucket->select(full_target, position, width) : full_target;
    };
    auto active_capacity = [&]() { return bucket ? bucket->capacity() : capacity; };
    auto commit_target = [&](Graph& target, int position, int width, int count, float* activation,
                             CommitTiming* timing) {
        if (ring) {
            ring->commit(position, width, count, activation, timing);
            return;
        }
        target.commit(position, count, active_capacity(), kWidth, activation, timing);
        if (bucket) bucket->accepted(full_target, position, count);
    };
    if (observer) observer->checkpoint();
    const auto cold = Clock::now();
    auto& cold_target = run_target(position, 1);
    support.target(cold_target, position, Ids(kWidth, token), 1, active_capacity());
    const auto cold_aux = micros(cold);
    const bool cache_trace = std::getenv("FORGE_CACHE_TRACE") != nullptr;
    InvokeTiming cold_invoke;
    const auto cold_wait = cold_target.run(api, cache_trace ? &cold_invoke : nullptr);
    const char* option = std::getenv("FORGE_GREEDY_VECTOR");
    const bool fast = option && std::string(option) == "1";
    const bool proposal_scores = std::getenv("FORGE_PROPOSAL_SCORES") != nullptr;
    const bool sampling_trace = Sample && std::getenv("FORGE_SAMPLING_TRACE") != nullptr;
    RankTiming cold_rank;
    struct SamplingScratch {
        forge_g5::Distribution target;
        std::array<forge_g5::Distribution, kWidth - 1> assistant;
    };
    std::optional<SamplingScratch> scratch;
    if constexpr (Sample) {
        scratch.emplace();
        cold_target.visit_distributions(1, cold_rank, [&](const auto& row_distribution) {
            row_distribution(0, sampling->target, scratch->target);
            if (sampling_trace) trace_distribution("target", position, 1, 0, scratch->target);
            token = forge_g5::draw_token(scratch->target, sampling->streams.target);
        });
    } else {
        token = cold_target.rank(1, fast, cold_rank).front();
    }
    if (observer) observer->initial_logits(cold_target);
    std::vector<float> activation(kHidden), projected(kHidden);
    CommitTiming cold_commit;
    commit_target(cold_target, position++, 1, 1, activation.data(), cache_trace ? &cold_commit : nullptr);
    int emitted = 1;
    if (observer) observer->generated({token});
    std::cout << "COLD token=" << token << " aux_us=" << cold_aux << " target_us=" << cold_wait
              << " sample_map_us=" << cold_rank.map_us << " sample_scan_us=" << cold_rank.scan_us
              << " round_us=" << micros(cold) << '\n';
    if (cache_trace) log_cache_phases(cold_commit, cold_invoke, position - 1, activation);
    const bool adaptive = depth == kAdaptiveDraftDepth;
    const char* lookup = std::getenv("FORGE_RING_LOOKUP_TAIL");
    const bool extend_dense = !Sample && ring && prompt && depth == 3 && lookup &&
                              std::strcmp(lookup, "1") == 0;
    const bool probabilistic = Sample && depth != 0 &&
        sampling->strategy == forge_g5::SamplingStrategy::probabilistic;
    Ids history;
    if (extend_dense) {
        history = *prompt;
        history.push_back(token);
    }
    AdaptiveDraftDepth policy;
    while (!stop.count(token) && position < capacity && emitted < limit) {
        if (observer) observer->checkpoint();
        const auto begin = Clock::now();
        const int allowance = std::min(capacity - position, limit - emitted);
        const int available_rows = std::max(1, active_capacity() - position);
        int valid = adaptive ? 1 + policy.proposals(available_rows, allowance)
                             : depth < capacity - position ? depth + 1 : 1;
        if (ring) {
            int desired = adaptive ? 1 + policy.proposals(kWidth, allowance) : depth + 1;
            if constexpr (Sample) desired = std::min(desired, allowance);
            valid = std::min(desired, OrderedRing::available(position));
            ring->note_split(position, desired, valid);
        }
        if constexpr (Sample) valid = std::min(valid, allowance);
        auto& target = run_target(position, valid);
        const auto draft_begin = bucket || ring ? Clock::now() : begin;
        Ids proposals{token};
        int64_t draft_wait = 0;
        RankTiming draft_rank;
        if (valid > 1) {
            support.assistant_aux(assistant, position, capacity);
            projected = activation;
            for (int i = 1; i < valid; ++i) {
                support.assistant_embed(assistant, proposals.back(), projected);
                draft_wait += assistant.run(api);
                if (probabilistic) {
                    auto& distribution = scratch->assistant[i - 1];
                    assistant.visit_distributions(1, draft_rank, [&](const auto& row_distribution) {
                        row_distribution(0, sampling->assistant, distribution);
                    });
                    if (sampling_trace) trace_distribution("assistant", position, valid, i - 1, distribution);
                    proposals.push_back(forge_g5::draw_token(distribution, sampling->streams.assistant));
                    forge_g5::order_by_token(distribution);
                    if (stop.count(proposals.back())) {
                        valid = i + 1;
                        break;
                    }
                } else if (cluster) {
                    ClusterHead::Hidden hidden;
                    const auto map_start = Clock::now();
                    auto& edge = assistant.get("head_input");
                    if (edge.size != sizeof(hidden) || edge.type != 0)
                        throw std::runtime_error("expected the FP32 256-element assistant hidden output");
                    assistant.read("head_input", hidden.data(), sizeof(hidden));
                    draft_rank.map_us += micros(map_start);
                    const auto scan_start = Clock::now();
                    const int selected = cluster->rank(hidden);
                    draft_rank.scan_us += micros(scan_start);
                    ++draft_rank.rows;
                    if (std::getenv("FORGE_CLUSTER_VERIFY") && cluster->rank(hidden, false) != selected)
                        throw std::runtime_error("NEON and scalar clustered winners diverged");
                    proposals.push_back(selected);
                } else if (assistant.ports.count("candidate_scores")) {
                    proposals.push_back(assistant.rank_candidates(draft_rank));
                } else {
                    proposals.push_back(assistant.rank(1, fast, draft_rank).front());
                }
                if (i + 1 < valid)
                    assistant.read("projected_activations", projected.data(), kHidden * sizeof(float));
            }
        }
        const int dense_width = valid;
        if (extend_dense && valid == 4) {
            const int room = std::min(OrderedRing::available(position), allowance) - valid;
            valid += append_lookup_tail(proposals, history, room);
        }
        const auto draft = valid > 1 ? micros(draft_begin) : 0;
        const auto aux_begin = Clock::now();
        proposals.resize(kWidth, token);
        support.target(target, position, proposals, valid, active_capacity());
        const auto aux = micros(aux_begin);
        InvokeTiming target_invoke;
        const auto verify = target.run(api, cache_trace ? &target_invoke : nullptr);
        const auto sample_begin = Clock::now();
        RankTiming target_rank;
        Ids output;
        int accepted = 0;
        // The correction or bonus is pending. Future unused prediction rows
        // cannot affect this decision or the signed retained cache prefix.
        const auto accept = [&](const auto& row_rank) {
            int prediction = row_rank(0);
            while (accepted + 1 < valid && accepted + 1 < allowance &&
                   !stop.count(prediction) && prediction == proposals[accepted + 1]) {
                output.push_back(prediction);
                prediction = row_rank(++accepted);
            }
            output.push_back(prediction);
        };
        if constexpr (Sample) {
            target.visit_distributions(valid, target_rank, [&](const auto& read_distribution) {
                auto& p = scratch->target;
                auto& rng = sampling->streams.target;
                const auto row_distribution = [&](int row) {
                    read_distribution(row, sampling->target, p);
                    if (sampling_trace) trace_distribution("target", position, valid, row, p);
                };
                if (!probabilistic) {
                    accept([&](int row) {
                        row_distribution(row);
                        return forge_g5::draw_token(p, rng);
                    });
                    return;
                }
                for (; accepted + 1 < valid; ++accepted) {
                    row_distribution(accepted);
                    const auto& q = scratch->assistant[accepted];
                    const int proposal = proposals[accepted + 1];
                    if (!forge_g5::accept_proposal(p, q, proposal, rng)) {
                        output.push_back(forge_g5::draw_residual(p, q, rng));
                        return;
                    }
                    output.push_back(proposal);
                    // The stop token is emitted but remains pending, just like a
                    // stop selected as a correction or as a bonus.
                    if (stop.count(proposal)) return;
                }
                row_distribution(accepted);
                output.push_back(forge_g5::draw_token(p, rng));
            });
        } else if (fast) {
            target.visit_ranks(valid, true, target_rank, accept);
        } else {
            const auto predicted = target.rank(valid, false, target_rank);
            accept([&](int row) { return predicted[row]; });
        }
        const auto sample = micros(sample_begin);
        const auto commit_begin = Clock::now();
        const int retained = accepted + 1;
        CommitTiming commit_phases;
        commit_target(target, position, valid, retained, activation.data(), cache_trace ? &commit_phases : nullptr);
        if (adaptive) policy.observe(valid - 1, accepted);
        const auto commit = micros(commit_begin);
        const auto all = micros(begin);
        std::cout << "ROUND physical=" << position << " valid=" << valid << " accepted=" << accepted
                  << " retained=" << retained << " native_draft_wait_us=" << draft_wait << " draft_us=" << draft
                  << " target_aux_us=" << aux << " target_us=" << verify << " sample_us=" << sample
                  << " sample_map_us=" << target_rank.map_us << " sample_scan_us=" << target_rank.scan_us
                  << " sample_rows=" << target_rank.rows << " draft_map_us=" << draft_rank.map_us
                  << " draft_scan_us=" << draft_rank.scan_us << " draft_rows=" << draft_rank.rows
                  << " commit_us=" << commit << " round_us=" << all << " emitted=";
        const char* separator = "";
        for (int id : output) { std::cout << separator << id; separator = ","; }
        if (extend_dense) std::cout << " lookup_rows=" << valid-dense_width;
        if (std::getenv("FORGE_DRAFT_TRACE")) {
            std::cout << " proposals=";
            for (int i = 0; i < valid; ++i) std::cout << (i ? "," : "") << proposals[i];
        }
        std::cout << '\n';
        if (cache_trace) log_cache_phases(commit_phases, target_invoke, position + retained - 1, activation);
        if (proposal_scores && !stop.count(output.back()) && accepted + 1 < allowance)
            target.log_proposal_scores(position, proposals, valid, accepted, output.back());
        position += retained;
        emitted += output.size();
        if (extend_dense) history.insert(history.end(), output.begin(), output.end());
        token = output.back();
        if (observer) observer->generated(output);
    }
    const auto terminal = stop.count(token) ? "eos" : position >= capacity ? "context"
                                            : full_output_budget ? "output-limit" : "smoke-cap";
    std::cout << "COMPLETE emitted=" << emitted << " next_position=" << position
              << " terminal=" << terminal
              << '\n';
    const char* state_path = std::getenv("FORGE_STATE_DIR");
    if (bucket && (retain_history || state_path)) bucket->finish(full_target);
    if (ring) ring->finish(retain_history || state_path,
                           state_path != nullptr || std::getenv("FORGE_RING_WITNESS") != nullptr);
    if (state_path) full_target.dump(state_path);
    auto& target = full_target;
    if (std::getenv("FORGE_VALIDATE_TAIL")) {
        if (capacity != kContext) throw std::runtime_error("The existing tail witness requires the 640 fixture");
        if (position != kContext - 1 || stop.count(token))
            throw std::runtime_error("The real continuation did not provide a valid last-slot pending token");
        const auto prior = target.snapshot();
        support.target(target, position, Ids(kWidth, token), 1);
        target.run(api);
        const auto active = target.active(0);
        const int selected = target.rank(1).front();
        const bool before_dummy = target.snapshot() == prior;
        Ids dummy(kWidth, token == 808 ? 9375 : 808);
        dummy.front() = token;
        support.target(target, position, dummy, 1);
        target.run(api);
        const auto other = target.active(0);
        int equal = 0;
        for (const auto& [name, bytes] : active) equal += bytes == other.at(name);
        std::cout << "TAIL physical=" << position << " pending=" << token << " selected=" << selected
                  << " active_equal=" << equal
                  << " state_preserved=" << (before_dummy && target.snapshot() == prior) << '\n';
    }
    return {position, token};
}

void oracle(Api& api, Graph& target, Support& support, const std::string& seed,
            int position, int token, int limit, const Set& stop) {
    target.load(seed);
    auto sequential = target.snapshot(), batched = sequential;
    int matched = 0;
    while (matched < limit && position < kContext && !stop.count(token)) {
        target.restore(sequential);
        Ids consumed, single_ids;
        const int width = std::min({kWidth, limit - matched, kContext - position});
        for (int i = 0; i < width && !stop.count(token); ++i) {
            consumed.push_back(token);
            support.target(target, position + i, Ids(kWidth, token), 1);
            target.run(api);
            token = target.rank(1).front();
            target.commit(position + i, 1);
            single_ids.push_back(token);
        }
        sequential = target.snapshot();
        target.restore(batched);
        const int valid = consumed.size();
        consumed.resize(kWidth, consumed.front());
        support.target(target, position, consumed, valid);
        target.run(api);
        const auto block_ids = target.rank(valid);
        const int prefix = std::mismatch(single_ids.begin(), single_ids.end(), block_ids.begin()).first - single_ids.begin();
        int drift = -1;
        if (prefix == valid) {
            target.commit(position, valid);
            batched = target.snapshot();
            drift = 0;
            for (const auto& [name, bytes] : batched) drift += bytes != sequential.at(name);
        }
        std::cout << "ORACLE physical=" << position << " compared=" << valid << " prefix=" << prefix
                  << " signed_drift=" << drift << " singleton=";
        auto emit = [](const Ids& tokens) {
            const char* separator = "";
            for (int id : tokens) { std::cout << separator << id; separator = ","; }
        };
        emit(single_ids);
        std::cout << " block=";
        emit(block_ids);
        std::cout << '\n';
        matched += prefix;
        if (prefix != valid) break;
        position += valid;
    }
    std::cout << "ORACLE_COMPLETE matching_predictions=" << matched << " limit=" << limit << '\n';
}

void forced(Api& api, Graph& target, Support& support, const std::string& seed, int position, int token) {
    target.load(seed);
    const auto initial = target.snapshot();
    const Set counts{1, 2, 4, 8};
    std::map<int, Graph::History> chronological;
    std::vector<Graph::History> outputs;
    Ids prompts, selected;
    for (int i = 0; i < 9; ++i) {
        prompts.push_back(token);
        support.target(target, position + i, Ids(kWidth, token), 1);
        target.run(api);
        outputs.push_back(target.active(0));
        token = target.rank(1).front();
        selected.push_back(token);
        target.commit(position + i, 1);
        if (counts.count(i + 1)) chronological.emplace(i + 1, target.snapshot());
    }
    for (int depth : {0, 1, 3, 7}) {
        target.restore(initial);
        Ids input(prompts.begin(), prompts.begin() + kWidth);
        if (depth < 7) input[depth + 1] = input[depth + 1] == 808 ? 9375 : 808;
        support.target(target, position, input, kWidth);
        target.run(api);
        const auto ranked = target.rank(kWidth);
        int accepted = 0;
        while (accepted < kWidth - 1 && input[accepted + 1] == ranked[accepted]) ++accepted;
        const int retained = accepted + 1;
        int exact_rows = 0;
        for (int i = 0; i < retained; ++i) exact_rows += target.active(i) == outputs[i];
        target.commit(position, retained);
        const auto state = chronological.find(retained);
        const bool exact_history = state != chronological.end() && target.snapshot() == state->second;
        const int pending = ranked[accepted];
        support.target(target, position + retained, Ids(kWidth, pending), 1);
        target.run(api);
        std::cout << "FORCED depth=" << depth << " accepted=" << accepted << " retained=" << retained
                  << " causal_bonus=" << (pending == selected[accepted]) << " exact_active_rows=" << exact_rows
                  << " signed_equal=" << exact_history << " next_active_equal="
                  << (target.active(0) == outputs[retained]) << '\n';
    }
}
}  // namespace

#ifndef FORGE_G5_RESIDENT_LIBRARY
int main(int argc, char** argv) {
    try {
        if (argc < 7) throw std::runtime_error("expected: seed-dir position prompt-token depth limit stop-id...");
        const int depth = std::stoi(argv[4]), limit = std::stoi(argv[5]);
        if ((depth != -2 && depth != -1 && depth != 0 && depth != 3 && depth != 7) || limit < 1)
            throw std::runtime_error("invalid resident arm");
        input_directory = "-";
        Set stop;
        for (int i = 6; i < argc; ++i) stop.insert(std::stoi(argv[i]));
        Api api;
        CALL(api.thrInitialize());
        auto* context = api.thrContextCreate();
        if (!context) throw std::runtime_error("initialize native context");
        CALL(api.thrVendorSetSystemAttributeStr(context, "edgetpu_use_tpu_tachyon", "1"));
        CALL(api.thrVendorSetSystemAttributeStr(context, "sq_container_load_method", "dmabuf"));
        Support support;
        const char* clusters = std::getenv("FORGE_ASSISTANT_CLUSTERS");
        const char* capacity_env = std::getenv("FORGE_CACHE_CAPACITY");
        const int capacity = capacity_env ? std::stoi(capacity_env) : kContext;
        if (capacity != kContext && (capacity != 4096 || depth < 0))
            throw std::runtime_error("Unsupported resident cache capacity or oracle mode");
        std::unique_ptr<ClusterHead> cluster;
        if (clusters) cluster = std::make_unique<ClusterHead>(std::stoi(clusters));
        const char* assistant_graph = std::getenv("FORGE_ASSISTANT_GRAPH");
        if (assistant_graph && cluster)
            throw std::runtime_error("choose either a custom native assistant graph or the CPU clustered head");
        Graph target("w8"), assistant(assistant_graph ? assistant_graph : cluster ? "assistant-cluster" : "assistant");
        if (const char* mode = std::getenv("FORGE_CACHE_ARENAS")) target.setup_cache(api, context, mode);
        run_group(api, context, target.plan, target.fd, 0, target.plan.nodes.size(), [&](auto* target_job) {
            target.invocation = target_job;
            assistant.share(target);
            run_group(api, context, assistant.plan, assistant.fd, 0, assistant.plan.nodes.size(),
                      [&](auto* assistant_job) {
                assistant.invocation = assistant_job;
                if (depth == -1) oracle(api, target, support, argv[1], std::stoi(argv[2]), std::stoi(argv[3]),
                                        limit, stop);
                else if (depth == -2) forced(api, target, support, argv[1], std::stoi(argv[2]), std::stoi(argv[3]));
                else generate(api, target, assistant, support, argv[1], std::stoi(argv[2]), std::stoi(argv[3]),
                              depth, limit, stop, cluster.get(), capacity);
            });
        });
        assistant.dispose(api, context);
        target.dispose(api, context);
        CALL(api.thrContextDelete(context));
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAILED " << err.what() << '\n';
        return 1;
    }
}
#endif
