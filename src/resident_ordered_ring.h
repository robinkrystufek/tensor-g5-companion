#pragma once

// The compiled split-tail verifier has 576 real local columns and seven
// scratch columns for inactive W8 lanes. Global history remains absolute.
struct OrderedRing {
    static constexpr int slots = 576, window = 512, shift = slots - window;
    static constexpr int capacity = 4096, channels = 512;

    struct Owner {
        int id;
        Edge* anchor;
        size_t stripe;
        bool assistant;
    };

    Api& api;
    ThrContext* context;
    Graph& graph;
    std::vector<Owner> locals;
    int origin = 0;
    int committed = 0;
    int archived = 0;
    bool mirror = false;
    bool finished = false;
    int calls = 0, proposed = 0, accepted_proposals = 0, retained = 0;
    int rebases = 0, seam_splits = 0, tail_splits = 0;
    int64_t rebind_us = 0, archive_us = 0, mirror_us = 0;
    size_t archive_bytes = 0, mirror_bytes = 0;

    static int origin_at(int position) {
        return std::max(0, position - window + 1) / shift * shift;
    }

    OrderedRing(Api& api, ThrContext* context, Graph& graph, Graph& anchor, const std::string& cache_mode)
        : api(api), context(context), graph(graph) {
        int globals = 0, assistant_locals = 0;
        std::vector<Edge*> writers;
        for (const auto& [name, id] : graph.ports) {
            auto& edge = graph.plan.edges.at(id);
            if (name.rfind("kv_slice_", 0) == 0 || name == "activations") writers.push_back(&edge);
            if (name.rfind("kv_cache_", 0) != 0) continue;
            auto& full = anchor.get(name);
            const auto& writer = graph.get("kv_slice_" + name.substr(9));
            if (!full.buffer || full.type != 9 || edge.type != 9 || writer.type != 9 ||
                full.size % capacity || writer.size != full.size / capacity * kWidth)
                throw std::runtime_error("invalid ordered ring signed owner " + name);
            if (edge.size == full.size) {
                edge = full;
                graph.alias.insert(id);
                ++globals;
                continue;
            }
            if (edge.size != slots * channels || full.size != capacity * channels)
                throw std::runtime_error("invalid ordered ring local owner " + name);
            const size_t stripe = name.at(9) == 'k' ? channels / 2 : 1;
            const bool assistant = name == "kv_cache_k_22" || name == "kv_cache_v_22";
            assistant_locals += assistant;
            locals.push_back({id, &full, stripe, assistant});
        }
        if (locals.size() != 40 || globals != 8 || assistant_locals != 2 || writers.size() != 49 ||
            !graph.alias.count(graph.ports.at("kv_cache_k_23")) ||
            !graph.alias.count(graph.ports.at("kv_cache_v_23")))
            throw std::runtime_error("incomplete ordered ring signed ports");
        const char* local_access = std::getenv("FORGE_RING_RARE_LOCAL");
        const bool rare_local = local_access ? std::strcmp(local_access, "1") == 0 : cache_mode == "rare";
        for (const auto& owner : locals) {
            auto& edge = graph.plan.edges.at(owner.id);
            AHardwareBuffer_Desc desc{};
            desc.width = edge.size + origin_at(capacity - 1) * owner.stripe;
            desc.height = desc.layers = 1;
            desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
            edge.rare_cpu_access = rare_local;
            desc.usage = edge.cpu_usage(false) | edge.cpu_usage(true) |
                         AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
            step = "allocate ordered local edge " + std::to_string(owner.id);
            CALL(AHardwareBuffer_allocate(&desc, &edge.buffer));
            CALL(api.thrRegisterBufferWithOffset(context, kThrBufferTypeAHardwareBuffer, edge.buffer,
                                                 0, edge.size, &edge.handle));
        }
        if (cache_mode == "1" || cache_mode == "output") graph.output_arena = graph.pack(api, context, writers);
    }

    int64_t rebind(int next) {
        if (next == origin) return 0;
        const auto begin = Clock::now();
        // Graph::run waits for the invocation fence. The shifted view can
        // overlap another lane's evicted head, so rebind only between calls.
        for (const auto& owner : locals) {
            auto& edge = graph.plan.edges.at(owner.id);
            const auto id = edge_id(owner.id);
            step = "rebind ordered local edge " + id + " at origin " + std::to_string(next);
            CALL(api.thrInvocationContextDetachBuffer(graph.invocation, context, id.c_str(), edge.handle));
            CALL(api.thrUnregisterBuffer(context, edge.handle));
            edge.offset = next * owner.stripe;
            CALL(api.thrRegisterBufferWithOffset(context, kThrBufferTypeAHardwareBuffer, edge.buffer,
                                                 edge.offset, edge.size, &edge.handle));
            CALL(api.thrInvocationContextAttachBuffer(graph.invocation, context, id.c_str(), edge.handle));
        }
        origin = next;
        return micros(begin);
    }

    void start(int position, bool speculative, int reusable) {
        if (position < 1 || position >= capacity || reusable < 0 || reusable > position || !graph.invocation)
            throw std::runtime_error("invalid ordered ring seed");
        const auto begin = Clock::now();
        const int old_origin = origin, old_committed = committed;
        const int first = std::max(0, position - window + 1);
        const char* mode = std::getenv("FORGE_RING_INCREMENTAL_SEED");
        const bool incremental = mode && std::strcmp(mode, "1") == 0 && finished &&
                                 reusable == old_committed && reusable > first;
        const int copy_first = incremental ? old_committed : first;
        finished = false;
        calls = proposed = accepted_proposals = retained = rebases = seam_splits = tail_splits = 0;
        archive_us = mirror_us = archive_bytes = mirror_bytes = 0;
        rebind_us = rebind(origin_at(position));
        committed = archived = position;
        mirror = speculative;
        for (const auto& owner : locals) {
            auto& edge = graph.plan.edges.at(owner.id);
            std::optional<Mapping> src;
            if (copy_first < position) src.emplace(*owner.anchor, false);
            Mapping dst(edge, true);
            if (!incremental) std::memset(dst.data, 0, edge.size);
            for (size_t lane = 0; lane < channels / owner.stripe; ++lane) {
                auto* view = dst.data + lane * slots * owner.stripe;
                // The byte address of a live absolute position is unchanged
                // by rebind. Clear only the columns outside the new live view.
                if (incremental) {
                    std::memset(view, 0, (first - origin) * owner.stripe);
                    std::memset(view + (position - origin) * owner.stripe, 0,
                                (slots - position + origin) * owner.stripe);
                }
                if (src)
                    std::memcpy(view + (copy_first - origin) * owner.stripe,
                                src->data + (lane * capacity + copy_first) * owner.stripe,
                                (position - copy_first) * owner.stripe);
            }
        }
        std::cout << "RING_SEED position=" << position << " reusable=" << reusable
                  << " incremental=" << incremental << " previous_origin=" << old_origin << " origin=" << origin
                  << " kept_rows=" << copy_first - first << " copied_rows=" << position - copy_first
                  << " copy_bytes=" << (position - copy_first) * channels * locals.size()
                  << " clear_bytes=" << (incremental ? slots - position + first : slots) * channels * locals.size()
                  << " rebind_us=" << rebind_us << " seed_us=" << micros(begin) << '\n';
    }

    void copy_to_anchor(const Owner& owner, int first, int end) {
        if (first < origin || end < first || end > origin + slots || end > capacity)
            throw std::runtime_error("ordered ring archive exceeds local view");
        Mapping src(graph.plan.edges.at(owner.id), false), dst(*owner.anchor, true);
        for (size_t lane = 0; lane < channels / owner.stripe; ++lane)
            std::memcpy(dst.data + (lane * capacity + first) * owner.stripe,
                        src.data + (lane * slots + first - origin) * owner.stripe,
                        (end - first) * owner.stripe);
    }

    void archive_to(int end) {
        if (end <= archived) return;
        if (end > committed) throw std::runtime_error("cannot archive speculative rows");
        const auto begin = Clock::now();
        for (const auto& owner : locals) {
            if (mirror && owner.assistant) continue;
            copy_to_anchor(owner, archived, end);
            archive_bytes += (end - archived) * channels;
        }
        archived = end;
        archive_us += micros(begin);
    }

    static int available(int position) {
        const int next_origin = origin_at(position) + shift;
        const int seam = next_origin + window - 1;
        return std::min({kWidth, capacity - position, seam - position});
    }

    void note_split(int position, int requested, int legal) {
        if (requested <= legal) return;
        if (capacity - position == legal) ++tail_splits;
        else ++seam_splits;
    }

    Graph& select(int position, int width) {
        if (position != committed || width < 1 || width > available(position))
            throw std::runtime_error("invalid ordered ring target block");
        const int next = origin_at(position);
        if (next != origin) {
            if (next != origin + shift) throw std::runtime_error("ordered ring skipped a rebase");
            // Archive only rows which could be overwritten by a later view.
            // The absolute anchor already has the prefill and assistant rows.
            archive_to(next);
            rebind_us += rebind(next);
            ++rebases;
        }
        return graph;
    }

    void commit(int position, int width, int count, float* activation, CommitTiming* timing) {
        if (position != committed || width > available(position) || count < 1 || count > width)
            throw std::runtime_error("invalid ordered ring accepted prefix");
        graph.commit(position, count, capacity, kWidth, activation, timing, nullptr, {slots, origin});
        if (mirror) {
            // The dense assistant reads only owners 22 and 23, both at their
            // original absolute sizes. Owner 23 is already an aliased global.
            const auto begin = Clock::now();
            for (const auto& owner : locals) if (owner.assistant) {
                copy_to_anchor(owner, position, position + count);
                mirror_bytes += count * channels;
            }
            mirror_us += micros(begin);
        }
        committed += count;
        ++calls;
        proposed += width - 1;
        accepted_proposals += count - 1;
        retained += count;
    }

    void finish(bool retain_anchor, bool witness) {
        if (retain_anchor || witness) archive_to(committed);
        std::cout << "RING_DECODE calls=" << calls << " proposed=" << proposed
                  << " accepted=" << accepted_proposals << " retained=" << retained
                  << " rebases=" << rebases << " seam_splits=" << seam_splits << " tail_splits=" << tail_splits
                  << " rebind_ports=" << rebases * locals.size() << " rebind_us=" << rebind_us
                  << " archive_bytes=" << archive_bytes << " archive_us=" << archive_us
                  << " mirror_bytes=" << mirror_bytes << " mirror_us=" << mirror_us << '\n';
        if (!witness) {
            finished = retain_anchor;
            return;
        }
        const int first = std::max(0, committed - window + 1);
        int equal = 0;
        for (const auto& owner : locals) {
            Mapping ring(graph.plan.edges.at(owner.id), false), full(*owner.anchor, false);
            bool match = true;
            for (size_t lane = 0; lane < channels / owner.stripe && match; ++lane)
                match = !std::memcmp(ring.data + (lane * slots + first - origin) * owner.stripe,
                                     full.data + (lane * capacity + first) * owner.stripe,
                                     (committed - first) * owner.stripe);
            equal += match;
        }
        std::cout << "RING_STATE committed=" << committed << " first=" << first << " origin=" << origin
                  << " local_equal=" << equal << " global_alias=" << graph.alias.size() << '\n';
        if (equal != static_cast<int>(locals.size())) throw std::runtime_error("ordered ring differs from signed anchor");
        finished = retain_anchor;
    }
};
