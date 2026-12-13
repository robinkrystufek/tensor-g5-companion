#pragma once

enum class CacheOwners { all, assistant, target_only };

// K and V retain their signed representation but use different position axes.
inline size_t copy_bucket_rows(Graph& source, int source_capacity, Graph& dest, int dest_capacity,
                               int first, int count, CacheOwners owners, bool clear_suffix = false) {
    if (first < 0 || count < 0 || first + count > std::min(source_capacity, dest_capacity))
        throw std::runtime_error("bad signed bucket extent");
    if (!count) return 0;
    int ports = 0;
    size_t bytes = 0;
    for (const auto& [name, id] : source.ports) {
        if (name.rfind("kv_cache_", 0) != 0) continue;
        const bool assistant = name.compare(name.size()-3, 3, "_22") == 0 ||
                               name.compare(name.size()-3, 3, "_23") == 0;
        if ((owners == CacheOwners::assistant && !assistant) ||
            (owners == CacheOwners::target_only && assistant)) continue;
        auto& src = source.plan.edges.at(id);
        auto& dst = dest.get(name);
        if (src.type != 9 || dst.type != 9 || src.size % source_capacity || dst.size % dest_capacity
                || src.size / source_capacity != dst.size / dest_capacity)
            throw std::runtime_error("signed bucket geometry changed");
        Mapping input(src, false), output(dst, true);
        const size_t lanes = name[9] == 'k' ? 2 : src.size / source_capacity;
        if (src.size % (source_capacity * lanes))
            throw std::runtime_error("invalid signed owner geometry");
        const size_t row = src.size / (source_capacity * lanes);
        for (size_t i = 0; i < lanes; ++i) {
            auto* out = output.data + (i * dest_capacity + first) * row;
            std::memcpy(out, input.data + (i * source_capacity + first) * row, count * row);
            if (clear_suffix)
                std::memset(out + count*row, 0, (dest_capacity-first-count)*row);
        }
        bytes += lanes * count * row;
        ++ports;
    }
    const int expected = owners == CacheOwners::all ? 48 : owners == CacheOwners::assistant ? 4 : 44;
    if (ports != expected) throw std::runtime_error("missing signed cache owner in bucket");
    return bytes;
}

struct ShortBucket {
    static constexpr int short_capacity = 1024, mid_capacity = 2048, full_capacity = 4096;
    Graph& short_graph;
    int compact_capacity;
    const int seeded;
    int committed;
    bool active = true;
    bool mirror;
    ShortBucket(Graph& short_graph, Graph& full, int prefilled, bool mirror, int extent = short_capacity)
        : short_graph(short_graph), compact_capacity(extent), seeded(prefilled), committed(prefilled), mirror(mirror) {
        if ((extent != short_capacity && extent != mid_capacity) || prefilled < 0 || prefilled >= extent)
            throw std::runtime_error("invalid compact bucket geometry");
        const char* seed_mode = std::getenv("FORGE_BUCKET_FUSED_SEED");
        const bool fused = seeded && seed_mode && std::strcmp(seed_mode, "1") == 0;
        if (!fused) short_graph.clear_history();
        copy_bucket_rows(full, full_capacity, short_graph, compact_capacity, 0, seeded, CacheOwners::all, fused);
    }
    size_t finish(Graph& full) {
        if (!active) return 0;
        // The full anchor owns the prefill prefix. Mirrored owners also have
        // every accepted decode row because the assistant reads the full view.
        const char* control = std::getenv("FORGE_BUCKET_COPY_ALL");
        const bool full_copy = control && std::strcmp(control, "1") == 0;
        const int first = full_copy ? 0 : seeded;
        const CacheOwners owners = mirror && !full_copy ? CacheOwners::target_only : CacheOwners::all;
        const size_t bytes = copy_bucket_rows(short_graph, compact_capacity, full, full_capacity,
                                              first, committed-first, owners);
        active = false;
        return bytes;
    }
    Graph& select(Graph& full, int first, int pending) {
        if (first != committed) throw std::runtime_error("short bucket chronology changed");
        if (active && first + pending > compact_capacity) {
            const auto begin = Clock::now();
            const auto bytes = finish(full);
            std::cout << "BUCKET_FALLBACK position=" << first << " pending=" << pending
                      << " copied_us=" << micros(begin) << " copied_bytes=" << bytes << '\n';
        }
        return active ? short_graph : full;
    }
    int capacity() const { return active ? compact_capacity : full_capacity; }
    void accepted(Graph& full, int position, int count) {
        if (active && mirror)
            copy_bucket_rows(short_graph, compact_capacity, full, full_capacity, position, count, CacheOwners::assistant);
        committed = position + count;
    }
};
