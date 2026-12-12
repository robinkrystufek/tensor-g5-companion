#pragma once

// The global assistant keeps its native 4096 cache ABI. Both layouts store
// the same signed codes in the same logical absolute positions.
inline void copy_absolute_history(Graph& source, int source_capacity, Graph& dest, int dest_capacity,
                                  int first, int count, bool assistant_only) {
    if (first < 0 || count < 0 || first + count > std::min(source_capacity, dest_capacity))
        throw std::runtime_error("bad signed bucket extent");
    int ports = 0;
    for (const auto& [name, id] : source.ports) {
        if (name.rfind("kv_cache_", 0) != 0) continue;
        if (assistant_only && !(name.compare(name.size() - 3, 3, "_22") == 0 || name.compare(name.size() - 3, 3, "_23") == 0)) continue;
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
        for (size_t i = 0; i < lanes; ++i)
            std::memcpy(output.data + (i * dest_capacity + first) * row,
                        input.data + (i * source_capacity + first) * row, count * row);
        ++ports;
    }
    if (ports != (assistant_only ? 4 : 48)) throw std::runtime_error("missing signed cache owner in bucket");
}

struct ShortBucket {
    static constexpr int short_capacity = 1024, mid_capacity = 2048, full_capacity = 4096;
    Graph& short_graph;
    int compact_capacity;
    int committed;
    bool active = true;
    bool mirror;
    ShortBucket(Graph& short_graph, Graph& full, int prefilled, bool mirror, int extent = short_capacity)
        : short_graph(short_graph), compact_capacity(extent), committed(prefilled), mirror(mirror) {
        if ((extent != short_capacity && extent != mid_capacity) || prefilled < 0 || prefilled >= extent)
            throw std::runtime_error("invalid compact bucket geometry");
        short_graph.clear_history();
        copy_absolute_history(full, full_capacity, short_graph, compact_capacity, 0, committed, false);
    }
    void finish(Graph& full) {
        if (!active) return;
        copy_absolute_history(short_graph, compact_capacity, full, full_capacity, 0, committed, false);
        active = false;
    }
    Graph& select(Graph& full, int first, int pending) {
        if (first != committed) throw std::runtime_error("short bucket chronology changed");
        if (active && first + pending > compact_capacity) {
            const auto begin = Clock::now();
            finish(full);
            std::cout << "BUCKET_FALLBACK position=" << first << " pending=" << pending
                      << " copied_us=" << micros(begin) << '\n';
        }
        return active ? short_graph : full;
    }
    int capacity() const { return active ? compact_capacity : full_capacity; }
    void accepted(Graph& full, int position, int count) {
        if (active && mirror)
            copy_absolute_history(short_graph, compact_capacity, full, full_capacity, position, count, true);
        committed = position + count;
    }
};
