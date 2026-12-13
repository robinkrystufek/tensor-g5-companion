// Resident signed local histories for the four-cut, scheduled P128 program.
// Global inputs alias the absolute anchor. Local writers are mirrored to that
// anchor for decode, signed evidence, branches and retained-prefix replay.
struct P128Cache {
    static constexpr int slots = 640;
    struct Owner { int id; Edge* anchor; size_t stripe; };
    Api& api;
    ThrContext* context;
    Graph& graph;
    Graph& anchor;
    std::vector<Owner> locals;
    int origin = 0;

    P128Cache(Api& api, ThrContext* context, Graph& graph, Graph& anchor)
        : api(api), context(context), graph(graph), anchor(anchor) {
        int globals = 0;
        for (const auto& [name, id] : graph.ports) {
            if (name.rfind("kv_cache_", 0) != 0) continue;
            auto& edge = graph.plan.edges.at(id);
            auto& full = anchor.get(name);
            if (!full.buffer || edge.type != 9 || full.type != 9)
                throw std::runtime_error("invalid P128 signed input " + name);
            if (edge.size == full.size) {
                edge = full;
                graph.alias.insert(id);
                ++globals;
                continue;
            }
            if (edge.size != 512 * slots || full.size != 512 * kCapacity)
                throw std::runtime_error("invalid P128 local geometry " + name);
            const size_t stripe = name[9] == 'k' ? 256 : 1;
            AHardwareBuffer_Desc desc{};
            desc.width = edge.size + OrderedRing::origin_at(kCapacity - 1) * stripe;
            desc.height = desc.layers = 1;
            desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
            desc.usage = edge.cpu_usage(false) | edge.cpu_usage(true) | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
            CALL(AHardwareBuffer_allocate(&desc, &edge.buffer));
            CALL(api.thrRegisterBufferWithOffset(context, kThrBufferTypeAHardwareBuffer,
                                                 edge.buffer, 0, edge.size, &edge.handle));
            locals.push_back({id, &full, stripe});
        }
        if (locals.size() != 40 || globals != 6 || graph.get("mask_local").size != 128 * slots * sizeof(float))
            throw std::runtime_error("incomplete P128 prefill input closure");
    }

    void rebind(int position) {
        const int next = OrderedRing::origin_at(position);
        if (origin == next) return;
        for (const auto& owner : locals)
            graph.rebind_view(api, context, owner.id, next * owner.stripe);
        origin = next;
    }

    // Decode, a cancelled request or eviction can change the absolute prefix
    // between prefill calls. Reconstruct its visible suffix once per entry.
    void seed(int position) {
        rebind(position);
        const int first = std::max(0, position - 511);
        for (const auto& owner : locals) {
            auto& edge = graph.plan.edges.at(owner.id);
            std::optional<Mapping> src;
            if (position > first) src.emplace(*owner.anchor, false);
            Mapping dst(edge, true);
            std::memset(dst.data, 0, edge.size);
            if (!src) continue;
            for (size_t lane = 0; lane < 512 / owner.stripe; ++lane)
                std::memcpy(dst.data + (lane * slots + first - origin) * owner.stripe,
                            src->data + (lane * kCapacity + first) * owner.stripe,
                            (position - first) * owner.stripe);
        }
    }
};
