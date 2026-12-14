// Text-only Tensor G5 executor. All native programs and CPU assets are
// addressed inside the same immutable LiteRT-LM file.
#define FORGE_G5_RESIDENT_LIBRARY
#include "resident_w8.cc"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "flatbuffers/flexbuffers.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <limits>
#include "request.h"
#include "prompt_prefix.h"
#include <sstream>
#include <csignal>
#include <numeric>
#include <type_traits>
#include "runtime/components/prompt_template.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "sentencepiece_processor.h"

namespace {
constexpr int kCapacity = 4096;
struct Section {
    const uint8_t* bytes;
    size_t size, offset;
    const tflite::Model* model() const { return tflite::GetModel(bytes); }
};

struct Package {
    int fd;
    uint8_t* data;
    size_t size;
    std::map<std::string, Section> parts;
    explicit Package(const char* path) : fd(open(path, O_RDONLY | O_CLOEXEC)) {
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || st.st_size < 16384) throw std::runtime_error("open model package");
        size = st.st_size;
        data = static_cast<uint8_t*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        if (data == MAP_FAILED || memcmp(data, "LITERTLM", 8)) throw std::runtime_error("invalid model package");
        uint64_t end;
        memcpy(&end, data+24, sizeof(end));
        if (end <= 32 || end > 16384) throw std::runtime_error("invalid LiteRT-LM header size");
        flatbuffers::Verifier verifier(data+32, end-32);
        if (!litert::lm::schema::VerifyLiteRTLMMetaDataBuffer(verifier)) throw std::runtime_error("invalid section table");
        auto* header = litert::lm::schema::GetLiteRTLMMetaData(data+32);
        for (auto* item : *header->section_metadata()->objects()) {
            size_t a = item->begin_offset(), b = item->end_offset();
            if (a < end || a >= b || b > size || a % 16384) throw std::runtime_error("invalid package extent");
            end = b;
            const auto type = item->data_type();
            if (type == litert::lm::schema::AnySectionDataType_SP_Tokenizer ||
                type == litert::lm::schema::AnySectionDataType_LlmMetadataProto) {
                const char* key = type == litert::lm::schema::AnySectionDataType_SP_Tokenizer ? "sp" : "metadata";
                if (!parts.emplace(key, Section{data+a,b-a,a}).second) throw std::runtime_error("duplicate text section");
            }
            if (!item->items()) continue;
            for (auto* key : *item->items()) if (key->key()->str() == "model_type") {
                auto* name = key->value_as_StringValue();
                if (!name || !parts.emplace(name->value()->str(), Section{data+a,b-a,a}).second)
                    throw std::runtime_error("invalid model role");
            }
        }
    }
    const Section& get(const char* role) const { return parts.at(std::string("tf_lite_")+role); }
    ~Package() { munmap(data,size); close(fd); }
};

Graph native(const Package& package, const char* role, const char* sig_name) {
    auto& section = package.get(role);
    auto* model = section.model();
    const tflite::SignatureDef* sig = nullptr;
    for (auto* s : *model->signature_defs())
        if (s->signature_key()->str() == sig_name || (!*sig_name && model->signature_defs()->size() == 1)) sig = s;
    if (!sig) throw std::runtime_error(std::string("missing native signature ")+sig_name);
    auto* sub = model->subgraphs()->Get(sig->subgraph_index());
    Plan plan;
    std::map<std::string,int> ports;
    auto named = [&](const auto* names, Ids& ids) {
        for (auto* binding : *names) {
            if (!ports.emplace(binding->name()->str(),binding->tensor_index()).second)
                throw std::runtime_error("repeated native port");
            ids.push_back(binding->tensor_index());
        }
    };
    named(sig->inputs(),plan.in);
    named(sig->outputs(),plan.out);
    for (size_t i=0; i<sub->tensors()->size(); ++i) {
        auto* t = sub->tensors()->Get(i);
        size_t bytes = t->type()==tflite::TensorType_INT8 ? 1 : 4;
        if (t->type()!=tflite::TensorType_INT8 && t->type()!=tflite::TensorType_FLOAT32 &&
                t->type()!=tflite::TensorType_INT32) throw std::runtime_error("unsupported native edge type");
        for (int dim : *t->shape()) {
            if (dim<=0 || bytes>std::numeric_limits<uint32_t>::max()/dim) throw std::runtime_error("invalid edge size");
            bytes*=dim;
        }
        plan.edges.emplace(i,Edge{static_cast<int>(t->type()),bytes});
    }
    for (auto* op : *sub->operators()) {
        auto* code = model->operator_codes()->Get(op->opcode_index());
        if (!code->custom_code() || code->custom_code()->str()!="DISPATCH_OP") throw std::runtime_error("unexpected CPU target op");
        auto* raw=op->custom_options();
        auto d=flexbuffers::GetRoot(raw->data(),raw->size()).AsMap();
        auto offset=d["bytecode_offset"].AsUInt64(), bytes=d["bytecode_size"].AsUInt64();
        if (!bytes || offset>section.size || bytes>section.size-offset) throw std::runtime_error("native span exceeds section");
        plan.nodes.push_back({section.offset+offset,bytes,d["name"].AsString().str(),
                              Ids(op->inputs()->begin(),op->inputs()->end()),Ids(op->outputs()->begin(),op->outputs()->end())});
    }
    return Graph(std::move(plan),std::move(ports),package.fd);
}

// The pinned INT2 tables already contain two's-complement codes and one
// scale per token per slab. Both original FP32 multiplies remain in order.
struct Lookup {
    struct Slab {const uint8_t* codes; const float* scales;};
    std::vector<Slab> slabs;
    int width;
    float multiplier=0;
    Lookup(const Section& section,int n,int row_width) : width(row_width) {
        auto* m=section.model();
        auto* graph=m->subgraphs()->Get(0);
        for (auto* op : *graph->operators()) {
            auto code=m->operator_codes()->Get(op->opcode_index())->builtin_code();
            if (code==tflite::BuiltinOperator_EMBEDDING_LOOKUP) {
                auto* t=graph->tensors()->Get(op->inputs()->Get(1));
                auto* b=m->buffers()->Get(t->buffer());
                if (int(t->type())!=19 || t->shape()->size()!=2 || t->shape()->Get(0)!=kVocab ||
                    t->shape()->Get(1)!=width || b->size()!=uint64_t(kVocab)*width/4 ||
                    b->offset()>section.size || b->size()>section.size-b->offset() ||
                    !t->quantization() || t->quantization()->scale()->size()!=kVocab)
                    throw std::runtime_error("unexpected packed INT2 table");
                slabs.push_back({section.bytes+b->offset(),t->quantization()->scale()->data()});
            } else if (code==tflite::BuiltinOperator_MUL) {
                for (int i : *op->inputs()) {
                    auto* t=graph->tensors()->Get(i);
                    auto* b=m->buffers()->Get(t->buffer());
                    if (t->type()==tflite::TensorType_FLOAT32 && b->data() && b->data()->size()==4)
                        memcpy(&multiplier,b->data()->data(),4);
                }
            }
        }
        if (int(slabs.size())!=n || !std::isfinite(multiplier) || multiplier<=0) throw std::runtime_error("missing table parameters");
    }
    void fill(const Ids& ids,float* dest) const {
        constexpr int code[] = {0,1,-2,-1};
        size_t row = slabs.size()*width;
        for (size_t i=0;i<ids.size();++i) {
            int id=ids[i];
            if (id<0 || id>=kVocab) throw std::runtime_error("out-of-range lookup ID");
            auto* out=dest+i*row;
            if (i && id==ids[i-1]) {memcpy(out,out-row,row*sizeof(float)); continue;}
            for (auto& slab:slabs) {
                auto* src=slab.codes+static_cast<size_t>(id)*width/4;
                float values[4];
                for (int j=0;j<4;++j) values[j]=(code[j]*slab.scales[id])*multiplier;
                for (int j=0;j<width/4;++j) {
                    uint8_t x=src[j];
                    *out++=values[x&3]; *out++=values[(x>>2)&3]; *out++=values[(x>>4)&3]; *out++=values[x>>6];
                }
            }
        }
    }
};

#include "p128_cache.h"

struct Features {
    Lookup embed,ple;
    CpuModel aux,mtp;
    explicit Features(const Package& pkg)
        :embed(pkg.get("embedder"),1,kHidden),ple(pkg.get("per_layer_embedder"),42,256),
         aux("aux",pkg.get("aux").bytes,pkg.get("aux").size),
         mtp("mtp_aux",pkg.get("mtp_aux").bytes,pkg.get("mtp_aux").size) {}
    // One unpublished host block, populated while the previous P128 call is in flight.
    struct PreparedTables { std::vector<float> embeddings, per_layer; };
    void prepare_tables(const Ids& ids, PreparedTables& staged) {
        staged.embeddings.resize(ids.size()*embed.width*embed.slabs.size());
        staged.per_layer.resize(ids.size()*ple.width*ple.slabs.size());
        embed.fill(ids, staged.embeddings.data());
        ple.fill(ids, staged.per_layer.data());
    }
    void tables(Graph& graph,const char* port,const Lookup& lookup,const Ids& ids) {
        auto& edge=graph.get(port);
        if (edge.size!=ids.size()*lookup.width*lookup.slabs.size()*sizeof(float)) throw std::runtime_error("feature shape");
        Mapping dest(edge,true);
        lookup.fill(ids,reinterpret_cast<float*>(dest.data));
    }
    void target(Graph& graph,int pos,const Ids& ids,int valid,int capacity=kCapacity,
                const PreparedTables* staged=nullptr, int previous_mask_pos=-1) {
        const int width=static_cast<int>(ids.size());
        if ((width!=8 && width!=128) || pos<0 || valid<=0 || valid>width || pos>capacity-valid)
            throw std::runtime_error("invalid target request");
        if (staged) {
            for (const auto& [port, values] : {std::pair{"embeddings", &staged->embeddings},
                                               std::pair{"per_layer_embeddings", &staged->per_layer}}) {
                const size_t bytes = values->size()*sizeof(float);
                if (bytes != graph.get(port).size) throw std::runtime_error("wrong staged table size");
                graph.write(port, values->data(), bytes);
            }
        } else {
            tables(graph,"embeddings",embed,ids);
            tables(graph,"per_layer_embeddings",ple,ids);
        }
        const int group=width==128 ? 128:4;
        std::vector<int> positions(group);
        for (int i=0;i<width;i+=group) {
            for (int j=0;j<group;++j) positions[j]=std::min(capacity-1,pos+i+j);
            auto* rope=aux.run(width==128 ? "prefill_rope_128":"verify_rope",
                               {{"input_pos",{positions.data(),positions.size()*sizeof(int)}}});
            for (auto key:{"pos_emb_cos","pos_emb_sin","pos_emb_local_cos","pos_emb_local_sin"}) {
                auto* tensor=output(rope,key);
                auto bytes=TfLiteTensorByteSize(tensor);
                if (bytes*(width/group)!=graph.get(key).size) throw std::runtime_error("wrong RoPE shape");
                graph.write(key,TfLiteTensorData(tensor),bytes,(i/group)*bytes);
            }
        }
        const bool ring = graph.ports.count("cache_local_position_k") != 0;
        const int origin = ring ? OrderedRing::origin_at(pos) : 0;
        const int local_slots = width == 128 ? P128Cache::slots : OrderedRing::slots;
        const int block_limit = width == 128 ? width - pos % width : OrderedRing::available(pos);
        if (ring && (capacity != OrderedRing::capacity || valid > block_limit || pos - origin + valid > local_slots))
            throw std::runtime_error("invalid ordered local target request");
        for (bool local:{true,false}) {
            const int base = local ? origin : 0;
            const int extent = local && ring ? local_slots : capacity;
            auto& edge=graph.get(local?"mask_local":"mask_global");
            if(edge.size!=size_t(width)*extent*sizeof(float)) throw std::runtime_error("wrong mask shape");
            Mapping dest(edge,true);
            float* mask=reinterpret_cast<float*>(dest.data);
            for(int i=0;i<width;++i,mask+=extent) {
                const int absolute_last=pos+std::min(i,valid-1);
                const int last=absolute_last-base;
                const int first=local?std::max(0,absolute_last-511)-base:0;
                // Consecutive absolute P128 blocks move both visible endpoints
                // forward. Each row retains its old values outside the two deltas.
                if (previous_mask_pos >= 0 && (!ring || !local) && width == 128) {
                    const int old_last = previous_mask_pos + std::min(i, pos - previous_mask_pos - 1);
                    const int old_first = local ? std::max(0, old_last - 511) : 0;
                    std::fill(mask + old_first, mask + std::min(first, old_last + 1), kMasked);
                    std::fill(mask + std::max(first, old_last + 1), mask + last + 1, 0.f);
                    continue;
                }
                std::fill(mask,mask+first,kMasked);
                std::fill(mask+first,mask+last+1,0.f);
                std::fill(mask+last+1,mask+extent,kMasked);
            }
        }
        const int key[]{0,0,pos,0}, value[]{0,0,0,pos};
        graph.write("cache_position_k",key,sizeof(key));
        graph.write("cache_position_v",value,sizeof(value));
        if (ring) {
            const int slot = pos - origin;
            const int local_key[]{0,0,slot,0}, local_value[]{0,0,0,slot};
            graph.write("cache_local_position_k",local_key,sizeof(local_key));
            graph.write("cache_local_position_v",local_value,sizeof(local_value));
        }
    }
    void assistant_aux(Graph& graph,int pos,int capacity) {
        for (auto signature : {std::string("rope"),"mask_cache_"+std::to_string(capacity)}) {
            auto* r=mtp.run(signature,{{signature=="rope"?"input_pos":"time_step",{&pos,sizeof(pos)}}});
            for(size_t i=0;i<TfLiteSignatureRunnerGetOutputCount(r);++i) {
                auto* name=TfLiteSignatureRunnerGetOutputName(r,i);
                auto* t=output(r,name);
                if (TfLiteTensorByteSize(t)!=graph.get(name).size) throw std::runtime_error("assistant feature shape");
                graph.write(name,TfLiteTensorData(t),TfLiteTensorByteSize(t));
            }
        }
    }
    void assistant_embed(Graph& graph,int token,const std::vector<float>& hidden) {
        auto& edge=graph.get("activations");
        if(edge.size!=2*kHidden*sizeof(float) || hidden.size()!=kHidden) throw std::runtime_error("assistant hidden shape");
        Mapping dest(edge,true);
        embed.fill(Ids{token},reinterpret_cast<float*>(dest.data));
        memcpy(dest.data+kHidden*sizeof(float),hidden.data(),kHidden*sizeof(float));
    }
};

void add_write_only(Graph& prefill,Graph& target) {
    for (auto* name:{"kv_cache_k_23","kv_cache_v_23"}) {
        if (prefill.ports.count(name)) continue;
        int id=prefill.plan.edges.rbegin()->first+1;
        prefill.plan.edges.emplace(id,target.get(name));
        prefill.ports.emplace(name,id);
        prefill.alias.insert(id);
    }
}

int64_t proc_kib(const char* path, const std::string& field) {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        std::string key, unit;
        int64_t amount;
        if (row >> key >> amount >> unit && key == field && unit == "kB") return amount;
    }
    return -1;
}

size_t hardware_buffer_bytes(const std::vector<Graph*>& graphs) {
    std::set<AHardwareBuffer*> seen;
    size_t bytes = 0;
    for (Graph* graph : graphs) {
        if (!graph) continue;
        for (const auto& entry : graph->plan.edges) {
            auto* buffer = entry.second.buffer;
            if (!buffer || !seen.insert(buffer).second) continue;
            AHardwareBuffer_Desc desc{};
            AHardwareBuffer_describe(buffer, &desc);
            if (desc.format != AHARDWAREBUFFER_FORMAT_BLOB || desc.height != 1 || desc.layers != 1)
                throw std::runtime_error("Unexpected hardware buffer allocation geometry");
            bytes += desc.width;
        }
    }
    return bytes;
}

struct Request : RequestOptions {
    Ids ids;
    int previous_committed = 0;
    bool prepared_prefix = false;
    std::optional<forge_g5::SamplingRequest> sampling;
};

// Keep the leading causal prefix in the absolute prefill anchor. Discarded
// rows must also disappear from masked slots and from endpoint witnesses.
void clear_discarded_rows(Graph& graph, int keep, int old_end) {
    if (keep < 0 || old_end <= keep || old_end > kCapacity)
        throw std::runtime_error("invalid discarded KV range");
    for (const auto& [name,id] : graph.ports) {
        if (name.rfind("kv_cache_",0) != 0) continue;
        auto& edge = graph.plan.edges.at(id);
        const size_t channels = edge.size / kCapacity;
        const size_t lanes = name[9] == 'k' ? 2 : channels;
        if (edge.type != 9 || !lanes || !channels || channels*kCapacity != edge.size || channels%lanes)
            throw std::runtime_error("unexpected absolute KV geometry");
        const size_t stripe = channels / lanes;
        Mapping map(edge,true);
        for (size_t lane = 0; lane < lanes; ++lane)
            std::memset(map.data+(lane*kCapacity+keep)*stripe,0,(old_end-keep)*stripe);
    }
}

#include "global_cache_probe.inc"

int64_t prefill_prompt(Api& api, Graph& pre, Graph& decode, Features& features,
                       const Request& req, int prefilled, int end, GenerationObserver* observer,
                       P128Cache* compact_prefill = nullptr) {
    const auto start=Clock::now();
    if (prefilled < 0 || prefilled > end || end > static_cast<int>(req.ids.size()) || end > kCapacity)
        throw std::runtime_error("invalid prefilled prompt length");
    if (prefilled == 0) decode.clear_history();
    else if (req.previous_committed > prefilled) clear_discarded_rows(decode, prefilled, req.previous_committed);
    int64_t aux=0,native_wait=0,commit=0;
    const int width = req.prefill_width;
    Graph& prefill = width == 8 ? decode : pre;
    const char* ahead = std::getenv("FORGE_PREFILL_LOOKAHEAD");
    const bool lookahead = width == 128 && ahead && std::strcmp(ahead, "1") == 0;
    const char* delta_env = std::getenv("FORGE_PREFILL_DELTA_MASK");
    const bool delta_mask = width == 128 && (!delta_env || std::strcmp(delta_env, "0") != 0);
    int previous_mask_pos = -1;
    Features::PreparedTables staged;
    int staged_at = -1, staged_blocks = 0;
    int64_t overlap_us = 0;
    auto block_ids = [&](int pos, int valid) {
        Ids ids(req.ids.begin()+pos,req.ids.begin()+pos+valid);
        ids.resize(width,ids.back());
        return ids;
    };
    if (width != 128) compact_prefill = nullptr;
    if (compact_prefill && prefilled < end) compact_prefill->seed(prefilled);
    for (int pos = prefilled; pos < end;) {
        if (observer) observer->checkpoint();
        int valid=std::min(width-pos%width,end-pos);
        auto ids=block_ids(pos,valid);
        auto a=Clock::now();
        if (compact_prefill) compact_prefill->rebind(pos);
        features.target(prefill,pos,ids,valid,kCapacity,staged_at == pos ? &staged : nullptr, previous_mask_pos);
        aux+=micros(a);
        const int next = pos+valid;
        if (lookahead && next < end) {
            // Every non-final chunk ends on an original P128 boundary. Neither
            // these host vectors nor the read-only model tables are graph edges.
            const auto next_ids=block_ids(next,std::min(width,end-next));
            const auto invoke=Clock::now();
            CALL(api.thrInvocationContextPrepareForInvoke(prefill.invocation,false));
            CALL(api.thrInvocationContextInvokeOnce(prefill.invocation));
            const auto staging=Clock::now();
            try {
                features.prepare_tables(next_ids, staged);
            } catch (...) {
                CALL(api.thrInvocationContextWait(prefill.invocation));
                throw;
            }
            overlap_us+=micros(staging);
            CALL(api.thrInvocationContextWait(prefill.invocation));
            native_wait+=micros(invoke);
            staged_at=next;
            ++staged_blocks;
        } else {
            native_wait+=prefill.run(api);
        }
        auto b=Clock::now();
        if (compact_prefill)
            prefill.commit(pos, valid, kCapacity, width, nullptr, nullptr, nullptr,
                           {P128Cache::slots, compact_prefill->origin}, &decode);
        else prefill.commit(pos,valid,kCapacity,width);
        commit+=micros(b);
        if (delta_mask) previous_mask_pos = pos;
        pos+=valid;
    }
    auto prepared=micros(start);
    std::cout<<"PREFILL label="<<req.label<<" rows="<<end<<" width="<<width<<" reused_rows="<<prefilled
             <<" local_slots="<<(compact_prefill ? P128Cache::slots : kCapacity)<<" native_us="<<native_wait
             <<" staged_blocks="<<staged_blocks<<" staged_us="<<overlap_us
             <<" aux_us="<<aux<<" commit_us="<<commit<<" total_us="<<prepared<<'\n';
    return prepared;
}

GenerationEnd request(Api& api,Graph& pre,Graph& decode,Graph& assistant,Features& features,Request& req,
                      Graph* short_graph, GenerationObserver* observer = nullptr, Graph* mid_graph = nullptr,
                      int prefilled = 0, bool retain_history = false, OrderedRing* ring = nullptr,
                      P128Cache* compact_prefill = nullptr) {
    if (req.use_ring && !ring) throw std::invalid_argument("ordered ring sidecar is unavailable");
    if (!decode.invocation && (!req.use_ring || req.prefill_width != 128))
        throw std::invalid_argument("ring-only resident requires the ring route with P128 prefill");
    int end=static_cast<int>(req.ids.size())-1;
    const auto prepared = prefill_prompt(api, pre, decode, features, req, prefilled, end, observer, compact_prefill);
    if (!observer && !req.use_ring && std::getenv("FORGE_PROBE_GLOBAL_UINT4")) {
        global_probe(api, decode, features, end, req.ids.back());
        return {end, req.ids.back()};
    }
    if(req.evidence!="-") {
        decode.dump(req.evidence+"/seed");
        setenv("FORGE_STATE_DIR",(req.evidence+"/end").c_str(),1);
    } else unsetenv("FORGE_STATE_DIR");
    auto decode_begin=Clock::now();
    std::optional<ShortBucket> bucket;
    const bool use_short = short_graph && end < ShortBucket::short_capacity;
    auto* compact = use_short ? short_graph : mid_graph;
    const int compact_capacity = use_short ? ShortBucket::short_capacity : ShortBucket::mid_capacity;
    OrderedRing* active_ring = req.use_ring ? ring : nullptr;
    if (active_ring) {
        const int reusable = retain_history && !req.prepared_prefix && req.previous_committed == 0
            ? prefilled : 0;
        active_ring->start(end, req.depth > 0, reusable);
        std::cout << "ROUTE label=" << req.label << " route=ring capacity=" << kCapacity
                  << " local_slots=" << OrderedRing::slots << " origin=" << active_ring->origin
                  << " setup_us=" << micros(decode_begin) << '\n';
    } else if (compact && req.use_short && end < compact_capacity) {
        bucket.emplace(*compact, decode, end, req.depth > 0, compact_capacity);
        std::cout << "ROUTE label=" << req.label << " route=bucket capacity=" << compact_capacity
                  << " setup_us=" << micros(decode_begin) << '\n';
    } else {
        std::cout << "ROUTE label=" << req.label << " route=full capacity=" << kCapacity << " setup_us=0\n";
    }
    // Select the decode loop once. The greedy instantiation can discard all
    // stochastic state and branching when compiled.
    const auto decode_request = [&](auto sampled) {
        return generate<decltype(sampled)::value>(
            api, decode, assistant, features, "", end, req.ids.back(), req.depth, req.limit,
            {1,50,106}, nullptr, kCapacity, true, bucket ? &*bucket : nullptr, observer,
            retain_history, active_ring, &req.ids, sampled ? &*req.sampling : nullptr);
    };
    const auto generated = req.sampling && !req.sampling->target.deterministic()
        ? decode_request(std::true_type{}) : decode_request(std::false_type{});
    auto decoded=micros(decode_begin);
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    std::cout<<"SESSION label="<<req.label<<" depth="<<req.depth<<" process_peak_rss_kib="<<usage.ru_maxrss
             <<" prefill_us="<<prepared<<" decode_with_evidence_us="<<decoded
             <<" available_after_kib="<<proc_kib("/proc/meminfo", "MemAvailable:")
             <<" process_pss_kib="<<proc_kib("/proc/self/smaps_rollup", "Pss:")<<std::endl;
    return generated;
}
}

#include "chat.inc"

#ifdef FORGE_G5_SCORE_WITNESS
namespace {
struct ScoreWitness final : GenerationObserver {
    const std::string& label;
    explicit ScoreWitness(const std::string& label) : label(label) {
        if (label.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
            != std::string::npos)
            throw std::runtime_error("invalid score witness label");
    }
    void checkpoint() override {}
    void generated(const Ids&) override {}
    void initial_logits(Graph& graph) override {
        save_row(graph, "activations", kHidden);
        save_row(graph, "logits", kVocab);
    }
    void save_row(Graph& graph, const std::string& name, size_t count) {
        std::vector<float> row(count);
        graph.read(name, row.data(), row.size() * sizeof(float));
        std::ofstream stream(label + "." + name + ".f32", std::ios::binary);
        if (!stream.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float)))
            throw std::runtime_error("cannot write score witness");
    }
};
}
#endif

#ifndef FORGE_G5_SESSION_LIBRARY
int main(int argc,char** argv) {
    try {
        if(argc!=3) throw std::runtime_error("usage: gemma-g5 MODEL.litertlm --interactive|--chat|REQUESTS.tsv");
        const bool interactive = std::string(argv[2]) == "--interactive";
        const bool chat = interactive || std::string(argv[2]) == "--chat";
        std::ostream replies(std::cout.rdbuf());
        if (chat) {
            std::cout.rdbuf(std::cerr.rdbuf());
            setenv("FORGE_GREEDY_VECTOR","1",0);
            setenv("FORGE_G5_PERFORMANCE_MODE","5",0);
        }
        std::ifstream input;
        if (!chat) input.open(argv[2]);
        std::vector<Request> requests;
        for (std::string line; std::getline(input, line);) {
            Request req;
            if (!parse_request(line, req)) continue;
            std::ifstream prompt(req.prompt_file);
            for (int id; prompt >> id;) {
                if (id < 0 || id >= kVocab) throw std::runtime_error("bad prompt token");
                req.ids.push_back(id);
            }
            if (!prompt.eof() || req.ids.size() < 2 || req.ids.size() > kCapacity)
                throw std::runtime_error("invalid text prompt");
            requests.push_back(std::move(req));
        }
        if(!chat && (!input.eof() || requests.empty())) throw std::runtime_error("invalid request file");
        input_directory="-";
        auto start=Clock::now();
        const auto available_before = proc_kib("/proc/meminfo", "MemAvailable:");
        Package package(argv[1]);
        Features features(package);
        const bool packaged_ring = package.parts.count("tf_lite_ordered_ring") != 0;
        const char* ring_mode = std::getenv("FORGE_RING_W8_ONLY");
        const bool ring_only = packaged_ring || (ring_mode && std::string(ring_mode) == "1");
        Graph target=native(package,"prefill_decode",packaged_ring ? "ring_absolute_anchor_4096" : "verify_cache_4096");
        const char* prefill_sidecar = std::getenv("FORGE_P128_GRAPH");
        Graph pre = prefill_sidecar && *prefill_sidecar ? Graph(prefill_sidecar) :
                    native(package,"prefill_decode","prefill_128_cache_4096");
        const bool use_compact_prefill = pre.ports.count("cache_local_position_k") != 0;
        Graph assistant=native(package,"mtp_drafter","");
        std::unique_ptr<Graph> ring_graph;
        if (const char* sidecar = std::getenv("FORGE_RING_W8_GRAPH"); sidecar && *sidecar) {
            if (packaged_ring) throw std::runtime_error("ordered ring package already contains the native verifier");
            ring_graph = std::make_unique<Graph>(sidecar);
        } else if (packaged_ring) {
            ring_graph.reset(new Graph(native(package,"ordered_ring","verify_ring_cache_4096")));
        }
        if (ring_graph) {
            const size_t assistant_histories = std::count_if(assistant.ports.begin(), assistant.ports.end(),
                [](const auto& port) { return port.first.rfind("kv_cache_", 0) == 0; });
            if (assistant_histories != 4 || !assistant.ports.count("logits") ||
                !assistant.ports.count("kv_cache_k_22") || !assistant.ports.count("kv_cache_v_22") ||
                !assistant.ports.count("kv_cache_k_23") || !assistant.ports.count("kv_cache_v_23"))
                throw std::runtime_error("ordered ring requires the original dense assistant");
        }
        if (ring_only && !ring_graph) throw std::runtime_error("ring-only resident requires FORGE_RING_W8_GRAPH");
        std::unique_ptr<Graph> short_graph;
        const char* sidecar = std::getenv("FORGE_SHORT_W8_GRAPH");
        bool packaged_short = false;
        for (auto* signature : *package.get("prefill_decode").model()->signature_defs())
            if (signature->signature_key()->str() == "verify_cache_1024") packaged_short = true;
        std::unique_ptr<Graph> mid_graph;
        if (!ring_only) {
            if ((!sidecar && packaged_short) || (sidecar && std::string(sidecar) == "package"))
                short_graph.reset(new Graph(native(package, "prefill_decode", "verify_cache_1024")));
            else if (sidecar && std::string(sidecar) != "off")
                short_graph = std::make_unique<Graph>(sidecar);
            if (const auto* enabled = std::getenv("FORGE_W8_2048"); enabled && std::string(enabled) == "1")
                mid_graph.reset(new Graph(native(package, "prefill_decode", "verify_cache_2048")));
        }
        Api api;
        CALL(api.thrInitialize());
        auto* ctx=api.thrContextCreate();
        if(!ctx) throw std::runtime_error("initialize Tensor context");
        CALL(api.thrVendorSetSystemAttributeStr(ctx,"edgetpu_use_tpu_tachyon","1"));
        CALL(api.thrVendorSetSystemAttributeStr(ctx,"sq_container_load_method","dmabuf"));
        const char* override_mode = std::getenv("FORGE_CACHE_ARENAS");
        const std::string cache_mode = override_mode ? override_mode : "rare";
        if (cache_mode != "off") {
            target.setup_cache(api, ctx, cache_mode, ring_only);
            if (short_graph) short_graph->setup_cache(api, ctx, cache_mode);
            if (mid_graph) mid_graph->setup_cache(api, ctx, cache_mode);
        }
        ProgramPool pool{api,ctx};
        auto run_with_anchor = [&] {
            std::optional<P128Cache> local_prefill;
            if (use_compact_prefill) local_prefill.emplace(api, ctx, pre, target);
            else pre.share(target);
            auto* p128 = local_prefill ? &*local_prefill : nullptr;
            run_group(api,ctx,pre.plan,pre.fd,0,pre.plan.nodes.size(),[&](auto* pre_job){
                pre.invocation=pre_job;
                add_write_only(pre,target);
                assistant.share(target);
                run_group(api,ctx,assistant.plan,assistant.fd,0,assistant.plan.nodes.size(),[&](auto* draft_job){
                    assistant.invocation=draft_job;
                    std::optional<OrderedRing> ring;
                    auto run_requests = [&](Graph* compact) {
                        std::cout<<"READY load_us="<<micros(start)<<" shared_histories=48"
                                 <<" cache_mode="<<cache_mode<<" unique_native_containers="<<pool.loaded.size()<<" reused_container_calls="<<pool.hits
                                 <<" reused_container_span_bytes="<<pool.reused_bytes
                                 <<" application_ahb_bytes="<<hardware_buffer_bytes({&target,&pre,&assistant,compact,mid_graph.get(),ring_graph.get()})
                                 <<" ring_available="<<bool(ring)<<" absolute_w8_loaded="<<!ring_only
                                 <<" available_before_kib="<<available_before
                                 <<" available_loaded_kib="<<proc_kib("/proc/meminfo", "MemAvailable:")
                                 <<" process_pss_kib="<<proc_kib("/proc/self/smaps_rollup", "Pss:")<<std::endl;
                        if (chat) chat_loop(package, replies, interactive, [&](Request& r, GenerationObserver& observer,
                                                                                int prefilled, bool retain_history) {
                            r.use_ring = ring.has_value();
                            return request(api,pre,target,assistant,features,r,compact,&observer,mid_graph.get(),
                                           prefilled,retain_history,ring ? &*ring : nullptr,p128);
                        }, [&](const Request& r, GenerationObserver& observer, int prefilled) {
                            prefill_prompt(api, pre, target, features, r, prefilled,
                                           static_cast<int>(r.ids.size()), &observer, p128);
                        });
                        else for (auto& r : requests) {
                            GenerationObserver* observer = nullptr;
#ifdef FORGE_G5_SCORE_WITNESS
                            ScoreWitness witness(r.label);
                            observer = &witness;
#endif
                            request(api,pre,target,assistant,features,r,compact,observer,mid_graph.get(),
                                    0,false,ring ? &*ring : nullptr,p128);
                        }
                    };
                    auto with_mid = [&](Graph* compact) {
                        if (!mid_graph) {
                            run_requests(compact);
                            return;
                        }
                        run_group(api,ctx,mid_graph->plan,mid_graph->fd,0,mid_graph->plan.nodes.size(),
                                  [&](auto* mid_job) {
                            mid_graph->invocation = mid_job;
                            run_requests(compact);
                        }, &pool);
                    };
                    auto with_short = [&] {
                        if (short_graph)
                            run_group(api,ctx,short_graph->plan,short_graph->fd,0,short_graph->plan.nodes.size(),
                                      [&](auto* short_job) {
                                short_graph->invocation = short_job;
                                with_mid(short_graph.get());
                            }, &pool);
                        else with_mid(nullptr);
                    };
                    if (ring_graph) {
                        ring.emplace(api,ctx,*ring_graph,target,cache_mode);
                        run_group(api,ctx,ring_graph->plan,ring_graph->fd,0,ring_graph->plan.nodes.size(),
                                  [&](auto* ring_job) {
                            ring_graph->invocation = ring_job;
                            with_short();
                        }, &pool);
                    } else with_short();
                }, &pool);
            }, &pool);
        };
        if (ring_only) {
            for (const auto& [name, id] : target.ports)
                if (name.rfind("kv_cache_", 0) == 0) allocate(api,ctx,target.plan.edges.at(id),id,false);
            run_with_anchor();
        } else {
            run_group(api,ctx,target.plan,target.fd,0,target.plan.nodes.size(),[&](auto* target_job){
                target.invocation=target_job;
                run_with_anchor();
            }, &pool);
        }
        pool.unload();
        if (ring_graph) ring_graph->dispose(api,ctx);
        if (mid_graph) mid_graph->dispose(api,ctx);
        if (short_graph) short_graph->dispose(api,ctx);
        assistant.dispose(api,ctx);
        pre.dispose(api,ctx);
        target.dispose(api,ctx);
        CALL(api.thrContextDelete(ctx));
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAILED "<<e.what()<<std::endl; return 1; }
}
#endif
