// Standalone counterpart of the Google LiteRT dispatch graph builder. Uses the
// public, pinned Southbound declarations from the same adapter as Forge-GM.
#include "sb_api.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <tuple>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Ids = std::vector<int>;
using Set = std::set<int>;
using Clock = std::chrono::steady_clock;
struct Node { uint64_t offset, size; std::string fn; Ids in, out; };
struct Edge {
    int type;
    size_t size;
    AHardwareBuffer* buffer = nullptr;
    ThrBufferHandle handle = 0;
    size_t offset = 0;
    bool rare_cpu_access = false;
    uint64_t cpu_usage(bool write) const {
        if (rare_cpu_access)
            return write ? AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY : AHARDWAREBUFFER_USAGE_CPU_READ_RARELY;
        return write ? AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN : AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN;
    }
};
struct Plan { std::map<int,Edge> edges; Ids in,out; std::vector<Node> nodes; };

#define SB_METHODS(X) X(thrGetVendorApiVersion) X(thrInitialize) X(thrContextCreate) X(thrContextDelete) \
 X(thrVendorSetSystemAttributeStr) X(thrGraphCreate) X(thrGraphDelete) X(thrGraphAddSqNodeWithInterfaceBindingMode) \
 X(thrGraphAddEdge) X(thrGraphAddSqNode) X(thrGraphConnectNodeInput) X(thrGraphConnectNodeOutput) X(thrGraphConnectNodeInputWithPortIndex) X(thrGraphConnectNodeOutputWithPortIndex) \
 X(thrGraphSetInputEdge) X(thrGraphSetOutputEdge) X(thrLoadSqContainerFdWithOffset) X(thrUnloadSqContainer) \
 X(thrGraphAssignSq) X(thrInvocationContextGet) X(thrInvocationContextDelete) X(thrRegisterBufferWithOffset) \
 X(thrUnregisterBuffer) X(thrInvocationContextAttachBuffer) X(thrInvocationContextDetachBuffer) \
 X(thrInvocationContextPrepareForInvoke) X(thrInvocationContextInvokeOnce) X(thrInvocationContextWait)
struct Api {
#define DECL(n) decltype(&::n) n = nullptr;
    SB_METHODS(DECL)
#undef DECL
    decltype(&::thrGraphAnnotateGraph) annotate_graph = nullptr;
    Api() {
        void* lib = dlopen("libedgetpu_litert.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error(dlerror());
#define GET(n) n = reinterpret_cast<decltype(n)>(dlsym(lib,#n)); if (!n) throw std::runtime_error(#n);
        SB_METHODS(GET)
#undef GET
        annotate_graph = reinterpret_cast<decltype(annotate_graph)>(dlsym(lib, "thrGraphAnnotateGraph"));
    }
};
std::string step;
std::string input_directory;
void check(int status, const char* operation) {
    if (status) throw std::runtime_error(step+" "+operation+" status="+std::to_string(status));
}
#define CALL(expr) check((expr), #expr)

Plan read_plan(const char* path) {
    Plan p;
    std::ifstream f(path);
    std::string field;
    int id;
    while (f >> field >> id) {
        if (field == "edge") {
            Edge e{};
            f >> e.type >> e.size;
            p.edges.emplace(id,e);
        } else if (field == "in") p.in.push_back(id);
        else if (field == "out") p.out.push_back(id);
        else if (field == "node") {
            Node n;
            int count;
            f >> n.offset >> n.size >> n.fn >> count;
            n.in.resize(count);
            for (auto& i : n.in) f >> i;
            f >> count;
            n.out.resize(count);
            for (auto& i : n.out) f >> i;
            if (static_cast<int>(p.nodes.size()) != id) throw std::runtime_error("node order");
            p.nodes.push_back(n);
        } else throw std::runtime_error("unrecognized manifest record");
        if (!f) throw std::runtime_error("invalid manifest");
    }
    if (p.nodes.empty() || p.in.empty() || p.out.empty())
        throw std::runtime_error("incomplete decoder manifest");
    if (input_directory.empty() && (p.nodes.size()!=4 || p.in.size()!=56 || p.out.size()!=49 || p.edges.size()!=209))
        throw std::runtime_error("historical synthetic control port contract changed");
    return p;
}

const std::string& edge_id(int id) { static std::map<int,std::string> names; return names.try_emplace(id,"edge_"+std::to_string(id)).first->second; }
const std::string& node_id(int id) { static std::map<int,std::string> names; return names.try_emplace(id,"node_"+std::to_string(id)).first->second; }

void allocate(Api& a, ThrContext* context, Edge& e, int id, bool input) {
    if (e.buffer) return;
    step = "buffer "+std::to_string(id);
    AHardwareBuffer_Desc desc{};
    desc.width = (e.size+63)/64*64;
    desc.height = desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = e.cpu_usage(false) | e.cpu_usage(true) | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    CALL(AHardwareBuffer_allocate(&desc,&e.buffer));
    void* ptr = nullptr;
    if (input) {
    CALL(AHardwareBuffer_lock(e.buffer,e.cpu_usage(true),-1,nullptr,&ptr));
    memset(ptr,0,desc.width);
        // Synthetic, deterministic decoder boundary controls. All int indices
        // are zero. Float and signed-byte tensors exercise nonzero values.
        if (input_directory == "-") {
            // The resident callback initializes the inputs after attachment.
        } else if (!input_directory.empty()) {
            std::ifstream file(input_directory + "/edge_" + std::to_string(id) + ".bin", std::ios::binary);
            if (!file.read(static_cast<char*>(ptr), e.size) || file.peek()!=std::ifstream::traits_type::eof())
                throw std::runtime_error(step + " real input size mismatch");
        } else if (e.type == 0) {
            auto* v = static_cast<float*>(ptr);
            for (size_t i=0;i<e.size/4;++i) v[i]=(static_cast<int>((i*13+id)%61)-30)/128.0f;
        } else if (e.type == 9) {
            auto* v = static_cast<int8_t*>(ptr);
            for(size_t i=0;i<e.size;++i) v[i]=static_cast<int>((i*13+id)%63)-31;
        } else if(e.type != 2) throw std::runtime_error(step+" unhandled decoder entry dtype");
    CALL(AHardwareBuffer_unlock(e.buffer,nullptr));
    }
    CALL(a.thrRegisterBufferWithOffset(context,kThrBufferTypeAHardwareBuffer,e.buffer,0,desc.width,&e.handle));
}

// A Southbound container handle belongs to one context and can serve several
// graph nodes. A duplicated FD for the same immutable package names the same
// underlying device/inode. Functions in the same span share one native load.
struct ProgramPool {
    Api& api;
    ThrContext* context;
    using Key = std::tuple<dev_t, ino_t, uint64_t, uint64_t>;
    std::map<Key, ThrSqContainerHandle> loaded;
    size_t reused_bytes = 0, hits = 0;

    ThrSqContainerHandle get(int fd, const Node& node) {
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("identify native container");
        Key key{st.st_dev, st.st_ino, node.offset, node.size};
        auto found = loaded.find(key);
        if (found != loaded.end()) {
            ++hits;
            reused_bytes += node.size;
            return found->second;
        }
        ThrSqContainerHandle handle;
        CALL(api.thrLoadSqContainerFdWithOffset(context, kThrSqContainerTypeMlModel, fd,
                                                node.size, node.offset, false, &handle));
        loaded.emplace(key, handle);
        return handle;
    }
    void unload() {
        for (const auto& entry : loaded) CALL(api.thrUnloadSqContainer(context, entry.second));
        loaded.clear();
    }
};

void run_group(Api& a, ThrContext* ctx, Plan& p, int fd, int first, int end,
               const std::function<void(ThrInvocationContext*)>& resident = {}, ProgramPool* pool = nullptr) {
    Set used, produced, ins, outs, later(p.out.begin(),p.out.end());
    for (size_t k=end;k<p.nodes.size();++k) later.insert(p.nodes[k].in.begin(),p.nodes[k].in.end());
    for (int k=first;k<end;++k) {
        const auto& n=p.nodes[k];
        for (int e:n.in) { used.insert(e); if (!produced.count(e)) ins.insert(e); }
        used.insert(n.out.begin(),n.out.end());
        produced.insert(n.out.begin(),n.out.end());
    }
    std::set_intersection(produced.begin(),produced.end(),later.begin(),later.end(),std::inserter(outs,outs.end()));
    std::string group=std::to_string(first)+".."+std::to_string(end-1);
    std::cout << "group=" << group << " edges=" << used.size() << " inputs=" << ins.size() << " outputs=" << outs.size() << std::endl;
    step="create graph "+group;
    ThrGraph* g=a.thrGraphCreate(ctx);
    if (!g) throw std::runtime_error(step);
    if (const char* power = std::getenv("FORGE_G5_PERFORMANCE_MODE")) {
        if (!a.annotate_graph) throw std::runtime_error("Performance mode annotation unavailable");
        step = "annotate performance mode";
        CALL(a.annotate_graph(g, "edgetpu_performance_mode", power));
        std::cout << "performance_mode=" << power << std::endl;
    }
    for (int e:used) CALL(a.thrGraphAddEdge(g,edge_id(e).c_str(),kThrEdgeTypeTensor));
    std::vector<ThrSqContainerHandle> handles;
    for (int k=first;k<end;++k) {
        const auto& n=p.nodes[k]; const auto& id=node_id(k);
        ThrSqContainerHandle h;
        step="load "+id;
        std::cout << step << " bytes=" << n.size << std::endl;
        if (pool) h = pool->get(fd, n);
        else {
            CALL(a.thrLoadSqContainerFdWithOffset(ctx,kThrSqContainerTypeMlModel,fd,n.size,n.offset,false,&h));
            handles.push_back(h);
        }
        step="add positional node "+id;
        CALL(a.thrGraphAddSqNode(g,id.c_str(),kThrNodeTypeNpu));
        CALL(a.thrGraphAssignSq(g,id.c_str(),h,n.fn.c_str()));
        for(size_t i=0;i<n.in.size();++i) {
            step=id+" input "+std::to_string(i)+" edge "+std::to_string(n.in[i]);
            CALL(a.thrGraphConnectNodeInput(g,id.c_str(),edge_id(n.in[i]).c_str()));
        }
        for(size_t i=0;i<n.out.size();++i) {
            step=id+" output "+std::to_string(i)+" edge "+std::to_string(n.out[i]);
            CALL(a.thrGraphConnectNodeOutput(g,id.c_str(),edge_id(n.out[i]).c_str()));
        }
    }
    auto ordered=[](const Set& ids,const Ids& pub) {
        Set rest=ids; Ids result;
        for(int i:pub) if(rest.erase(i)) result.push_back(i);
        result.insert(result.end(),rest.begin(),rest.end()); return result;
    };
    Set external(p.in.begin(),p.in.end());
    for (int e:ordered(ins,end==first+1 ? p.nodes[first].in : p.in)) { allocate(a,ctx,p.edges.at(e),e,external.count(e));
        CALL(a.thrGraphSetInputEdge(g,edge_id(e).c_str())); }
    for (int e:ordered(outs,end==first+1 ? p.nodes[first].out : p.out)) { allocate(a,ctx,p.edges.at(e),e,false);
        CALL(a.thrGraphSetOutputEdge(g,edge_id(e).c_str())); }
    step="create invocation "+group;
    std::cout << step << std::endl;
    auto* invocation=a.thrInvocationContextGet(g,ctx);
    if (!invocation) throw std::runtime_error(step+" returned null");
    // Tachyon requires registered storage for internal BufferEdges too. The
    // allocator only maps genuine graph inputs; intermediate bytes never enter host code.
    for(int e:used) allocate(a,ctx,p.edges.at(e),e,external.count(e));
    for(int e:used) CALL(a.thrInvocationContextAttachBuffer(invocation,ctx,edge_id(e).c_str(),p.edges.at(e).handle));
    step="execute "+group;
    std::map<int, std::vector<char>> first_outputs;
    const char* repeat = std::getenv("FORGE_G5_INVOCATIONS");
    const int invocations = repeat ? std::stoi(repeat) : 9;
    if (invocations <= 0) throw std::runtime_error("Invocations must be positive");
    if (resident) resident(invocation);
    for (int round=0; !resident && round<invocations; ++round) {
        CALL(a.thrInvocationContextPrepareForInvoke(invocation,false));
        auto start=Clock::now();
        CALL(a.thrInvocationContextInvokeOnce(invocation));
        CALL(a.thrInvocationContextWait(invocation));
        std::cout << "completed=" << group << " iteration=" << round << " invoke_wait_us="
                  << std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count() << std::endl;
        for (int id:outs) {
            auto& edge=p.edges.at(id);
            void* ptr=nullptr;
            CALL(AHardwareBuffer_lock(edge.buffer,AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,-1,nullptr,&ptr));
            auto first=static_cast<const char*>(ptr);
            if (round==0) first_outputs.emplace(id, std::vector<char>(first, first + edge.size));
            bool identical=std::memcmp(first_outputs.at(id).data(),first,edge.size)==0;
            CALL(AHardwareBuffer_unlock(edge.buffer,nullptr));
            if (!identical) throw std::runtime_error("Warm output mismatch for edge "+std::to_string(id));
        }
    }
    for(int e:used) CALL(a.thrInvocationContextDetachBuffer(invocation,ctx,edge_id(e).c_str(),p.edges.at(e).handle));
    CALL(a.thrInvocationContextDelete(g,invocation));
    CALL(a.thrGraphDelete(g));
    for(auto h:handles) CALL(a.thrUnloadSqContainer(ctx,h));
}

int main(int argc,char** argv) {
    try {
        if (argc!=5 && argc!=6) throw std::runtime_error("expected: manifest.tsv package independent|pair|four output-directory [real-input-directory]");
        if (argc==6) input_directory=argv[5];
        auto p=read_plan(argv[1]);
        std::string mode=argv[3];
        std::vector<int> ends;
        if(mode=="independent") for(size_t i=1;i<=p.nodes.size();++i) ends.push_back(i);
        else if(mode=="pair" && p.nodes.size()==4) ends={2,3,4};
        else if(mode=="four" && p.nodes.size()==4) ends={4};
        else if(mode=="all") ends={static_cast<int>(p.nodes.size())};
        else throw std::runtime_error("unknown mode");
        int fd=open(argv[2],O_RDONLY|O_CLOEXEC);
        if(fd<0) throw std::runtime_error("open package: "+std::string(strerror(errno)));
        Api a;
        std::cout << "southbound=" << a.thrGetVendorApiVersion() << " mode=" << mode << std::endl;
        CALL(a.thrInitialize());
        auto* ctx=a.thrContextCreate();
        if (!ctx) throw std::runtime_error("create context returned null");
        CALL(a.thrVendorSetSystemAttributeStr(ctx,"edgetpu_use_tpu_tachyon","1"));
        CALL(a.thrVendorSetSystemAttributeStr(ctx,"sq_container_load_method","dmabuf"));
        int first=0;
        for(int end:ends) {run_group(a,ctx,p,fd,first,end);first=end;}
        for(int id:p.out) {
            auto& e=p.edges.at(id);
            void* ptr=nullptr;
            CALL(AHardwareBuffer_lock(e.buffer,AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,-1,nullptr,&ptr));
            std::string path=std::string(argv[4])+"/edge_"+std::to_string(id)+".bin";
            std::ofstream file(path,std::ios::binary);
            file.write(static_cast<const char*>(ptr),e.size); file.close();
            if(!file) throw std::runtime_error("write "+path);
            CALL(AHardwareBuffer_unlock(e.buffer,nullptr));
        }
        for(auto& [id,e]:p.edges) if(e.buffer) {CALL(a.thrUnregisterBuffer(ctx,e.handle)); AHardwareBuffer_release(e.buffer);}
        CALL(a.thrContextDelete(ctx));
        close(fd); std::cout << "outputs=" << p.out.size() << " complete" << std::endl;
    } catch(const std::exception& err) {std::cerr << "FAILED " << err.what() << std::endl; return 1;}
    return 0;
}
