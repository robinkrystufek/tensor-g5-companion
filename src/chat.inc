// Newline-delimited JSON text sessions use the package's original prompt template and tokenizer.
namespace {
using Json = nlohmann::ordered_json;
volatile std::sig_atomic_t chat_interrupted = 0;
void interrupt_chat(int) { chat_interrupted = 1; }
struct ChatCancelled {};

struct ChatOutput final : GenerationObserver {
    Ids tokens;
    bool score = false;
    Json next = Json::array();
    Clock::time_point start = Clock::now();
    int64_t first_us = 0;
    std::function<void(const Ids&)> preview;
#ifdef FORGE_G5_SCORE_WITNESS
    std::string witness_dir;
#endif
    void checkpoint() override { if (chat_interrupted) throw ChatCancelled{}; }
    void generated(const Ids& ids) override {
        checkpoint();
        if (tokens.empty()) first_us = micros(start);
        tokens.insert(tokens.end(), ids.begin(), ids.end());
        if (preview) preview(tokens);
    }
    void initial_logits(Graph& graph) override {
#ifdef FORGE_G5_SCORE_WITNESS
        if (!witness_dir.empty()) {
            for (const auto* name : {"logits", "activations"}) {
                Mapping view(graph.get(name), false);
                size_t size = (std::string(name) == "logits" ? kVocab : kHidden) * sizeof(float);
                std::ofstream file(witness_dir + "/" + name + ".f32", std::ios::binary);
                if (!file.write(view.data, size)) throw std::runtime_error("cannot write chat score witness");
            }
        }
#endif
        if (!score) return;
        Mapping view(graph.get("logits"),false);
        const auto* value = reinterpret_cast<const float*>(view.data);
        Ids order(kVocab);
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+64,order.end(),[&](int a,int b) {
            return value[a] > value[b] || (value[a] == value[b] && a < b);
        });
        const double peak = value[order.front()];
        double mass = 0;
        for (int i=0;i<kVocab;++i) mass += std::exp(double(value[i])-peak);
        const double log_z = peak+std::log(mass);
        for (int i=0;i<64;++i) next.push_back({{"id",order[i]},{"logp",value[order[i]]-log_z}});
    }
};

void validate_messages(const Json& messages) {
    if (!messages.is_array() || messages.empty()) throw std::invalid_argument("messages must be a nonempty array");
    bool expect_user = true;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages.at(i);
        auto role = m.at("role").get<std::string>();
        if (!m.at("content").is_string()) throw std::invalid_argument("content must be text");
        if (i == 0 && role == "system") continue;
        if (role != (expect_user ? "user" : "assistant"))
            throw std::invalid_argument("expected alternating user and assistant messages");
        expect_user = !expect_user;
    }
    if (expect_user) throw std::invalid_argument("the last message must be from the user");
}

template<class Run> void chat_loop(const Package& package, std::ostream& replies, bool interactive, Run run) {
    const auto& meta = package.parts.at("metadata");
    litert::lm::proto::LlmMetadata metadata;
    if (!metadata.ParseFromArray(meta.bytes, meta.size) || metadata.jinja_prompt_template().empty() ||
        metadata.max_num_tokens() != kCapacity) throw std::runtime_error("invalid text generation metadata");
    litert::lm::PromptTemplate prompt(metadata.jinja_prompt_template());
    const auto& sp = package.parts.at("sp");
    sentencepiece::SentencePieceProcessor tokenizer;
    auto status = tokenizer.LoadFromSerializedProto({reinterpret_cast<const char*>(sp.bytes), sp.size});
    if (!status.ok() || tokenizer.GetPieceSize() != kVocab || tokenizer.bos_id() != 2)
        throw std::runtime_error("incompatible SentencePiece model");
    Json history = Json::array();
    PromptPrefix prefix;
    const char* reuse_option = std::getenv("FORGE_CHAT_PREFIX_REUSE");
    const bool reuse_prefix = reuse_option && std::string(reuse_option) == "1";
#ifdef FORGE_G5_SCORE_WITNESS
    const char* witness_root = std::getenv("FORGE_CHAT_WITNESS_DIR");
    int witness_index = 0;
#endif
    std::string printed;
    auto emit = [&](const Json& result) {
        if (!interactive) { replies << result.dump() << std::endl; return; }
        const auto event = result.at("event").get<std::string>();
        if (event == "partial" || event == "response") {
            const auto text = result.at("text").get<std::string>();
            if (text.compare(0,printed.size(),printed)==0) replies << text.substr(printed.size()) << std::flush;
            else if (event == "response") replies << '\n' << text;
            printed = text;
            if (event == "response") replies << std::endl;
        }
        else if (event == "error") replies << result.at("message").get<std::string>() << std::endl;
        else if (event == "ready") replies << "Gemma 4 E4B. Enter a message, /reset or /quit." << std::endl;
        else if (event != "started") replies << event << std::endl;
    };
    struct sigaction action{};
    action.sa_handler = interrupt_chat;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    if (sigaction(SIGINT, &action, nullptr) || sigaction(SIGUSR1, &action, nullptr))
        throw std::runtime_error("cannot install cancellation handler");
    emit({{"event","ready"},{"pid",getpid()},{"context",kCapacity}});
    std::string line;
    while (true) {
        if (interactive) replies << "> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        chat_interrupted = 0;
        printed.clear();
        ChatOutput out;
        Request req;
        req.label = "chat";
        req.evidence = "-";
        Json messages;
        bool continuation = false, return_ids = false;
        try {
            Json q;
            if (!interactive) q = Json::parse(line);
            else if (line == "/reset") q = {{"reset",true}};
            else if (line == "/quit") q = {{"close",true}};
            else q = {{"text",line}};
            if (!q.is_object()) throw std::invalid_argument("expected a JSON object");
            const int modes = q.contains("text") + q.contains("messages") + q.contains("continue") +
                              q.contains("reset") + q.contains("close");
            if (modes != 1) throw std::invalid_argument("choose one of text, messages, continue, reset or close");
            if (q.contains("close")) { emit({{"event","closed"}}); break; }
            if (q.contains("reset")) {
                history = Json::array();
                prefix.clear();
                emit({{"event","reset"}});
                continue;
            }
            req.depth = q.value("depth",3);
            req.limit = q.value("max_tokens",512);
            return_ids = q.value("return_ids",false);
            out.score = q.value("score",false);
            if (interactive || q.value("stream",false)) out.preview = [&](const Ids& tokens) {
                size_t count = tokens.size();
                if (Set{1,50,106}.count(tokens.back())) --count;
                // SentencePiece can temporarily end in part of a byte-encoded UTF-8 character.
                while (count && tokenizer.IsByte(tokens[count-1])) --count;
                if (!count) return;
                std::string text;
                auto decoded = tokenizer.Decode(Ids(tokens.begin(),tokens.begin()+count), &text);
                if (decoded.ok()) emit({{"event","partial"},{"text",text}});
            };
            if ((req.depth != 0 && req.depth != 3) || req.limit <= 0 || req.limit > kCapacity)
                throw std::invalid_argument("depth must be 0 or 3 and max_tokens must be between 1 and 4096");
            std::string rendered;
            continuation = q.contains("continue");
            if (continuation) rendered = q.at("continue").get<std::string>();
            else {
                messages = q.contains("messages") ? q.at("messages") : history;
                if (q.contains("text")) messages.push_back({{"role","user"},{"content",q.at("text")}});
                validate_messages(messages);
                litert::lm::PromptTemplateInput input;
                input.messages = messages;
                input.tools = Json::array();
                input.extra_context = Json::object();
                // The official runtime prepends the numeric BOS after rendering.
                auto text = prompt.Apply(input);
                if (!text.ok()) throw std::invalid_argument(text.status().ToString());
                rendered = std::move(*text);
            }
            status = tokenizer.Encode(rendered, &req.ids);
            if (!status.ok()) throw std::invalid_argument("SentencePiece encoding failed");
            req.ids.insert(req.ids.begin(),tokenizer.bos_id());
            if (req.ids.size() < 2 || req.ids.size() > kCapacity)
                throw std::invalid_argument("prompt must contain between 2 and 4096 tokens including BOS");
        } catch (const std::exception& e) {
            prefix.clear();
            emit({{"event","error"},{"message",e.what()}});
            continue;
        }
        const int reused = prefix.reusable(req.ids);
        // Any hardware mutation can leave a partial turn if cancelled. Publish
        // the new prefix only after the request and text decoding succeed.
        prefix.clear();
#ifdef FORGE_G5_SCORE_WITNESS
        if (witness_root) {
            out.witness_dir = std::string(witness_root) + "/" + std::to_string(witness_index++);
            req.evidence = out.witness_dir;
            if (mkdir(out.witness_dir.c_str(), 0700) || mkdir((out.witness_dir + "/seed").c_str(), 0700) ||
                mkdir((out.witness_dir + "/end").c_str(), 0700))
                throw std::runtime_error("cannot create chat witness directories");
        }
#endif
        emit({{"event","started"},{"prompt_tokens",req.ids.size()}});
        GenerationEnd generated{};
        try {
            generated = run(req,out,reused,reuse_prefix);
            out.checkpoint();
        } catch (const ChatCancelled&) {
            emit({{"event","cancelled"}});
            continue;
        }
        const bool stopped = Set{1,50,106}.count(out.tokens.back());
        auto visible = out.tokens;
        if (stopped) visible.pop_back();
        std::string text;
        status = tokenizer.Decode(visible,&text);
        if (!status.ok()) throw std::runtime_error("SentencePiece decoding failed");
        if (reuse_prefix) prefix.publish(req.ids, out.tokens, generated.committed, generated.pending);
        if (!continuation) {
            messages.push_back({{"role","assistant"},{"content",text}});
            history = std::move(messages);
        }
        const bool capacity = generated.committed == kCapacity;
        Json result = {{"event","response"},{"text",text},{"prompt_tokens",req.ids.size()},
                       {"output_tokens",visible.size()},{"stop",stopped ? "eos" : capacity ? "context" : "limit"},
                       {"ttft_us",out.first_us},{"total_us",micros(out.start)},{"cached_prompt_tokens",reused}};
        if (return_ids) { result["prompt_ids"] = req.ids; result["token_ids"] = out.tokens; }
        if (out.score) result["next_logprobs"] = std::move(out.next);
        emit(result);
    }
}
}  // namespace
