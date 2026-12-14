// Newline-delimited JSON text sessions use the package's original prompt template and tokenizer.
#include <charconv>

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

forge_g5::SamplingParams parse_sampling_params(const Json& options, forge_g5::SamplingParams defaults) {
    if (!options.is_object()) throw std::invalid_argument("sampling parameters must be an object");
    if (options.contains("temperature")) {
        const auto& value = options.at("temperature");
        if (!value.is_number() || value < 0 || value > std::numeric_limits<float>::max())
            throw std::invalid_argument("temperature must be a finite nonnegative number");
        defaults.temperature = value.get<float>();
    }
    if (options.contains("top_k")) {
        const auto& value = options.at("top_k");
        if (!value.is_number_integer() || value.get<double>() < 0 || value.get<double>() > kVocab)
            throw std::invalid_argument("top_k must be an integer between 0 and 262144");
        defaults.top_k = value.get<int>();
    }
    if (options.contains("top_p")) defaults.top_p = options.at("top_p").get<double>();
    defaults.validate(kVocab);
    return defaults;
}

forge_g5::SamplingRequest parse_sampling(const Json& options, forge_g5::SamplingStreams streams) {
    forge_g5::SamplingRequest sampling;
    sampling.target = parse_sampling_params(options, sampling.target);
    sampling.assistant = sampling.target;
    if (options.contains("assistant"))
        sampling.assistant = parse_sampling_params(options.at("assistant"), sampling.assistant);
    const auto strategy = options.value("strategy", std::string("probabilistic"));
    if (strategy == "greedy_assistant") sampling.strategy = forge_g5::SamplingStrategy::greedy_assistant;
    else if (strategy != "probabilistic") throw std::invalid_argument("unknown sampling strategy");
    if (options.contains("seed")) {
        const auto& seed = options.at("seed");
        if (!seed.is_number_integer() || (!seed.is_number_unsigned() && seed.get<int64_t>() < 0))
            throw std::invalid_argument("seed must be an unsigned 64-bit integer");
        streams = forge_g5::SamplingStreams(seed.get<uint64_t>());
    }
    sampling.streams = streams;
    return sampling;
}

template<class Run, class Prepare> void chat_loop(
    const Package& package, std::ostream& replies, bool interactive, Run run, Prepare prepare) {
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
    std::vector<uint64_t> active_turn_ids;
    uint64_t next_turn_id = 1, accepted_turns = 0, evicted_turns_total = 0;
    PromptPrefix prefix;
    forge_g5::SamplingStreams sampling_streams;
    Ids prepared_ids;
    size_t prepared_evictions = 0;
    const char* reuse_option = std::getenv("FORGE_CHAT_PREFIX_REUSE");
    const bool reuse_prefix = reuse_option && std::string(reuse_option) == "1";
    const char* rolling_option = std::getenv("FORGE_CHAT_ROLLING");
    const bool rolling = rolling_option && std::string(rolling_option) == "1";
    size_t roll_headroom = 0;
    if (const char* option = std::getenv("FORGE_CHAT_ROLL_HEADROOM"); rolling && option) {
        const std::string_view value(option);
        auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, roll_headroom);
        if (parsed.ec != std::errc{} || parsed.ptr != end || roll_headroom > kCapacity)
            throw std::invalid_argument("FORGE_CHAT_ROLL_HEADROOM must be an integer from 0 to 4096");
    }
    auto encode = [&](const std::string& rendered, Ids& ids) {
        ids.clear();
        if (!tokenizer.Encode(rendered, &ids).ok())
            throw std::invalid_argument("SentencePiece encoding failed");
        ids.insert(ids.begin(), tokenizer.bos_id());
    };
    auto render = [&](const Json& messages, Ids& ids) {
        litert::lm::PromptTemplateInput input;
        input.messages = messages;
        input.tools = Json::array();
        input.extra_context = Json::object();
        auto text = prompt.Apply(input);
        if (!text.ok()) throw std::invalid_argument(text.status().ToString());
        // The official runtime prepends numeric BOS after rendering.
        encode(*text, ids);
    };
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
        std::vector<uint64_t> turn_ids, evicted_turn_ids;
        uint64_t staged_next_turn_id = next_turn_id;
        bool continuation = false, return_ids = false, text_followup = false;
        try {
            Json q;
            if (!interactive) q = Json::parse(line);
            else if (line == "/reset") q = {{"reset",true}};
            else if (line == "/quit") q = {{"close",true}};
            else q = {{"text",line}};
            if (!q.is_object()) throw std::invalid_argument("expected a JSON object");
            const int modes = q.contains("text") + q.contains("messages") + q.contains("continue") +
                              q.contains("prepare") + q.contains("reset") + q.contains("close");
            if (modes != 1)
                throw std::invalid_argument("choose one of text, messages, continue, prepare, reset or close");
            if (q.contains("close")) { emit({{"event","closed"}}); break; }
            if (q.contains("reset")) {
                history = Json::array();
                active_turn_ids.clear();
                next_turn_id = 1;
                accepted_turns = evicted_turns_total = 0;
                prefix.clear();
                prepared_ids.clear();
                sampling_streams = forge_g5::SamplingStreams();
                emit({{"event","reset"}});
                continue;
            }
            if (q.contains("prepare")) {
                if (!rolling || !reuse_prefix)
                    throw std::invalid_argument("prepare requires rolling chat and prefix reuse");
                const auto& count = q.at("prepare").at("evict_turns");
                if (!count.is_number_integer() || count < 1 || count > active_turn_ids.size())
                    throw std::invalid_argument("prepare evict_turns must count existing complete turns");
                const size_t evictions = count.get<size_t>();
                if (!prepared_ids.empty() && prepared_evictions == evictions) {
                    emit({{"event","prepared"},{"cached_prompt_tokens",prepared_ids.size()},{"prefill_us",0}});
                    continue;
                }
                Json retained = history;
                const size_t first = retained.front().at("role") == "system" ? 1 : 0;
                auto oldest = retained.begin() + first;
                retained.erase(oldest, oldest + 2 * evictions);
                // Two different user messages avoid baking the template's generation suffix
                // into the prepared prefix. The real token IDs still have to match at use.
                retained.push_back({{"role","user"},{"content","a"}});
                render(retained, req.ids);
                retained.back()["content"] = "Z";
                Ids alternate;
                render(retained, alternate);
                const size_t shared = std::mismatch(req.ids.begin(), req.ids.end(),
                                                    alternate.begin(), alternate.end()).first - req.ids.begin();
                // End on a P128 boundary so the real request uses the same prefill tiles.
                const size_t usable = std::min(shared, size_t{kCapacity - 1});
                req.ids.resize(usable / req.prefill_width * req.prefill_width);
                if (req.ids.empty()) {
                    emit({{"event","prepared"},{"cached_prompt_tokens",0},{"prefill_us",0}});
                    continue;
                }
                const int reused = prefix.reuse_after_eviction(req.ids);
                req.previous_committed = prefix.committed_rows();
                prefix.clear();
                prepared_ids.clear();
                req.label = "prepare";
                const auto start = Clock::now();
                prepare(req, out, reused);
                out.checkpoint();
                prepared_ids = std::move(req.ids);
                prepared_evictions = evictions;
                emit({{"event","prepared"},{"cached_prompt_tokens",prepared_ids.size()},{"prefill_us",micros(start)}});
                continue;
            }
            if (q.contains("sampling")) req.sampling = parse_sampling(q.at("sampling"), sampling_streams);
            if (req.sampling && q.contains("depth") && q.at("depth") == "adaptive")
                req.depth = kAdaptiveDraftDepth;
            else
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
            if (req.depth != 0 && req.depth != 3 &&
                !(req.sampling && (req.depth == 1 || req.depth == 7 || req.depth == kAdaptiveDraftDepth)))
                throw std::invalid_argument("depth must be 0 or 3, or 1, 7 or adaptive with sampling");
            if (req.limit <= 0 || req.limit > kCapacity)
                throw std::invalid_argument("max_tokens must be between 1 and 4096");
            continuation = q.contains("continue");
            text_followup = q.contains("text");
            if (continuation) encode(q.at("continue").get<std::string>(), req.ids);
            else {
                messages = q.contains("messages") ? q.at("messages") : history;
                if (text_followup) messages.push_back({{"role","user"},{"content",q.at("text")}});
                validate_messages(messages);
                render(messages, req.ids);
                if (rolling) {
                    const size_t first = messages.front().at("role") == "system" ? 1 : 0;
                    const size_t complete = (messages.size() - first - 1) / 2;
                    if (q.contains("messages")) {
                        for (size_t i = 0; i < complete; ++i) turn_ids.push_back(staged_next_turn_id++);
                    } else turn_ids = active_turn_ids;
                    const size_t prompt_budget = kCapacity - req.limit;
                    const size_t trim_budget = req.ids.size() > prompt_budget
                        ? prompt_budget - std::min(prompt_budget, roll_headroom) : prompt_budget;
                    while (req.ids.size() > trim_budget && messages.size() - first > 1) {
                        evicted_turn_ids.push_back(turn_ids[evicted_turn_ids.size()]);
                        auto oldest = messages.begin() + first;
                        messages.erase(oldest, oldest + 2);
                        render(messages, req.ids);
                    }
                    if (req.ids.size() > prompt_budget)
                        throw std::invalid_argument("pinned system and active user prompt cannot fit with max_tokens reply budget");
                    turn_ids.erase(turn_ids.begin(), turn_ids.begin() + evicted_turn_ids.size());
                }
            }
            if (req.ids.size() < 2 || req.ids.size() > kCapacity)
                throw std::invalid_argument("prompt must contain between 2 and 4096 tokens including BOS");
        } catch (const std::exception& e) {
            prefix.clear();
            prepared_ids.clear();
            emit({{"event","error"},{"message",e.what()}});
            continue;
        } catch (const ChatCancelled&) {
            emit({{"event","cancelled"}});
            continue;
        }
        int reused = prefix.reusable(req.ids);
        if (reuse_prefix && !evicted_turn_ids.empty()) {
            reused = prefix.reuse_after_eviction(req.ids);
            req.previous_committed = prefix.committed_rows();
        }
        if (text_followup && !prepared_ids.empty() && prepared_evictions == evicted_turn_ids.size() &&
            prepared_ids.size() < req.ids.size() &&
            std::equal(prepared_ids.begin(), prepared_ids.end(), req.ids.begin())) {
            reused = static_cast<int>(prepared_ids.size());
            req.prepared_prefix = true;
        }
        // Any hardware mutation can leave a partial turn if cancelled. Publish
        // the new prefix only after the request and text decoding succeed.
        prefix.clear();
        prepared_ids.clear();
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
        if (req.sampling) sampling_streams = req.sampling->streams;
        if (!continuation) {
            messages.push_back({{"role","assistant"},{"content",text}});
            history = std::move(messages);
            if (rolling) {
                turn_ids.push_back(staged_next_turn_id++);
                active_turn_ids = std::move(turn_ids);
                next_turn_id = staged_next_turn_id;
                ++accepted_turns;
                evicted_turns_total += evicted_turn_ids.size();
            }
        }
        const bool capacity = generated.committed == kCapacity;
        Json result = {{"event","response"},{"text",text},{"prompt_tokens",req.ids.size()},
                       {"output_tokens",visible.size()},{"stop",stopped ? "eos" : capacity ? "context" : "limit"},
                       {"ttft_us",out.first_us},{"total_us",micros(out.start)},{"cached_prompt_tokens",reused}};
        if (req.prepared_prefix) result["prepared_prompt_tokens"] = reused;
        if (rolling && !continuation)
            result["window"] = {{"accepted_turns",accepted_turns},{"active_turn_ids",active_turn_ids},
                                {"evicted_turn_ids",evicted_turn_ids},{"evicted_turns_total",evicted_turns_total},
                                {"reply_budget",req.limit}};
        if (return_ids) { result["prompt_ids"] = req.ids; result["token_ids"] = out.tokens; }
        if (out.score) result["next_logprobs"] = std::move(out.next);
        emit(result);
    }
}
}  // namespace
