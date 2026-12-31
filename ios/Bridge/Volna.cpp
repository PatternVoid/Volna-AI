#include "Volna.h"

#include <cstdio>
#include <mutex>
#include <sys/stat.h>
#include <TargetConditionals.h>
#include "llama.h"

// The simulator lacks SIMD-group matrix support. CPU_REPACK's private
// row layout cannot be read by the DFlash vocabulary builder.
static llama_model_params ios_model_params() {
    auto params = llama_model_default_params();
    params.use_extra_bufts = false;
#if TARGET_OS_SIMULATOR
    static ggml_backend_dev_t cpu_only[] = {nullptr};
    params.devices = cpu_only;
#endif
    return params;
}
#define llama_model_default_params ios_model_params
#if TARGET_OS_SIMULATOR
static llama_model * simulator_load(const char *path, llama_model_params params) {
    params.n_gpu_layers = 0;
    return llama_model_load_from_file(path, params);
}
static llama_context_params simulator_context() {
    auto params = llama_context_default_params();
    // The CPU verifier needs the rows in logical sequence order after a fork.
    params.kv_unified = true;
    return params;
}
#define llama_model_load_from_file simulator_load
#define llama_context_default_params simulator_context
#endif

// The desktop worker implements Target and its GGML callbacks in a single
// translation unit. Keep them together and never invoke the CLI on iOS.
#define VOLNA_STATIC
#define VOLNA_TREE_BUILD
#define VOLNA_FLOW_BUILD
#define VOLNA_SPARK_BUILD
#define VOLNA_SHARED_BUILD
#define VOLNA_RECHECK_BUILD
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#define main volna_unused_cli_entry
#include "engine.cpp"
#undef llama_model_default_params
#if TARGET_OS_SIMULATOR
#undef llama_model_load_from_file
#undef llama_context_default_params
#endif
#undef main
#pragma clang diagnostic pop

namespace {
thread_local char last_error[1024] = {};
thread_local std::string response;

void record_error(const char *message) noexcept {
    std::snprintf(last_error, sizeof(last_error), "%s", message ? message : "Unknown failure");
}

bool present(const char *s) { return s && *s; }

void require_file(const char *path, const char *label) {
    struct stat st {};
    if (!present(path) || stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
        throw std::invalid_argument(std::string("Missing or empty ") + label);
}

void configure(const char *shortlist) {
    // Mirror wide/draft_profile.py. The GGML integration caches these settings
    // on first use, so keep the profile constant between handle lifetimes.
    static std::once_flag once;
    std::call_once(once, [] {
#if TARGET_OS_SIMULATOR
        // Simulator GPUs can schedule parts of the graph on the CPU.
        // Use the portable graph, never the Metal-only fused selectors.
        if (setenv("VOLNA_TREE", "1", 1) || setenv("VOLNA_CLOSE", "1", 1)
            || setenv("VOLNA_DRAFT_LIMIT", "24576", 1))
            throw std::runtime_error("Cannot set simulator profile");
#else
        for (auto flag : {"VOLNA_FUSE", "VOLNA_CONV_FUSE", "VOLNA_SHARED",
                          "VOLNA_DRAFT_FUSE", "VOLNA_SELECTOR", "VOLNA_ORDERED",
                          "VOLNA_PREDICT_CACHE", "VOLNA_NATIVE_HEAD", "VOLNA_STREAM",
                          "VOLNA_CLOSE", "VOLNA_DOWN", "VOLNA_STRIPE", "VOLNA_RECHECK",
                          "VOLNA_BODY", "VOLNA_WINDOW", "VOLNA_TREE"}) {
            if (setenv(flag, "1", 1)) throw std::runtime_error("Cannot set Flow profile");
        }
        if (setenv("VOLNA_PIPE", "3", 1) || setenv("VOLNA_METAL", "wide", 1) ||
            setenv("VOLNA_DRAFT_LIMIT", "24576", 1))
            throw std::runtime_error("Cannot set Flow parameters");
#endif
    });
    if (present(shortlist) ? setenv("VOLNA_DRAFT_IDS", shortlist, 1) : unsetenv("VOLNA_DRAFT_IDS"))
        throw std::runtime_error("Cannot configure the draft shortlist");
}

// A registered Metal device alone is not evidence of model offload. Parse
// llama.cpp's per-model load summaries and report a conservative aggregate.
struct LoadLog {
    ggml_log_callback previous = nullptr;
    void *context = nullptr;
    std::atomic<int> models{0}, gpu{0}, total{0};

    static void log(ggml_log_level level, const char *line, void *data) {
        auto &self = *static_cast<LoadLog *>(data);
        if (const char *p = std::strstr(line, "offloaded ")) {
            int n = 0, count = 0;
            if (std::sscanf(p, "offloaded %d/%d layers to GPU", &n, &count) == 2) {
                self.models++;
                self.gpu += n;
                self.total += count;
            }
        }
        if (self.previous) self.previous(level, line, self.context);
    }

    LoadLog() {
        llama_log_get(&previous, &context);
        llama_log_set(log, this);
    }
    ~LoadLog() { llama_log_set(previous, context); }
};

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct Instance {
    Backend backend;  // outlives both models and their contexts
    std::unique_ptr<Target> target;
    bool has_draft;
    json evidence;

    Instance(const char *model, const char *draft, int ctx, int threads)
        : has_draft(present(draft)) {
        LoadLog log;
        target = std::make_unique<Target>(model, ctx, threads, 512, has_draft ? draft : nullptr);
        auto reg = ggml_backend_reg_by_name("MTL"); // Target checks device 0 at load
        auto gpu = ggml_backend_reg_dev_get(reg, 0);
        const bool verified = log.models == (has_draft ? 2 : 1) && log.gpu > 0 && log.gpu == log.total;
        evidence = {{"backend", "Metal"}, {"gpu", ggml_backend_dev_description(gpu)},
                    {"gpu_layers", log.gpu.load()}, {"total_layers", log.total.load()},
                    {"gpu_verified", verified}};
    }
};

// Tree and verifier callbacks are process-global. Serialize all interactions,
// including destruction, even when Swift moves between executor threads.
std::mutex engine_lock;
Instance *active = nullptr;
} // namespace

extern "C" const char *volna_error(void) {
    return last_error;
}

extern "C" void *volna_create(const char *model, const char *draft, const char *shortlist,
                              int ctx, int threads) try {
    std::lock_guard<std::mutex> guard(engine_lock);
    last_error[0] = 0;
    if (active) throw std::logic_error("Volna is already loaded");
    if (ctx < 512 || ctx > 8192 || threads < 1 || threads > 16)
        throw std::invalid_argument("Expected context 512...8192 and 1...16 threads");
    require_file(model, "target model");
    if (present(draft)) require_file(draft, "DFlash2 model");
    if (present(shortlist)) require_file(shortlist, "draft shortlist");
    configure(shortlist);
    active = new Instance(model, draft, ctx, threads);
    return active;
} catch (const std::exception &e) {
    record_error(e.what());
    return nullptr;
} catch (...) {
    record_error("Failed to initialize Volna");
    return nullptr;
}

extern "C" const char *volna_generate(void *handle, const char *prompt, const char *candidate,
                                      int mode, int cap, int width) try {
    std::lock_guard<std::mutex> guard(engine_lock);
    last_error[0] = 0;
    if (!active || handle != active) throw std::invalid_argument("Invalid Volna handle");
    if (!present(prompt) || std::strlen(prompt) > 65536 || cap < 1 || cap > 1024)
        throw std::invalid_argument("Expected a prompt of 1...65536 bytes and a cap of 1...1024 tokens");
    if (mode < 0 || mode > 2) throw std::invalid_argument("Unknown decoding mode");
    if (width != 0 && width != 8 && width != 15) throw std::invalid_argument("Unknown tree width");
    if (mode == 1 && !active->has_draft) throw std::invalid_argument("Flow requires DFlash2");
    if (mode == 2 && (!present(candidate) || std::strlen(candidate) > 65536))
        throw std::invalid_argument("Wide80 requires a candidate of 1...65536 bytes");

    json req = {{"prompt", prompt}, {"max_tokens", cap}, {"mode", mode == 2 ? "tools" : "text"},
                {"width", mode == 0 ? 1 : 80}, {"tree", mode == 1}, {"draft_width", width},
                {"tree_cost_ratio", 1.34}, {"custom", mode == 2}, {"plans", json::array()}};
    if (mode == 2) req["plans"].push_back(candidate);
    // Target::prefill clears sequence memory and resets the draft on each run.
    struct ResetCallbacks {
        ~ResetCallbacks() {
            verifying.store(false);
            moe_verify.store(false);
            tree_parents.store(nullptr);
            tree_width.store(0);
            pending_path = nullptr;
        }
    } reset;
    const auto start = Clock::now();
    auto result = active->target->run(req);
    result["wall_ms"] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    result.update(active->evidence);
    response = result.dump(-1, ' ', false, json::error_handler_t::replace);
    return response.c_str();
} catch (const std::exception &e) {
    record_error(e.what());
    return nullptr;
} catch (...) {
    record_error("Volna inference failed");
    return nullptr;
}

extern "C" void volna_destroy(void *handle) try {
    std::lock_guard<std::mutex> guard(engine_lock);
    last_error[0] = 0;
    if (!handle) return;
    if (handle != active) throw std::invalid_argument("Invalid Volna handle");
    delete active;
    active = nullptr;
} catch (const std::exception &e) {
    record_error(e.what());
} catch (...) {
    record_error("Failed to unload Volna");
}
