#include <jni.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

// Include the portable target and draft verifier in a single translation
// unit. prepare.py removes the desktop JSON-lines server and CLI.
static std::atomic_bool android_cancel{false};
#include "engine.cpp"

// Independent from the engine lock so that a running generation can stop
// at the next verification boundary rather than at the token limit.
extern "C" JNIEXPORT void JNICALL
Java_id_patternvo_volna_bench_Engine_interrupt(JNIEnv *, jclass) {
    android_cancel.store(true, std::memory_order_relaxed);
}

#ifdef VOLNA_ANDROID_REPACK
#include <android/log.h>
static std::atomic<int> q4_tensors{0};
extern "C" void volna_packed_q4() {
    q4_tensors.fetch_add(1, std::memory_order_relaxed);
}
#endif

namespace {
// JNI's GetStringUTFChars uses *modified* UTF-8. Encode scalar values from
// the original UTF-16 instead, so supplementary characters tokenize exactly
// as in the desktop client. Embedded NULs are not valid filesystem paths.
std::string utf8(JNIEnv *env, jstring value) {
    if (!value) throw std::invalid_argument("Expected a string");
    const jsize count = env->GetStringLength(value);
    if (count > 65536) throw std::invalid_argument("Input too long");
    const jchar *chars = env->GetStringChars(value, nullptr);
    if (!chars) throw std::bad_alloc();
    struct Release {
        JNIEnv *env;
        jstring string;
        const jchar *chars;
        ~Release() { env->ReleaseStringChars(string, chars); }
    } release{env,value,chars};
    std::string result;
    result.reserve(count);
    for (jsize i = 0; i < count; ++i) {
        uint32_t cp = chars[i];
        if (!cp) throw std::invalid_argument("Unexpected NUL");
        if (cp >= 0xd800 && cp <= 0xdbff) {
            if (++i == count || chars[i] < 0xdc00 || chars[i] > 0xdfff)
                throw std::invalid_argument("Unpaired UTF-16 surrogate");
            cp = 0x10000 + ((cp - 0xd800) << 10) + (chars[i] - 0xdc00);
        } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            throw std::invalid_argument("Unpaired UTF-16 surrogate");
        }
        if (cp <= 0x7f) result.push_back(char(cp));
        else {
            if (cp <= 0x7ff) result.push_back(char(0xc0 | (cp >> 6)));
            else {
                if (cp <= 0xffff) result.push_back(char(0xe0 | (cp >> 12)));
                else {
                    result.push_back(char(0xf0 | (cp >> 18)));
                    result.push_back(char(0x80 | ((cp >> 12) & 63)));
                }
                result.push_back(char(0x80 | ((cp >> 6) & 63)));
            }
            result.push_back(char(0x80 | (cp & 63)));
        }
    }
    return result;
}

void fail(JNIEnv *env, const char *what) noexcept {
    if (env->ExceptionCheck()) return;
    auto type = env->FindClass("java/lang/RuntimeException");
    if (type) {
        // Native static messages are ASCII or Cyrillic. Do not send
        // non-BMP byte sequences from dynamic errors as modified UTF-8.
        for (const auto *p = reinterpret_cast<const unsigned char *>(what); *p; ++p) {
            if (*p >= 0xf0) { what = "Volna native error"; break; }
        }
        env->ThrowNew(type, what);
    }
}

void require_file(const std::string &path, int64_t expected_size) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != expected_size)
        throw std::invalid_argument("Missing or unexpected LFM3 model, DFlash2 draft or shortlist");
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};
struct Engine {
    Backend backend; // must outlive the model and contexts
    Target target;
    int threads;

    Engine(const std::string &model, const std::string &draft, int n)
        : target(model.c_str(), 2048, n, 512, draft.c_str()), threads(n) {}
};

// The ggml callback slots are process-wide. Serialize all calls and give
// Java an opaque generation number, never a raw native pointer.
std::mutex gate;
std::unique_ptr<Engine> active;
jlong generation = 0;

struct Reset {
    ~Reset() {
        verifying.store(false);
        moe_verify.store(false);
        tree_parents.store(nullptr);
        tree_width.store(0);
        pending_path = nullptr;
    }
};
}

extern "C" JNIEXPORT jlong JNICALL
Java_id_patternvo_volna_bench_Engine_create(JNIEnv *env, jclass, jstring target, jstring draft,
                                           jstring ids, jint threads) try {
    std::lock_guard<std::mutex> lock(gate);
    if (active) throw std::logic_error("Volna is already running");
    android_cancel.store(false, std::memory_order_relaxed);
    if (threads < 1 || threads > 16) throw std::invalid_argument("Expected 1 to 16 threads");
    const auto model_path = utf8(env,target), draft_path = utf8(env,draft), shortlist = utf8(env,ids);
    require_file(model_path, 1049615680);
    require_file(draft_path, 231948000);
    require_file(shortlist, 98304);
    if (setenv("VOLNA_TREE","1",1) || setenv("VOLNA_DRAFT_IDS",shortlist.c_str(),1))
        throw std::runtime_error("Cannot set CPU draft profile");
#ifdef VOLNA_ANDROID_REPACK
    q4_tensors.store(0);
#endif
    auto loaded = std::make_unique<Engine>(model_path, draft_path, threads);
#ifdef VOLNA_ANDROID_REPACK
    if (q4_tensors.load() == 0) throw std::runtime_error("Android Q4_0 repack was not activated");
    __android_log_print(ANDROID_LOG_INFO, "VolnaNative", "CPU_REPACK Q4_0 only: %d tensors", q4_tensors.load());
#endif
    active = std::move(loaded);
    generation = generation == std::numeric_limits<jlong>::max() ? 1 : generation + 1;
    return generation;
} catch (const std::exception &e) {
    fail(env,e.what()); return 0;
} catch (...) {
    fail(env,"Cannot load Volna"); return 0;
}

extern "C" JNIEXPORT jstring JNICALL
Java_id_patternvo_volna_bench_Engine_generate(JNIEnv *env, jclass, jlong handle, jstring prompt,
                                             jstring plan, jint mode, jint cap, jint width) try {
    std::lock_guard<std::mutex> lock(gate);
    if (!active || handle != generation) throw std::invalid_argument("Invalid Volna handle");
    if (mode < 0 || mode > 2 || cap < 1 || cap > 1024 ||
        (width != 0 && width != 8 && width != 15))
        throw std::invalid_argument("Unexpected Volna decoding mode, length or tree width");
    const auto input = utf8(env,prompt);
    if (input.empty()) throw std::invalid_argument("Empty prompt");
    json request = {{"prompt",input}, {"max_tokens",cap}, {"mode",mode == 2 ? "tools" : "text"},
                    {"width",mode == 0 ? 1 : 80}, {"tree",mode == 1}, {"draft_width",width},
                    {"tree_cost_ratio",1.34}, {"custom",mode == 2}, {"plans",json::array()}};
    if (mode == 2) {
        const auto candidate = utf8(env,plan);
        if (candidate.empty()) throw std::invalid_argument("Wide80 requires a proposal");
        request["plans"].push_back(candidate);
    }
    Reset reset;
    const auto start = Clock::now();
    auto result = active->target.run(request);
    result["wall_ms"] = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    result["backend"] = "CPU";
    result["threads"] = active->threads;
    result["gpu_layers"] = 0;
    result["gpu_verified"] = false;
#ifdef VOLNA_ANDROID_REPACK
    result["repacked_q4_tensors"] = q4_tensors.load();
#endif
    // ASCII JSON escaping is valid JNI modified UTF-8. JSON decoders restore
    // non-BMP characters from the UTF-16 surrogate escapes.
    const auto ascii = result.dump(-1, ' ', true, json::error_handler_t::replace);
    return env->NewStringUTF(ascii.c_str());
} catch (const std::exception &e) {
    fail(env,e.what()); return nullptr;
} catch (...) {
    fail(env,"Volna inference failed"); return nullptr;
}

extern "C" JNIEXPORT void JNICALL
Java_id_patternvo_volna_bench_Engine_destroy(JNIEnv *env, jclass, jlong handle) try {
    std::lock_guard<std::mutex> lock(gate);
    if (!handle) return;
    if (!active || handle != generation) throw std::invalid_argument("Invalid Volna handle");
    active.reset();
} catch (const std::exception &e) {
    fail(env,e.what());
} catch (...) {
    fail(env,"Cannot release Volna");
}
