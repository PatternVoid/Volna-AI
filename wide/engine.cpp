// Local JSON-lines worker. Linked against the same pinned release as the chat.
#include "verify.h"
#include "llama-cpp.h"
#include "draft.h"
#include "direct.h"
#include <memory>
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#ifdef __APPLE__
// The Accelerate umbrella also imports Carbon's global type "wide".
#include <vecLib/vDSP.h>
#endif
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#ifdef VOLNA_MEDIA
#include "media.h"
#endif

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using wide::Tokens;
#ifdef VOLNA_SHARED_BUILD
extern "C" const float * volna_take_logits();
#endif
#if defined(VOLNA_X86_CPU) && defined(VOLNA_TREE_BUILD)
extern "C" bool volna_cpu_raw_head(llama_model *);
#endif

// ggml can encode on several threads. There is one sequence, and reading
// logits synchronizes a batch before this state changes for the next one.
static std::atomic<bool> verifying{false};
extern "C" bool volna_is_verifying() { return verifying.load(std::memory_order_relaxed); }
#ifdef VOLNA_SOLO_BUILD
// Only an ordinary one-token target step. Excludes prompt loading, control
// replay, speculative subtrees and draft graphs, even if they have one row.
static std::atomic<bool> single_decode{false};
extern "C" bool volna_single_decode() { return single_decode.load(std::memory_order_relaxed); }
#endif
static std::atomic<bool> moe_verify{false};
extern "C" bool volna_moe_verify() { return moe_verify.load(std::memory_order_relaxed); }

// One model process serves one sequence. Publish immutable indices until the
// synchronous readback; ggml may encode Metal operations on helper threads.
static std::atomic<const int32_t *> tree_parents{nullptr};
static std::atomic<int> tree_width{0};
extern "C" int volna_tree_width() { return tree_width.load(); }
static thread_local const Tokens * pending_path = nullptr;
#ifdef VOLNA_FLOW_BUILD
static thread_local bool flow_target = false, flow_inject = false;
extern "C" bool volna_flow_inject() { return flow_inject; }
extern "C" bool volna_flow_target() { return flow_target; }
extern "C" bool volna_flow_prune(llama_context * ctx, int base, const Tokens * path) {
    if (!path || path->empty() || path->size() > 8 || pending_path || tree_width.load()) return false;
    tree_width.store(8);
    pending_path = path;
    const int next = base + int(path->size());
    auto memory = llama_get_memory(ctx);
    const bool ok = llama_memory_seq_rm(memory, 0, next, -1);
    pending_path = nullptr;
    tree_width.store(0);
    return ok && llama_memory_seq_pos_max(memory, 0) == next - 1;
}
#endif
#ifdef VOLNA_RECHECK_BUILD
// One request at a time. llama constructs the graph on the calling thread,
// but the Metal backend can encode the operations on several threads.
static thread_local bool control_graph = false;
static std::atomic<bool> control_vectors{false};
extern "C" bool volna_control_vectors() { return control_vectors.load(); }
#endif
extern "C" const int32_t * volna_tree_parents() { return tree_parents.load(); }
extern "C" const int32_t * volna_tree_path(int * length) {
    if (!pending_path) return nullptr;
    *length = int(pending_path->size());
    return pending_path->data();
}
extern "C" bool volna_tree_graph() {
#ifdef VOLNA_RECHECK_BUILD
    if (control_graph) return false;
#endif
#ifdef VOLNA_TREE_BUILD
    static const char * opt = std::getenv("VOLNA_TREE");
    return opt && std::strcmp(opt, "1") == 0;
#else
    return false;
#endif
}

class Target : public wide::TreeTarget {
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;
    const llama_vocab * vocab;
    int n_vocab;
    Clock::time_point first;
    std::unique_ptr<wide::DFlash> draft;
    std::unique_ptr<wide::Direct> direct;
    bool steering = false;
#ifdef VOLNA_MEDIA
    std::unique_ptr<wide::Media> media;
#endif
    bool use_draft = false;
    bool enable_custom = true;
    bool moe = false;
    const float * dense_logits = nullptr;
    int last_tree_width = 0;
#ifdef VOLNA_FLOW_BUILD
    int overlap_limit = 0;
    unsigned provisional_rows = 0;
    vDSP_Length provisional_index[8] = {};
#endif
    double adaptive_cost = 0;
    bool trace = false;
    json decisions;
#ifdef __APPLE__
    // Scalar decode and tree verification can rank nearly tied tokens
    // differently. A second KV state shares immutable weights only. Build
    // the prefix lazily so ordinary decisions never run a second model.
    bool close_enabled = false, close_active = false;
    llama_context_params close_params = {};
    llama_context_ptr close_ctx;
    llama_batch_ext_ptr close_batch;
    Tokens close_prompt, close_ids;
    size_t close_cursor = 0;
    int close_checks = 0, close_changes = 0;
    double close_ms = 0;
    int close_width = 1, close_batches = 0, close_vectors = 0;
    bool audit_close = false, close_replay = false;
    size_t close_diffs = 0, close_floats = 0;

    const float * close_run(int width, std::vector<float> * audit = nullptr) {
        if (!close_ctx) {
            close_ctx.reset(llama_init_from_model(model.get(), close_params));
            if (!close_ctx) throw std::runtime_error("Не удалось создать контрольный контекст.");
            close_batch.reset(llama_batch_ext_init(close_ctx.get()));
            if (!close_batch) throw std::runtime_error("Не удалось создать контрольный пакет.");
        }
        auto feed = [&](const llama_token * ids, int count, int pos, bool outputs=false) {
            llama_batch_ext_clear(close_batch.get());
            for (int j=0; j<count; ++j) {
                llama_pos at = pos+j;
                const int i = llama_batch_ext_add_token(close_batch.get(), 0, ids[j]);
                if (i<0 || !llama_batch_ext_set_pos(close_batch.get(), i, &at) ||
                    !llama_batch_ext_set_output_logits(close_batch.get(), i, outputs || j+1==count)) {
                    throw std::runtime_error("Ошибка контрольного пакета.");
                }
            }
#ifdef VOLNA_RECHECK_BUILD
            struct Dispatch {
                explicit Dispatch(bool batch) { control_vectors.store(batch); }
                ~Dispatch() { control_vectors.store(false); }
            } dispatch(outputs && count > 1);
#endif
            if (llama_process(close_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, close_batch.get()))
                throw std::runtime_error("Ошибка контрольного прохода.");
            const float * row = llama_get_logits_ith(close_ctx.get(), -1);
            if (!row) throw std::runtime_error("Нет контрольных логитов.");
            return row;
        };
        const float * row = nullptr;
        if (!close_cursor) {
            llama_memory_clear(llama_get_memory(close_ctx.get()), false);
            const int step = int(llama_n_ubatch(close_ctx.get()));
            for (int i=0; i<int(close_prompt.size()); i+=step)
                row = feed(close_prompt.data()+i, std::min(step, int(close_prompt.size())-i), i);
        } else {
            row = llama_get_logits_ith(close_ctx.get(), -1);
        }
        auto check = [&](const float * row, size_t cursor) {
            float best;
            vDSP_Length index;
            if (!row) throw std::runtime_error("Нет контрольного префикса.");
            vDSP_maxvi(row,1,&best,&index,n_vocab);
            if (!std::isfinite(best) || int(index)!=close_ids[cursor])
                throw std::runtime_error("Префикс разошёлся с контрольной генерацией.");
        };
        // The prefix is already known. Check every position against its own
        // causal logits. Never reuse a tree KV slot in the greedy context.
        while (close_cursor < close_ids.size()) {
            check(row, close_cursor);
            const int pos = int(close_prompt.size()+close_cursor);
            const int n = std::min({width, int(close_ids.size()-close_cursor), 256-pos%256});
            row = feed(&close_ids[close_cursor], n, pos, true);
            if (n>1) { ++close_batches; close_vectors += n; }
            for (int i=0; i<n; ++i) {
                const float * scores = i+1==n ? row : llama_get_logits_ith(close_ctx.get(), i);
                if (!scores) throw std::runtime_error("Нет строки контрольного пакета.");
                if (i+1<n) check(scores,close_cursor+i+1);
                if (audit) {
                    if (width==1) audit->insert(audit->end(), scores, scores+n_vocab);
                    else {
                        const float * ref = audit->data() + (close_cursor+i)*n_vocab;
                        close_floats += n_vocab;
                        if (std::memcmp(scores,ref,n_vocab*sizeof(float))) {
                            for (int j=0; j<n_vocab; ++j)
                                close_diffs += std::memcmp(scores+j,ref+j,sizeof(float))!=0;
                        }
                    }
                }
            }
            close_cursor += n;
        }
        return row;
    }

    const float * close_logits() {
#ifdef VOLNA_RECHECK_BUILD
        struct Scope {
            Scope() { control_graph = true; }
            ~Scope() { control_graph = false; }
        } scope;
        if (audit_close && close_width>1 && close_ids.size()<=512) {
            std::vector<float> reference;
            reference.reserve(close_ids.size()*n_vocab);
            close_cursor = 0;
            close_run(1, &reference);
            close_cursor = 0;
            return close_run(close_width, &reference);
        }
#endif
        return close_run(close_width);
    }
#endif

    void process(const llama_token * ids, int count, int pos, bool all_rows) {
#ifdef VOLNA_FLOW_BUILD
        // A penultimate pass can skip commit_path altogether. Never let a
        // trailing single-token step overwrite features still being read.
        provisional_rows = 0;
        if (draft) draft->finish_stage();
#endif
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            llama_pos at = pos + i;
            int index = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &at) ||
                !llama_batch_ext_set_output_logits(batch.get(), index, all_rows || i == count - 1)) {
                throw std::runtime_error("Не удалось заполнить пакет модели.");
            }
        }
#ifdef VOLNA_SOLO_BUILD
        struct SingleStep {
            explicit SingleStep(bool active) { single_decode.store(active, std::memory_order_relaxed); }
            ~SingleStep() { single_decode.store(false, std::memory_order_relaxed); }
        } single(all_rows && count == 1 && !tree_parents.load() && !moe);
#endif
        verifying.store(all_rows && enable_custom, std::memory_order_relaxed);
        moe_verify.store(all_rows && moe, std::memory_order_relaxed);
#ifdef VOLNA_FLOW_BUILD
        const bool stage = all_rows && count == 8 && use_draft && tree_parents.load() && draft->can_stage(pos);
        const bool queue = stage && draft->pipeline() > 1;
        struct ResetPhase {
            ~ResetPhase() { flow_target = flow_inject = false; }
        } phases;
        flow_target = queue;
#endif
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
#ifdef VOLNA_FLOW_BUILD
        flow_target = false;
        // DFlash2's decode resets the thread-local pointer. Save it now but do
        // not dereference until the verifier completes. The pools are disjoint.
        const float * saved = nullptr;
        if (!rc && queue) {
            saved = volna_take_logits();
            flow_inject = true;
            draft->stage(pos);
            flow_inject = false;
        }
#endif
        // Scope the custom projections to the target, including the GPU sync.
        dense_logits = !rc && all_rows ? llama_get_logits(ctx.get()) : nullptr;
#ifdef VOLNA_SHARED_BUILD
        // The preceding read synchronizes the queue. Rows are consumed
        // before any subsequent target call can recycle this allocation.
        if (const float * shared = volna_take_logits(); !rc && all_rows && shared) dense_logits = shared;
#endif
#ifdef VOLNA_FLOW_BUILD
        if (saved) dense_logits = saved;
        if (!rc && stage && !queue) draft->stage(pos);
#endif
        verifying.store(false, std::memory_order_relaxed);
        moe_verify.store(false, std::memory_order_relaxed);
        if (rc != 0) {
            throw std::runtime_error("Ошибка вычисления модели.");
        }
    }

    Tokens tokenize(const std::string & text) const {
        if (text.size() > 65536) throw std::invalid_argument("Слишком длинный текст.");
        Tokens ids(text.size() + 8);
        int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, true);
        if (n < 0) throw std::runtime_error("Ошибка токенизации.");
        ids.resize(n);
        return ids;
    }

    std::string render(const Tokens & ids) const {
        std::string text;
        for (auto id : ids) {
            if (is_end(id)) break;
            char buf[512];
            int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (n < 0) throw std::runtime_error("Ошибка преобразования токена.");
            text.append(buf, n);
        }
        return text;
    }

public:
    Target(const char * file, int context, int threads, int ubatch, const char * draft_file) {
        if (context < 512 || threads < 1 || ubatch <= wide::max_width || ubatch > 512) {
            throw std::invalid_argument("Неверные параметры движка.");
        }
#if defined(__APPLE__) || defined(GGML_USE_CUDA)
        // Fail closed when a requested GPU backend has no usable device.
#ifdef __APPLE__
        constexpr auto backend = "MTL";
#else
        constexpr auto backend = "CUDA";
#endif
        auto * reg = ggml_backend_reg_by_name(backend);
        if (!reg || !ggml_backend_reg_dev_count(reg)) {
            throw std::runtime_error(std::string("Нет доступного устройства ") + backend);
        }
        const auto gpu = ggml_backend_reg_dev_get(reg, 0);
        std::cerr << "VOLNA_GPU " << ggml_backend_dev_description(gpu) << std::endl;
#endif
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        model.reset(llama_model_load_from_file(file, mp));
        if (!model) throw std::runtime_error("Не удалось загрузить основную модель.");
#if defined(VOLNA_X86_CPU) && defined(VOLNA_TREE_BUILD)
        const char * head = std::getenv("VOLNA_CPU_HEAD4");
        if (draft_file && head && (!std::strcmp(head, "check") || !std::strcmp(head, "1")) &&
            !volna_cpu_raw_head(model.get()))
            throw std::runtime_error("Нет доступной исходной матрицы Q6_K для CPU.");
#endif
        char arch[64] = {};
        moe = llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
              std::string(arch) == "lfm2moe";
        vocab = llama_model_get_vocab(model.get());
        n_vocab = llama_vocab_n_tokens(vocab);
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_batch = 512;
        cp.n_ubatch = ubatch;
        cp.n_seq_max = 1;
#if defined(VOLNA_TREE_BUILD) && !defined(__APPLE__)
        // CPU Flash Attention accumulates V in column order. After a fork,
        // read the surviving keys in logical order through ggml's row list.
        cp.kv_unified = volna_tree_graph();
#endif
        cp.n_rs_seq = wide::max_width - 1;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = wide::max_width;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx || !llama_get_causal_attn(ctx.get()) || llama_n_ubatch(ctx.get()) <= wide::max_width ||
            (volna_tree_graph() && llama_n_rs_seq(ctx.get()) < 7)) {
            throw std::runtime_error("Нужна каузальная модель с пакетом больше 80 токенов и поддержкой отката дерева.");
        }
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw std::runtime_error("Недостаточно памяти.");
        if (std::getenv("VOLNA_DIRECT")) {
            if (std::string(arch) != "lfm3")
                throw std::invalid_argument("Профиль Direct доступен только для LFM3.");
            direct = std::make_unique<wide::Direct>();
            direct->measure(ctx.get(), [&](const std::string & text) {
                const auto ids = tokenize(text);
                if (ids.empty() || ids.size() > llama_n_ubatch(ctx.get()))
                    throw std::runtime_error("Для профиля LFM3 нужен больший микропакет.");
                process(ids.data(), int(ids.size()), 0, false);
                return ids.size();
            });
            std::cerr << "VOLNA_DIRECT ready" << std::endl;
        }
        cp.kv_unified = false;
        if (draft_file) draft = std::make_unique<wide::DFlash>(draft_file, ctx.get(), cp);
#ifdef __APPLE__
        if (const auto * flag = std::getenv("VOLNA_CLOSE"); draft && flag && std::strcmp(flag,"1")==0) {
            if (std::string(arch)!="lfm3" || direct || std::getenv("VOLNA_MMPROJ"))
                throw std::invalid_argument("VOLNA_CLOSE requires text-only LFM3");
            close_enabled = true;
            close_params = cp;
#ifdef VOLNA_RECHECK_BUILD
            const char * mode = std::getenv("VOLNA_RECHECK");
            if (mode && !std::strcmp(mode,"1")) {
                close_width = 16;
                if (const char * light = std::getenv("VOLNA_RECHECK_LEAN"); light && !std::strcmp(light,"1")) {
                    // This context only moves forward. It never trims a tree,
                    // and the prompt requests just one output per microbatch.
                    close_params.n_rs_seq = 0;
                    close_params.n_outputs_max = close_params.n_outputs_max_per_seq = close_width;
                    std::fprintf(stderr, "VOLNA_RECHECK_LEAN active\n");
                }
                const char * audit = std::getenv("VOLNA_RECHECK_AUDIT");
                audit_close = audit && !std::strcmp(audit,"1");
                std::fprintf(stderr, "VOLNA_RECHECK active width=%d\n", close_width);
            }
#endif
        }
        if (const auto * flag = std::getenv("VOLNA_ADAPT"); draft && flag && std::strcmp(flag, "1")==0) {
            if (std::string(arch)!="lfm3" || !volna_tree_graph() || llama_n_rs_seq(ctx.get())<14)
                throw std::invalid_argument("VOLNA_ADAPT requires LFM3 tree support");
            adaptive_cost=1.26;
            if (const auto * val=std::getenv("VOLNA_ADAPT_COST")) {
                char * end=nullptr;
                adaptive_cost=std::strtod(val,&end);
                if (*end || !(adaptive_cost>1.0 && adaptive_cost<=2.0))
                    throw std::invalid_argument("VOLNA_ADAPT_COST");
            }
            std::cerr<<"VOLNA_ADAPT active "<<adaptive_cost<<std::endl;
        }
#endif
#ifdef VOLNA_MEDIA
        if (const char * proj = std::getenv("VOLNA_MMPROJ")) {
            if (std::string(arch) != "lfm3")
                throw std::invalid_argument("Медиа поддерживаются только для LFM3.");
            media = std::make_unique<wide::Media>(proj, model.get(), gpu, threads);
        }
#endif
    }

#ifdef VOLNA_CAPTURE
    // Offline calibration only. One short, complete prompt per line. No KV reuse.
    void capture(bool logits, bool for_draft) {
        if (draft || direct || llama_model_n_layer(model.get()) != 24 ||
                llama_model_n_embd(model.get()) != 2048 || n_vocab != 128000)
            throw std::invalid_argument("Expected an unmodified LFM3 inference configuration");
        std::vector<int> layers;
        if (for_draft) layers = {3,7,11,19,23};
        else for (int i=0; i<24; ++i) layers.push_back(i);
        if (!logits) for (int i : layers) llama_set_embeddings_layer_inp(ctx.get(), i, true);
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto ids = tokenize(json::parse(line).get<std::string>());
            if (ids.empty() || ids.size() > llama_n_ubatch(ctx.get()))
                throw std::runtime_error("Calibration input must fit a single batch");
            llama_memory_clear(llama_get_memory(ctx.get()), false);
            process(ids.data(), int(ids.size()), 0, false);
            llama_synchronize(ctx.get());
            if (logits) {
                const float * row = llama_get_logits_ith(ctx.get(), -1);
                if (!row) throw std::runtime_error("Missing logits");
                std::cout.write(reinterpret_cast<const char *>(row), n_vocab * sizeof(float));
            } else {
                // Index 0 is the embedding. The remaining rows are outputs
                // of blocks 0..22. b13368 does not expose input to block 24.
                const size_t window = for_draft ? 12 : 1;
                if (ids.size() < window) throw std::runtime_error("Short draft calibration prefix");
                for (int i : layers) {
                    const float * rows = llama_get_embeddings_layer_inp(ctx.get(), i);
                    if (!rows) throw std::runtime_error("Missing residual");
                    const float * row = rows + (ids.size() - window) * 2048;
                    std::cout.write(reinterpret_cast<const char *>(row), window * 2048 * sizeof(float));
                }
            }
            if (!std::cout) throw std::runtime_error("Failed to write calibration data");
        }
    }
#endif

    bool is_end(llama_token id) const { return llama_vocab_is_eog(vocab, id); }

    llama_token argmax(int row) {
        const float * logits = row >= 0 && dense_logits ? dense_logits + size_t(row) * n_vocab
                                                        : llama_get_logits_ith(ctx.get(), row);
        if (!logits) throw std::runtime_error("Отсутствует строка логитов.");
#ifdef VOLNA_PROFILE_HOST
        wide::HostTimer timer{wide::host_times.argmax};
#endif
#ifdef __APPLE__
        float best;
        vDSP_Length index;
#ifdef VOLNA_FLOW_BUILD
        if (row >= 0 && row < 8 && (provisional_rows & (1u << row))) {
            index = provisional_index[row];
            best = logits[index];
        } else
#endif
        vDSP_maxvi(logits, 1, &best, &index, n_vocab);
        if (close_active && !close_replay) {
            if (row >= 0) {
                float left = -INFINITY, right = -INFINITY;
                if (index) vDSP_maxv(logits,1,&left,index);
                if (index+1 < size_t(n_vocab)) vDSP_maxv(logits+index+1,1,&right,n_vocab-index-1);
                if (best - std::max(left,right) <= 0.002f ||
                    (audit_close && close_ids.size()%64==0)) {
                    const auto t0 = Clock::now();
                    const auto proposed = index;
                    logits = close_logits();
                    vDSP_maxvi(logits,1,&best,&index,n_vocab);
                    ++close_checks;
                    close_changes += proposed != index;
                    close_ms += std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                }
            }
            close_ids.push_back(llama_token(index));
        }
#ifdef VOLNA_MEDIA
        if (media && media->blocked(int(index))) {
            index = 0;
            for (int i = 1; i < n_vocab; ++i)
                if (!media->blocked(i) && logits[i] > logits[index]) index = i;
        }
#endif
#else
        const auto index = std::max_element(logits, logits + n_vocab) - logits;
#endif
        if (!std::isfinite(logits[index])) throw std::runtime_error("Некорректное значение логитов.");
        if (trace) {
            // Diagnostic requests only. Keep the original argmax and never feed
            // reference output IDs back into either context.
            int second = index == 0 ? 1 : 0;
            for (int i = 0; i < n_vocab; ++i) {
#ifdef VOLNA_MEDIA
                if (media && media->blocked(i)) continue;
#endif
                if (i != int(index) && logits[i] > logits[second]) second = i;
            }
            decisions.push_back({{"row",row}, {"id",index}, {"logit",logits[index]},
                                 {"second_id",second}, {"second_logit",logits[second]},
                                 {"margin",logits[index]-logits[second]}});
        }
        return llama_token(index);
    }

    llama_token prefill(const Tokens & ids) {
#ifdef __APPLE__
        // A failed rollback rebuilds the target KV from the prompt and the
        // completed response prefix. Preserve the original scalar history.
        close_replay = close_active && first != Clock::time_point{};
        if (close_replay) {
            if (close_ids.empty() || ids.size()+1 != close_prompt.size()+close_ids.size() ||
                !std::equal(close_prompt.begin(),close_prompt.end(),ids.begin()) ||
                !std::equal(close_ids.begin(),close_ids.end()-1,ids.begin()+close_prompt.size()))
                throw std::runtime_error("Несогласованная история при повторе префикса.");
        } else if (close_active) {
            close_prompt = ids;
            close_ids.clear();
            close_cursor = 0;
        }
#endif
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        if (use_draft) draft->reset();
        const int step = int(llama_n_ubatch(ctx.get()));
        auto feed = [&](const llama_token * text, int length, int base) {
            for (int pos = 0; pos < length; pos += step) {
                const int n = std::min(step, length - pos);
                process(text + pos, n, base + pos, false);
                if (use_draft) {
                    llama_synchronize(ctx.get());
                    draft->commit(base + pos, n);
                }
            }
        };
        int offset = 0;
#ifdef VOLNA_MEDIA
        if (media) {
            media->prefill(ctx.get(), use_draft ? draft.get() : nullptr, step, feed);
            offset = media->prefix_positions;
        }
#endif
        feed(ids.data(), int(ids.size()), offset);
        const auto id = argmax(-1);
#ifdef __APPLE__
        if (close_replay && id != close_ids.back())
            throw std::runtime_error("Повтор префикса изменил подтверждённый токен.");
        close_replay = false;
#endif
        if (first == Clock::time_point{}) first = Clock::now();
        return id;
    }

    void decode(const Tokens & input, int base) {
        process(input.data(), int(input.size()), base, true);
    }

    void decode_tree(const wide::Tree & tree, int base) override {
        struct Scope {
            explicit Scope(const Tokens & parents) {
                tree_width.store(int(parents.size()));
                tree_parents.store(parents.data());
            }
            ~Scope() { tree_parents.store(nullptr); tree_width.store(0); }
        };
        last_tree_width = int(tree.tokens.size());
        {
            Scope scoped(tree.parent);
            decode(tree.tokens, base);
        }
#ifdef VOLNA_FLOW_BUILD
        // Only the maximum is needed to guess the next anchor. Do this
        // once per visited row. The target's runner-up scans, near-tie
        // replay and KV rollback can now run while the next DFlash graph
        // executes. Unvisited siblings remain available if replay redirects.
        if (overlap_limit && dense_logits && last_tree_width == 8 && draft->may_launch()) {
            Tokens path;
            path.reserve(8);
            for (int node = 0; node < 8;) {
                path.push_back(node);
                float best;
                auto & index = provisional_index[node];
                vDSP_maxvi(dense_logits + size_t(node) * n_vocab, 1, &best, &index, n_vocab);
                if (!std::isfinite(best) || index >= size_t(n_vocab)) break;
                provisional_rows |= 1u << node;
                const int token = int(index);
                if (is_end(token) || int(close_ids.size()+path.size())+8 > overlap_limit) break;
                int child = node + 1;
                while (child < 8 && (tree.parent[child] != node || tree.tokens[child] != token)) ++child;
                if (child == 8) draft->launch(base, path, token);
                node = child;
            }
        }
#endif
    }

    bool trim_tree(int base, const Tokens & path) override {
        struct Scope {
            Scope(const Tokens & path, int width) { tree_width.store(width); pending_path = &path; }
            ~Scope() { pending_path = nullptr; tree_width.store(0); }
        } scoped(path, last_tree_width);
        return trim(base + int(path.size()));
    }

    bool trim(int next) {
        auto mem = llama_get_memory(ctx.get());
        return llama_memory_seq_rm(mem, 0, next, -1) && llama_memory_seq_pos_max(mem, 0) == next - 1;
    }

    json run(const json & req) {
        first = {};
        trace = req.value("trace", false);
        if (trace) decisions = json::array();
        auto start = Clock::now();
        const bool retry = req.value("direct_retry", false);
        if (retry && (!direct || req.value("mode","tools") == "tools" || req.contains("prompt_ids")))
            throw std::invalid_argument("Профиль Direct доступен только для свободных ответов.");
        if (retry != steering) {
            direct->apply(ctx.get(), retry);
            steering = retry;
        }
        Tokens prompt;
        int prefix = 0;
        const int limit = req.at("max_tokens").get<int>();
        if (limit < 1 || limit > 1024) throw std::invalid_argument("Недопустимая длина ответа.");
#ifdef VOLNA_MEDIA
        if (media) {
            if (req.contains("prompt_ids") || req.value("mode", "tools") == "tools")
                throw std::invalid_argument("Для медиа нужен обычный вопрос без готовых ID.");
            prompt = media->prepare(req.at("prompt").get<std::string>(),
                                    req.at("media").get<std::vector<std::string>>(),
                                    int(llama_n_ctx(ctx.get())) - limit, req.value("cache_media", false),
                                    req.value("refresh_media", false));
            prefix = media->prefix_positions;
        } else
#endif
        if (req.contains("media")) {
            throw std::invalid_argument("Запустите движок с энкодером медиа.");
        } else
        if (req.at("prompt").is_null()) {
            // The long-context archive contains pre-tokenized inputs only.
            // This worker path is unavailable to the HTTP text interface.
            const auto & ids = req.at("prompt_ids");
            if (req.value("mode", "tools") == "tools" || !ids.is_array() || ids.empty() ||
                ids.size() > llama_n_ctx(ctx.get())) throw std::invalid_argument("Неверный массив входных ID.");
            prompt.reserve(ids.size());
            for (const auto & id : ids) {
                if (!id.is_number_unsigned() || id.get<uint64_t>() >= uint64_t(n_vocab)) {
                    throw std::invalid_argument("Входной ID вне словаря модели.");
                }
                prompt.push_back(id.get<llama_token>());
            }
            start = Clock::now();
        } else {
            prompt = tokenize(req.at("prompt").get<std::string>());
        }
        if (!req.at("prompt").is_null() && req.contains("prompt_ids")) {
            // Match the M4 protocol. Check the tokenizer before timing and
            // never feed unvalidated external IDs to the model.
            auto supplied = req.at("prompt_ids").get<Tokens>();
            if (supplied != prompt) throw std::invalid_argument("Расхождение токенов входа с планом M4.");
            prompt.swap(supplied);
            start = Clock::now();
        }
        const int width = req.at("width").get<int>();
        if (prefix + prompt.size() + limit > llama_n_ctx(ctx.get())) {
            throw std::invalid_argument("Запрос и ответ не помещаются в контекст. Сократите текст.");
        }
        const auto kind = req.value("mode", "tools");
        if (kind != "tools" && kind != "text" && kind != "code") throw std::invalid_argument("Неизвестный режим.");
        const auto mode = kind == "tools" ? wide::Mode::tools : kind == "code" ? wide::Mode::code : wide::Mode::text;
        const int draft_width = req.value("draft_width", 8);
        use_draft = draft && width > 1 && mode != wide::Mode::tools;
        enable_custom = req.value("custom", true) && width > 1;
        std::vector<Tokens> plans;
        if (width > 1 && mode == wide::Mode::tools) {
            const auto & hints = req.at("plans");
            if (!hints.is_array() || hints.size() > 6) throw std::invalid_argument("Слишком много гипотез.");
            for (const auto & s : hints) plans.push_back(tokenize(s.get<std::string>()));
        }
        const bool tree = req.value("tree", false) && use_draft && width >= 8;
#ifdef __APPLE__
        close_active = close_enabled && tree;
#ifdef VOLNA_FLOW_BUILD
        overlap_limit = close_active && draft->overlap_enabled() && !trace ? limit : 0;
        if (draft) draft->launched = draft->reused = draft->repaired = 0;
#endif
        if (close_active) {
            close_checks = close_changes = 0;
            close_batches = close_vectors = 0;
            close_diffs = close_floats = 0;
            close_ms = 0;
            static const int logged = std::fprintf(stderr,"VOLNA_CLOSE active\n");
            (void)logged;
        }
#endif
        if (tree && !volna_tree_graph()) throw std::invalid_argument("Для дерева нужна сборка Wide.");
#if defined(__APPLE__) || defined(VOLNA_X86_CPU)
        if (tree && draft_width != 8 && llama_n_rs_seq(ctx.get()) < 14)
            throw std::invalid_argument("Недостаточно снимков состояния для дерева на 15 позиций.");
#else
        if (tree && draft_width != 8) throw std::invalid_argument("Для дерева на 15 позиций нужна сборка Metal или x86-64 CPU.");
#endif
        const double relative_cost = req.value("tree_cost_ratio", 1.12);
        // Keep free-form MoE lookup runs on the same projection and attention
        // paths as tree verification. A long speculative copy can change the
        // routed experts even if only the very first row is committed.
        const int check_width = moe && mode != wide::Mode::tools ? std::min(width, 16) : width;
        bool cancelled = false;
        std::function<bool(const Tokens &)> cancel;
        if (direct && !retry && mode != wide::Mode::tools && !req.contains("prompt_ids") &&
            req.value("direct_preview", false)) {
            // The Python owner alone decides whether a retry is appropriate.
            // Never truncate a regular answer or change its width to probe it.
            cancel = [this, &cancelled, next = size_t(29)](const Tokens & ids) mutable {
                if (ids.size() < next || next > 96) return false;
                next = ids.size() + 10;
                const auto text = render(ids);
                const auto at = text.find_first_not_of(" \t\r\n*");
                if (at == std::string::npos) return false;
                const unsigned char c = text[at];
                if (c != 0xd0 && c != 0xd1 && c != 'I' && c != 'i' && c != 'S' && c != 's') {
                    next = 97;
                    return false;
                }
                if (text.size() < 160) return false;
                std::cout << json({{"direct_preview",text}}).dump(-1, ' ', false,
                               json::error_handler_t::replace) << std::endl;
                std::string line;
                if (!std::getline(std::cin, line)) throw std::runtime_error("Нет решения Direct.");
                const auto decision = json::parse(line);
                cancelled = decision.at("cancel").get<bool>();
                if (!decision.at("observe").get<bool>()) next = 97;
                return cancelled;
            };
        }
        const bool guard = tree && draft_width == 8 && draft->guarded();
        const double adaptive = tree && draft_width == 8 ? adaptive_cost : 0.0;
#ifdef VOLNA_FLOW_BUILD
        struct Drain {
            wide::DFlash * ptr;
            ~Drain() { if (ptr) ptr->drain(); }
        } drain{draft.get()};
#endif
        const char * next_flag = std::getenv("VOLNA_OMNI_NEXT");
        if (next_flag && std::strcmp(next_flag,"0") && std::strcmp(next_flag,"1"))
            throw std::invalid_argument("VOLNA_OMNI_NEXT");
        const bool omni_next = next_flag && !std::strcmp(next_flag,"1");
        int spark_copy = omni_next ? 2 : 0;
        if (omni_next) {
            const char * copy = std::getenv("VOLNA_SPARK_COPY");
            if ((copy && std::strcmp(copy,"2")) || !guard || !draft->mix_mode() || prefix ||
                mode != wide::Mode::text || std::getenv("VOLNA_MMPROJ"))
                throw std::invalid_argument("VOLNA_OMNI_NEXT requires text-only Spark with copy=2");
            static const int log = std::fprintf(stderr,"VOLNA_OMNI_NEXT active 1\n");
            (void)log;
        }
        if (const char * env = std::getenv("VOLNA_SPARK_COPY"); env && *env && std::strcmp(env, "0")) {
            if (env[1] || env[0] < '1' || env[0] > '5') throw std::invalid_argument("VOLNA_SPARK_COPY");
            spark_copy = env[0] - '0';
        }
        if (spark_copy) {
            static const int log = std::fprintf(stderr, "VOLNA_SPARK_COPY active %d\n", spark_copy);
            (void)log;
        }
        auto reply = wide::generate(*this, prompt, plans, check_width, limit, mode, use_draft ? draft.get() : nullptr,
                                    draft_width == 0 && !tree ? 8 : draft_width, tree ? this : nullptr,
                                    relative_cost, prefix, cancel, guard, adaptive, spark_copy, omni_next);
#ifdef VOLNA_FLOW_BUILD
        if (draft) draft->finish_stage();
#endif
        const auto finish = Clock::now();
        using ms = std::chrono::duration<double, std::milli>;
        const double decode = ms(finish - first).count();
        json passes = json::array();
        for (const auto & p : reply.passes) {
            passes.push_back({{"width",p.width}, {"accepted",p.accepted}, {"emitted",p.emitted},
                              {"elapsed_ms",p.elapsed_ms}, {"source",p.source}, {"draft_ms",p.draft_ms},
                              {"candidate_ms",p.candidate_ms}, {"cache_ms",p.cache_ms}});
            if (p.omni_gap) passes.back()["omni_gap"] = true;
            if (!p.parents.empty()) {
                passes.back()["parents"] = p.parents;
                passes.back()["path"] = p.path;
            }
        }
        json result = {{"text",render(reply.tokens)}, {"tokens",reply.tokens}, {"prompt_tokens",prefix + prompt.size()},
                {"prompt_ids",prompt},
                {"ttft_ms",ms(first-start).count()}, {"total_ms",ms(finish-start).count()},
                {"decode_tps",decode > 0 ? 1000.0*(reply.tokens.size()-1)/decode : 0.0},
                {"tree",tree}, {"tree_cost_ratio",relative_cost}, {"proposals",plans.size()}, {"mode",kind}, {"draft_width",use_draft ? draft_width : 0}, {"replays",reply.replays}, {"passes",passes},
                {"stop",is_end(reply.tokens.back()) ? "eos" : "limit"}};
        if (spark_copy) result["spark_copy"] = spark_copy;
#ifdef VOLNA_FLOW_BUILD
        if (overlap_limit) result["overlap"] = {{"launched",draft->launched},
            {"reused",draft->reused},{"repaired",draft->repaired}};
#endif
        if (omni_next) result["omni_next"] = {{"probes",reply.omni.probes},{"hits",reply.omni.hits},
            {"gap_probes",reply.omni.gap_probes},{"gap_hits",reply.omni.gap_hits},{"retired",reply.omni.retired}};
        if (guard) result["spark_guard"] = true;
        if (guard && adaptive > 0 && draft->mix_mode()) {
            result["spark_mix"] = draft->mix_mode();
            std::string coverage;
            coverage.reserve(reply.tokens.size());
            for (int id : reply.tokens) coverage += draft->covered(id) ? '1' : '0';
            result["spark_coverage"] = std::move(coverage);
        }
        if (reply.hybrid_passes)
            result["hybrid"] = {{"passes",reply.hybrid_passes},{"nodes",reply.hybrid_nodes},{"hits",reply.hybrid_hits}};
#ifdef __APPLE__
        if (close_active) result["close"] = {{"checks",close_checks},{"changes",close_changes},{"ms",close_ms}};
        if (close_active && close_width>1) {
            result["close"]["batches"] = close_batches;
            result["close"]["vectors"] = close_vectors;
            if (audit_close) {
                result["close"]["floats"] = close_floats;
                result["close"]["diffs"] = close_diffs;
            }
        }
#endif
        if (adaptive > 0) result["adaptive_cost"] = adaptive;
#ifdef VOLNA_PROFILE_HOST
        result["host_ms"] = {{"lookup",wide::host_times.lookup}, {"selection",wide::host_times.selection},
                             {"argmax",wide::host_times.argmax}};
#endif
        if (trace) result["decisions"] = std::move(decisions);
#ifdef VOLNA_MEDIA
        if (media) result["media"] = media->stats;
#endif
        if (direct) result["direct_retry"] = steering;
        if (cancelled) result["stop"] = "direct_retry";
        return result;
    }
};

static void serve(char ** argv) {
    Target target(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), argv[6]);
#ifdef VOLNA_CAPTURE
    if (std::string(argv[5]) != "logits" && std::string(argv[5]) != "residuals" && std::string(argv[5]) != "taps")
        throw std::invalid_argument("Expected logits, residuals or taps");
    target.capture(std::string(argv[5]) == "logits",std::string(argv[5]) == "taps");
    return;
#endif
    std::cout << json({{"ready", true}, {"direct", std::getenv("VOLNA_DIRECT") != nullptr}}) << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            json result = target.run(json::parse(line));
            std::cout << result.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
        } catch (const std::exception & e) {
            std::cout << json({{"error", e.what()}}).dump() << std::endl;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7) return 2;
#ifndef VOLNA_STATIC
    ggml_backend_load_all_from_path(argv[5]);
#endif
    llama_backend_init();
    try {
        serve(argv);
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
}
