#pragma once
// DFlash2 and DSpark using the public llama.cpp b13368 extended batch API.
// A single request owns both contexts. The draft KV stores only committed
// target features, never the draft's temporary masks or a rejected suffix.
#include "verify.h"
#include "llama-cpp.h"
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#if (defined(__APPLE__) || defined(VOLNA_X86_CPU)) && defined(VOLNA_TREE_BUILD)
#include <fstream>
extern "C" bool volna_draft_vocab(llama_model *, const llama_model *, const int32_t *, int);
#endif
#ifdef VOLNA_SPARK_BUILD
extern "C" bool volna_dspark_compact(llama_model *);
#endif
#ifdef VOLNA_SOLO_BUILD
extern "C" bool volna_dspark_coverage(llama_model *, uint8_t *, int);
extern "C" void volna_feature_slot(int);
#endif
#ifdef VOLNA_FLOW_BUILD
extern "C" bool volna_flow_prune(llama_context *, int, const std::vector<int32_t> *);
#endif

namespace wide {
class DFlash final : public Guide {
    llama_context * target;
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;
    std::vector<int32_t> taps;
    std::vector<float> features;
    int block, k, stride, hidden, vocab, mask;
    int cursor = 0;
    bool device = false;
    bool dspark = false;
    bool compact = false;
    bool guard = false;
#ifdef VOLNA_FLOW_BUILD
    int pipe_mode = 0;
    bool staged = false;
    // At most one provisional DFlash graph. The target never reads its
    // lattice until both the chosen edge sequence and anchor are confirmed.
    bool overlap = false, confirmed = false;
    Tokens provisional;
    int anchor = -1;
#endif
    int draft_depth = 8;
    int mix = 0;
    int slots = 1;
    std::vector<uint8_t> coverage;

    std::vector<float> packed_spark(const float * src, int n) const {
        if (!compact) return pack_dspark(src,n,vocab);
        std::vector<float> out((n+1)*2*k);
        for (int i=0; i<n; ++i,src+=stride) {
            float * row = out.data()+(i+1)*2*k;
            for (int j=0; j<k; ++j) {
                const float id=src[j], score=src[k+j];
                if (!(id>=0 && id<vocab) || std::trunc(id)!=id || !std::isfinite(score))
                    throw std::runtime_error("Invalid compact DSpark row");
                int slot=j;
                while (slot>0 && (row[k+slot-1]<score ||
                       (row[k+slot-1]==score && row[slot-1]>id))) {
                    row[slot]=row[slot-1];
                    row[k+slot]=row[k+slot-1];
                    --slot;
                }
                row[slot]=id;
                row[k+slot]=score;
            }
        }
        return out;
    }

    void add(int index, int pos, bool logits = false) {
        const llama_pos coords[4] = {pos, pos, pos, 0};
        if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, coords) ||
            !llama_batch_ext_set_output_logits(batch.get(), index, logits)) {
            throw std::runtime_error("Ошибка построения пакета черновика.");
        }
    }

    void process() {
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("Не удалось вычислить черновик.");
        }
    }

public:
    bool guarded() const { return guard; }
    int mix_mode() const override { return mix; }
    int feature_slots() const override { return slots; }
#ifdef VOLNA_SOLO_BUILD
    void feature_slot(int slot) noexcept override { volna_feature_slot(slot); }
#endif
    bool covered(int id) const override {
        return id >= 0 && size_t(id) < coverage.size() && coverage[id];
    }

    DFlash(const char * file, llama_context * tgt, llama_context_params params) : target(tgt) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        model.reset(llama_model_load_from_file(file, mp));
        dspark = model && llama_model_dflash_variant(model.get()) == LLAMA_DFLASH_VARIANT_DSPARK;
        if (!model || (!dspark && llama_model_dflash_variant(model.get()) != LLAMA_DFLASH_VARIANT_DFLASH2)) {
            throw std::runtime_error("Нужен черновик DFlash2 или DSpark.");
        }
        auto * m = model.get();
        auto * base = llama_get_model(target);
#if (defined(__APPLE__) || defined(VOLNA_X86_CPU)) && defined(VOLNA_TREE_BUILD)
        const char * path = std::getenv("VOLNA_DRAFT_IDS");
        if (!dspark && path && *path) {
            std::ifstream file(path, std::ios::binary);
            int size=48000;
#if defined(__APPLE__)
            if (const char * raw=std::getenv("VOLNA_DRAFT_LIMIT")) {
                char * end=nullptr;
                long limit=std::strtol(raw,&end,10);
                if (*end || limit<4096 || limit>48000) throw std::invalid_argument("VOLNA_DRAFT_LIMIT");
                size=int(limit);
            }
#endif
            std::vector<int32_t> ids(size);
            if (!file.read(reinterpret_cast<char *>(ids.data()), ids.size()*sizeof(int32_t)) || file.peek() != EOF) {
                throw std::runtime_error("Неверный размер частотного словаря DFlash2.");
            }
            // Keep every piece containing a Cyrillic code point (U+0400 to
            // U+04FF), independent of the prompt, its language and its answer.
            const auto * vocabulary = llama_model_get_vocab(base);
            for (int id = 0; id < llama_vocab_n_tokens(vocabulary); ++id) {
                char piece[1024];
                const int size = llama_token_to_piece(vocabulary, id, piece, sizeof(piece), 0, false);
                for (int j = 1; j < size; ++j) {
                    if ((uint8_t(piece[j-1]) & 0xfc) == 0xd0 && (uint8_t(piece[j]) & 0xc0) == 0x80) {
                        ids.push_back(id);
                        break;
                    }
                }
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            if (!volna_draft_vocab(m, base, ids.data(), int(ids.size()))) {
                throw std::runtime_error("Не удалось подготовить частотный словарь DFlash2.");
            }
            std::cerr << "VOLNA_DRAFT_IDS " << ids.size() << std::endl;
        }
#endif
        hidden = llama_model_n_embd(base);
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(base));
        stride = llama_model_n_embd(m);
        k = dspark ? dspark_k : llama_model_dflash_selector_top_k(m);
        mask = llama_vocab_mask(llama_model_get_vocab(m));
        char buf[64] = {};
        block = llama_model_meta_val_str(m, "dflash.block_size", buf, sizeof(buf)) > 0 ? std::stoi(buf) : 16;
        const bool causal = llama_model_meta_val_str(m, "dflash.attention.causal", buf, sizeof(buf)) > 0 &&
                            std::string(buf) == "true";
        const auto * layers = llama_model_target_layer_ids(m);
        const auto count = llama_model_target_layer_ids_n(m);
        // b13368 scatters the Omni Lite head's 32K scores back to the
        // target's 128K IDs before exporting logits (dflash.cpp, d2t).
        const bool omni_lite = dspark && llama_model_n_layer(base) == 24 && block == 5 &&
            llama_model_meta_val_str(base, "general.name", buf, sizeof(buf)) > 0 &&
            (std::string(buf) == "LFM3 Omni 2B" || std::string(buf) == "LFM3 Omni 2B Abliterated") &&
            llama_model_meta_val_str(m, "general.name", buf, sizeof(buf)) > 0 &&
            std::string(buf) == "LFM3-Omni-2B DSpark-lite32K draft";
        if (dspark && ((!omni_lite && llama_model_n_layer(base) != 40) || hidden != 2048 || vocab != 128000 ||
            llama_vocab_n_tokens(llama_model_get_vocab(m)) != vocab ||
            llama_model_meta_val_str(m, "dflash.sample_from_anchor", buf, sizeof(buf)) <= 0 ||
            std::string(buf) != "true" ||
            (llama_model_meta_val_str(m, "dflash.has_markov_context", buf, sizeof(buf)) > 0 &&
             std::string(buf) == "true"))) {
            throw std::runtime_error("Нужен черновик DSpark, совместимый с основной моделью.");
        }
        if (!layers || !count || !hidden || block < 2 || block > 16 || mask < 0 ||
            k <= 0 || (!dspark && int64_t(k) * k + k > stride)) {
            throw std::runtime_error("Не поддерживается конфигурация черновика.");
        }
        taps.assign(layers, layers + count);
        draft_depth=dspark ? std::min(block,7) : 8;
        if (const char * raw=std::getenv("VOLNA_DRAFT_DEPTH")) {
            char * end=nullptr;
            long depth=std::strtol(raw,&end,10);
            if (*end || depth<3 || depth>draft_depth) throw std::invalid_argument("VOLNA_DRAFT_DEPTH");
            draft_depth=int(depth);
        }
        if (const char * raw=std::getenv("VOLNA_SPARK_COMPACT"); raw && std::string(raw)=="1") {
#ifdef VOLNA_SPARK_BUILD
            if (!omni_lite || !volna_dspark_compact(m)) throw std::runtime_error("Unexpected DSpark layout");
            compact=true;
            std::cerr<<"VOLNA_SPARK compact"<<std::endl;
#else
            throw std::runtime_error("Compact DSpark is not built");
#endif
        }
        if (const auto * raw=std::getenv("VOLNA_SPARK_GUARD"); raw && std::string(raw)=="1") {
            if (!compact) throw std::invalid_argument("VOLNA_SPARK_GUARD requires compact DSpark");
            guard=true;
            std::cerr<<"VOLNA_SPARK guard"<<std::endl;
        }
        if (const char * raw=std::getenv("VOLNA_SPARK_MIX"); raw && std::strcmp(raw,"0")) {
#ifdef VOLNA_SOLO_BUILD
            if (!guard || raw[0] < '1' || raw[0] > '2' || raw[1])
                throw std::invalid_argument("VOLNA_SPARK_MIX requires guarded compact DSpark");
            mix = raw[0]-'0';
            coverage.assign(vocab,0);
            if (!volna_dspark_coverage(m,coverage.data(),vocab))
                throw std::runtime_error("Invalid DSpark vocabulary map");
            std::cerr << "VOLNA_SPARK_MIX active " << mix << std::endl;
#else
            throw std::invalid_argument("DSpark mixed decoding is not built");
#endif
        }
        std::cerr<<"VOLNA_DRAFT_DEPTH "<<draft_depth<<std::endl;
        const auto & settings = shape_detail::settings();
        std::cerr<<"VOLNA_DRAFT_SHAPE "<<settings.fast<<" "<<settings.temperature<<" "<<settings.decay<<std::endl;
        params.n_ctx = llama_n_ctx(target);
        params.ctx_other = target;
        params.n_rs_seq = 0;
        params.n_outputs_max = params.n_outputs_max_per_seq = block;
#ifdef VOLNA_FLOW_BUILD
        if (const char * env = std::getenv("VOLNA_PIPE"); env && std::strcmp(env,"0")) {
            if (env[0] < '1' || env[0] > '3' || env[1] || dspark || block < 8 || hidden != 2048 ||
                llama_model_n_layer(base) != 24 || std::getenv("VOLNA_MMPROJ") || std::getenv("VOLNA_DIRECT") ||
                !std::getenv("VOLNA_ORDERED") || std::strcmp(std::getenv("VOLNA_ORDERED"),"1") ||
                setenv("LLAMA_SHARE_COMPUTE_BUFFERS", "0", 1))
                throw std::invalid_argument("VOLNA_PIPE requires ordered text DFlash2 and isolated buffers");
            pipe_mode = env[0] - '0';
        }
        if (const char * env = std::getenv("VOLNA_OVERLAP"); env && std::strcmp(env, "0")) {
            if (std::strcmp(env, "1") || pipe_mode != 3)
                throw std::invalid_argument("VOLNA_OVERLAP requires Flow with VOLNA_PIPE=3");
            overlap = true;
        }
#endif
        ctx.reset(llama_init_from_model(m, params));
        if (!ctx) throw std::runtime_error("Не удалось создать контекст DFlash2.");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw std::runtime_error("Недостаточно памяти для DFlash2.");
        for (int layer : taps) {
            if (layer < 0 || layer > llama_model_n_layer(base)) throw std::runtime_error("Неверные слои DFlash2.");
            llama_set_embeddings_layer_inp(target, layer, true);
        }
        // The device buffer is sorted by layer. The projection expects GGUF order.
        if (std::adjacent_find(taps.begin(), taps.end(), std::greater_equal<int>()) == taps.end()) {
            llama_set_embeddings_layer_inp_dev(target, true);
            device = llama_supports_embd_row(ctx.get());
            if (!device) llama_set_embeddings_layer_inp_dev(target, false);
        }
        if (mix && device) {
            const char * flag = std::getenv("VOLNA_BATCH");
            if (flag && std::strcmp(flag, "1") == 0) {
                slots = std::min(16, int(llama_n_batch(target)));
                if (slots < 2) throw std::runtime_error("Insufficient DSpark feature slots");
                std::cerr << "VOLNA_BATCH ready" << std::endl;
            }
        }
        llama_set_embeddings_nextn(ctx.get(), true, dspark && !compact);
        llama_set_causal_attn(ctx.get(), causal);
        if (dspark) std::cerr << "VOLNA_DSPARK ready" << std::endl;
        std::cerr << "VOLNA_DFLASH ready " << (device ? "device" : "host") << std::endl;
    }

#ifdef VOLNA_FLOW_BUILD
    int launched = 0, reused = 0, repaired = 0;
    bool overlap_enabled() const { return overlap; }
    bool may_launch() const { return overlap && staged && provisional.empty(); }
    int pipeline() const { return pipe_mode; }
    bool can_stage(int base) const {
        return pipe_mode && device && !staged && cursor == base && base + 8 <= int(llama_n_ctx(ctx.get())) &&
               llama_n_ubatch(ctx.get()) >= 8;
    }
    // During submission the verifier's tree parents supply logical RoPE depths.
    // Physical KV slots remain distinct until the accepted path is known.
    void stage(int base) {
        if (!can_stage(base)) throw std::logic_error("Invalid draft stage");
        llama_batch_ext_clear(batch.get());
        for (int i=0; i<8; ++i)
            add(llama_batch_ext_add_embd_row(batch.get(), 0, i), base + i);
        staged = true;
        process();
        if (pipe_mode == 1) llama_synchronize(ctx.get());
    }
    // On exception the next request starts with an unconditional KV reset.
    // Fence the GPU here, but keep throwing cleanup outside destructors.
    void drain() noexcept {
        if (staged || !provisional.empty()) llama_synchronize(ctx.get());
        staged = false;
        provisional.clear();
    }
    void finish_stage() {
        if (staged || !provisional.empty()) llama_synchronize(ctx.get());
        staged = false;
        // A lookup, early exit or changed anchor can bypass the next tree.
        if (!provisional.empty()) {
            provisional.clear();
            if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, cursor, -1))
                throw std::runtime_error("DFlash2 could not discard provisional masks");
        }
    }
    void launch(int base, const Tokens & path, int last) {
        if (!may_launch() || base + int(path.size()) + draft_depth > int(llama_n_ctx(ctx.get()))) return;
        // This only trims the draft's own staged rows. The target still
        // retains all eight and can independently reverse this guess.
        commit_path(base, path);
        provisional = path;
        anchor = last;
        confirmed = false;
        submit(cursor, anchor, draft_depth);
        ++launched;
    }
#endif
    void reset() {
#ifdef VOLNA_FLOW_BUILD
        finish_stage();
#endif
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        cursor = 0;
    }

    // Consume the target batch or the queued singletons before overwriting their rows.
    void commit(int base, int count) override { inject(base, count, nullptr); }
    void commit_path(int base, const Tokens & path) override {
#ifdef VOLNA_FLOW_BUILD
        if (!provisional.empty()) {
            if (confirmed || base + int(provisional.size()) != cursor)
                throw std::logic_error("Unexpected speculative DFlash2 cursor");
            if (path == provisional) {
                confirmed = true;
                return;
            }
            // The stricter verifier followed a different branch. Drop
            // all provisional rows including the unconfirmed path and
            // re-inject only accepted feature rows from the same target.
            finish_stage();
            if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, base, -1))
                throw std::runtime_error("DFlash2 could not restore the previous prefix");
            cursor = base;
            ++repaired;
        }
        if (staged) {
            finish_stage();
            if (cursor != base || !volna_flow_prune(ctx.get(), base, &path))
                throw std::logic_error("DFlash2 failed to retain the accepted tree path");
            cursor += int(path.size());
            static const int log = std::fprintf(stderr, "VOLNA_PIPE active %d\n", pipe_mode);
            (void) log;
            return;
        }
#endif
        inject(base, int(path.size()), path.data());
    }

    void inject(int base, int count, const int32_t * path) {
        const auto row = [&](int i) { return path ? path[i] : i; };
        if (cursor != base) throw std::logic_error("Позиция DFlash2 расходится с LFM3.");
        const int step = int(llama_n_ubatch(ctx.get()));
        for (int offset = 0; offset < count; offset += step) {
            const int n = std::min(step, count - offset);
            llama_batch_ext_clear(batch.get());
            if (device) {
                for (int i = 0; i < n; ++i) {
                    add(llama_batch_ext_add_embd_row(batch.get(), 0, row(offset + i)), cursor + i);
                }
            } else {
                const size_t cols = hidden * taps.size();
                features.resize(n * cols);
                for (size_t j = 0; j < taps.size(); ++j) {
                    const auto * src = llama_get_embeddings_layer_inp(target, taps[j]);
                    if (!src) throw std::runtime_error("Недоступны признаки LFM3.");
                    for (int i = 0; i < n; ++i) {
                        std::copy_n(src + row(offset + i) * hidden, hidden, features.data() + i * cols + j * hidden);
                    }
                }
                for (int i = 0; i < n; ++i) {
                    add(llama_batch_ext_add_embd(batch.get(), 0, {features.data() + i * cols, 1, cols}), cursor + i);
                }
            }
            process();
            // A following prompt chunk or lookup may reuse the target buffer
            // without first executing a neural proposal.
            llama_synchronize(ctx.get());
            cursor += n;
        }
    }

    void submit(int base, int last, int n) {
        if (cursor != base) throw std::logic_error("Неполный контекст DFlash2.");
        if (n < (dspark ? 1 : 2) || n > block || base + n > int(llama_n_ctx(ctx.get()))) {
            throw std::runtime_error("Блок не помещается в контекст DFlash2.");
        }
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            add(llama_batch_ext_add_token(batch.get(), 0, i == 0 ? last : mask), base + i, dspark && !compact);
        }
        process();
    }

    const float * predict(int base, int last, int n) {
#ifdef VOLNA_FLOW_BUILD
        if (!provisional.empty() && confirmed && cursor == base && anchor == last && n == draft_depth) {
            provisional.clear();
            ++reused;
            static const int log = std::fprintf(stderr,"VOLNA_OVERLAP active\n");
            (void)log;
        } else {
            if (!provisional.empty()) finish_stage();
            submit(base, last, n);
        }
#else
        submit(base, last, n);
#endif
        // The lattice belongs to the last graph output, independently of
        // removing the temporary masks from the cache.
        const auto * lattice = dspark && !compact ? llama_get_logits(ctx.get()) : llama_get_embeddings_nextn(ctx.get());
        if (!lattice) throw std::runtime_error("Нет предсказаний черновика.");
        if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, base, -1)) {
            throw std::runtime_error("Не удалось убрать маски DFlash2.");
        }
        return lattice;
    }

    Tokens propose(int base, int last, int width) override {
        if (dspark) {
            const int n = std::min({block, width - 1, int(llama_n_ctx(ctx.get())) - base});
            if (n < 1) return {};
            const float * scores = predict(base, last, n);
            Tokens path;
            if (compact) {
                const auto rows=packed_spark(scores,n);
                for (int i=1; i<=n; ++i) path.push_back(int(rows[i*2*k]));
                return path;
            }
            for (int i = 0; i < n; ++i, scores += vocab) {
                const auto best = std::max_element(scores, scores + vocab);
                if (!std::isfinite(*best)) throw std::runtime_error("Некорректный логит DSpark.");
                path.push_back(int(best - scores));
            }
            return path;
        }
        const int n = std::min({block, width, int(llama_n_ctx(ctx.get())) - base});
        if (n < 2) return {};
        return select_path(predict(base, last, n), n, stride, k, vocab);
    }

    Tree propose_tree(int base, int last, int budget, double relative_cost) override {
        if (dspark) {
            const int n = draft_depth;
            const auto rows = packed_spark(predict(base, last, n), n);
            return build_tree(rows.data(), n + 1, 2*k, k, vocab, last, budget, relative_cost, true);
        }
        // Verification breadth and draft depth are independent. One lattice
        // supplies up to 14 continuations without a second DFlash2 call.
        const auto * lattice = predict(base, last, draft_depth);
#ifdef VOLNA_PROFILE_HOST
        HostTimer timer{host_times.selection};
#endif
        return build_tree(lattice, draft_depth, stride, k, vocab, last, budget, relative_cost);
    }
};
} // namespace wide
