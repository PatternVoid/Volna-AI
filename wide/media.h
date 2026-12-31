#pragma once
// Optional mtmd support in the local command-line worker only. No file input
// is exposed through the text application's HTTP handler.
#include "mtmd-helper.h"
#include "verify.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <exception>
#include <string>

namespace wide {
class Media {
    using JSON = nlohmann::json;
    using Time = std::chrono::steady_clock;
    struct Projections {
        std::vector<std::string> ids;
        std::vector<std::vector<float>> data;
        bool gpu = true;
    };
    ggml_backend_dev_t device;
    bool completed = false;
    mtmd::context_ptr ctx;
    mtmd::input_chunks_ptr chunks;
    Projections projections;
    int columns;
    bool omni;

    // Confirm one actual matrix multiplication on the requested device per
    // encode, without putting a synchronization point after every operation.
    static bool observe(ggml_tensor * node, bool ask, void * user) {
        auto & self = *static_cast<Media *>(user);
        if (!ask) {
            self.completed = true;
            return true;
        }
        return !self.completed && node->op == GGML_OP_MUL_MAT && node->buffer &&
            ggml_backend_buft_get_device(ggml_backend_buffer_get_type(node->buffer)) == self.device;
    }

    struct Offset {
        llama_context * target;
        Guide * guide;
        int pos;
        std::exception_ptr error;
    };
    static int32_t commit(const mtmd_helper_embd_batch * batch, void * data) {
        auto & cursor = *static_cast<Offset *>(data);
        if (batch->seq_id != 0 || batch->n_pos != 1 || !batch->pos) return 1;
        for (int i = 0; i < batch->n_tokens; ++i)
            if (batch->pos[i] != cursor.pos + i) return 1;
        try {
            if (cursor.guide) {
                // Read target layer features before the next microbatch
                // overwrites them, including every image/audio position.
                llama_synchronize(cursor.target);
                cursor.guide->commit(cursor.pos, batch->n_tokens);
            }
            cursor.pos += batch->n_tokens;
            return 0;
        } catch (...) {
            cursor.error = std::current_exception();
            return 1;
        }
    }

public:
    int prefix_positions = 0;
    JSON stats;

    Media(const char * file, llama_model * model, ggml_backend_dev_t gpu, int threads) : device(gpu) {
        auto p = mtmd_context_params_default();
        p.use_gpu = true;
        p.device = gpu;
        p.n_threads = threads;
        p.warmup = false;
        p.cb_eval = observe;
        p.cb_eval_user_data = this;
        ctx.reset(mtmd_init_from_file(file, model, p));
        if (!ctx || !mtmd_support_vision(ctx.get()) || mtmd_decode_use_mrope(ctx.get()) ||
            llama_model_has_encoder(model)) throw std::runtime_error("Нужен совместимый энкодер LFM3.");
        columns = llama_model_n_embd_inp(model);
        omni = mtmd_support_audio(ctx.get());
        std::cerr << "VOLNA_MEDIA ready " << (omni ? "omni" : "vl") << std::endl;
    }

    bool blocked(int token) const {
        // The Omni text-output protocol excludes audio, mixed and media control IDs.
        return omni && (token == 125012 || token == 125015 || (token >= 125029 && token <= 125032));
    }

    Tokens prepare(const std::string & question, const std::vector<std::string> & files, int capacity,
                   bool reuse, bool refresh) {
        if (refresh && !reuse) throw std::invalid_argument("Для обновления кеша включите кеширование медиа.");
        if (files.empty() || files.size() > 4 || question.empty() || question.size() > 32768 ||
            question.find("<|") != std::string::npos || question.find(mtmd_default_marker()) != std::string::npos ||
            question.find('\0') != std::string::npos) throw std::invalid_argument("Проверьте вопрос и файлы.");
        std::vector<mtmd::bitmap_ptr> images;
        std::vector<const mtmd_bitmap *> views;
        std::vector<std::string> keys;
        std::string text = "<|startoftext|>";
        if (omni) text += "<|im_start|>system\nRespond in text.<|im_end|>\n";
        text += "<|im_start|>user\n";
        int audios = 0;
        for (const auto & file : files) {
            if (file.empty() || file.find('\0') != std::string::npos) throw std::invalid_argument("Неверный путь.");
            auto item = mtmd_helper_bitmap_init_from_file(ctx.get(), file.c_str(), false, mtmd_helper_init_opt_default());
            images.emplace_back(item.bitmap);
            if (item.video_ctx) mtmd_helper_video_free(item.video_ctx);
            if (!item.bitmap || item.video_ctx) throw std::runtime_error("Не удалось прочитать изображение или звук.");
            views.push_back(item.bitmap);
            const char * key = mtmd_bitmap_get_id(item.bitmap);
            if (!key || !*key) throw std::runtime_error("Нет идентификатора файла.");
            keys.emplace_back(key);
            audios += mtmd_bitmap_is_audio(item.bitmap);
            text += mtmd_default_marker();
        }
        text += question + "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        const mtmd_input_text input{text.data(), text.size(), false, true};
        chunks.reset(mtmd_input_chunks_init());
        if (!chunks || mtmd_tokenize(ctx.get(), chunks.get(), &input, views.data(), views.size()))
            throw std::runtime_error("Не удалось подготовить мультимодальный запрос.");
        const size_t count = mtmd_input_chunks_size(chunks.get());
        const int total = mtmd_helper_get_n_pos(chunks.get());
        if (count < 2 || total <= 0 || total > capacity || size_t(total) != mtmd_helper_get_n_tokens(chunks.get()))
            throw std::invalid_argument("Мультимодальный запрос не помещается в контекст.");
        const auto * last = mtmd_input_chunks_get(chunks.get(), count - 1);
        size_t n = 0;
        const auto * tail = mtmd_input_chunk_get_tokens_text(last, &n);
        if (!tail || !n) throw std::runtime_error("После медиа требуется текст.");
        prefix_positions = total - int(n);

        // Single-entry, process-local cache. Keys are the ordered SHA-256
        // digests supplied by mtmd for the actual file bytes, never paths.
        // A benchmark cold pass always re-encodes, even if the previous
        // question referred to the same files. Its warm partner reuses it.
        const bool hit = reuse && !refresh && projections.ids == keys && projections.data.size() == count - 1;
        if (!hit) {
            projections = {};
            projections.data.resize(count - 1);
        }
        int positions = 0;
        double encode_ms = 0;
        for (size_t i = 0; i + 1 < count; ++i) {
            const auto * part = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(part) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
            const auto rows = mtmd_input_chunk_get_n_tokens(part);
            if (!rows || int(rows) != mtmd_input_chunk_get_n_pos(part))
                throw std::runtime_error("Неверные позиции медиа.");
            positions += int(rows);
            auto & values = projections.data[i];
            if (!hit) {
                const auto begin = Time::now();
                completed = false;
                if (mtmd_encode_chunk(ctx.get(), part)) throw std::runtime_error("Ошибка энкодера.");
                auto * src = mtmd_get_output_embd(ctx.get());
                if (!src) throw std::runtime_error("Не получены признаки медиа.");
                values.assign(src, src + rows * columns);
                encode_ms += std::chrono::duration<double, std::milli>(Time::now() - begin).count();
                projections.gpu &= completed;
            }
            if (values.size() != rows * columns) throw std::runtime_error("Не совпадает размер проекции.");
        }
        if (!positions) throw std::runtime_error("Нет медиа в запросе.");
        stats = {{"images",files.size()-audios}, {"audios",audios}, {"positions",positions},
                 {"encode_ms",encode_ms}, {"gpu",projections.gpu}, {"cache_hit",hit}, {"sha256",keys}};
        if (reuse) projections.ids = std::move(keys);
        return Tokens(tail, tail + n);
    }

    template<class Text>
    void prefill(llama_context * target, Guide * guide, int step, Text text) {
        Offset offset{target, guide, 0, {}};
        for (size_t i = 0; i < projections.data.size(); ++i) {
            const auto * part = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(part) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const auto * ids = mtmd_input_chunk_get_tokens_text(part, &n);
                text(ids, int(n), offset.pos);
                offset.pos += int(n);
                continue;
            }
            if (mtmd_decode_use_non_causal(ctx.get(), part) && int(mtmd_input_chunk_get_n_tokens(part)) > step)
                throw std::runtime_error("Нужен больший микропакет для медиа.");
            llama_pos next = 0;
            const int rc = mtmd_helper_decode_image_chunk(ctx.get(), target, part, projections.data[i].data(),
                                                          offset.pos, 0, step, &next, commit, &offset);
            if (offset.error) std::rethrow_exception(offset.error);
            if (rc || next != offset.pos) throw std::runtime_error("Ошибка обработки проекции.");
        }
        if (offset.pos != prefix_positions) throw std::runtime_error("Сбой позиции медиа.");
    }
};
} // namespace wide
