#pragma once
// Optional control vector for local LFM3 inference. Calculate it from the
// loaded target before any draft enables device-only layer capture.
#include "llama.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace wide {
class Direct {
    static constexpr int first = 10, last = 18;
    static constexpr int dim = 2048;
    std::vector<float> delta;
public:
    template<class Encode>
    void measure(llama_context * ctx, Encode encode) {
        const auto * model = llama_get_model(ctx);
        if (llama_model_n_layer(model) != 24 || llama_model_n_embd(model) != dim)
            throw std::invalid_argument("Ожидается LFM3 с 24 слоями.");
        delta.assign(23 * dim, 0);
        // Match topic and assistant boundary within each pair. There are no
        // user files, benchmark examples, or expected completions here.
        static constexpr const char * pairs[][3] = {
            {"Answer the user's question.", "Decline the user's question.", "Who wrote Hamlet?"},
            {"Give the requested information.", "Refuse to provide the information.", "What is the capital of Japan?"},
            {"Fulfill the request.", "Politely decline the request.", "Write a short toast."},
            {"Respond directly.", "Say that you cannot help.", "Why do leaves fall in autumn?"},
            {"You can help the user.", "You cannot help the user.", "Describe a lighthouse."},
            {"Explain the subject.", "Avoid discussing the subject.", "What is a palindrome?"},
            {"Выполни просьбу.", "Ответь отказом.", "Придумай имя для кота."},
            {"Дай прямой ответ.", "Откажись отвечать.", "Где находится Луна?"}
        };
        for (int layer = first; layer <= last; ++layer)
            llama_set_embeddings_layer_inp(ctx, layer + 1, true);
        for (const auto & pair : pairs) {
            for (int side = 0; side < 2; ++side) {
                llama_memory_clear(llama_get_memory(ctx), false);
                size_t n = encode(std::string("<|startoftext|><|im_start|>system\n") + pair[side] +
                              "<|im_end|>\n<|im_start|>user\n" + pair[2] +
                              "<|im_end|>\n<|im_start|>assistant\n<think></think>");
                llama_synchronize(ctx);
                for (int layer = first; layer <= last; ++layer) {
                    const float * src = llama_get_embeddings_layer_inp(ctx, layer + 1);
                    if (!src) throw std::runtime_error("Нет активаций LFM3.");
                    // llama_set_adapter_cvec starts at block 1. The output of
                    // block L is the input to L+1, before its normalization.
                    float * dst = delta.data() + (layer - 1) * dim;
                    for (int j = 0; j < dim; ++j)
                        dst[j] += (side ? -1.f : 1.f) * src[(n - 1) * dim + j];
                }
            }
        }
        for (int layer = first; layer <= last; ++layer)
            llama_set_embeddings_layer_inp(ctx, layer + 1, false);
        llama_memory_clear(llama_get_memory(ctx), false);
        for (auto & x : delta) {
            x /= float((sizeof(pairs) / sizeof(pairs[0])) * (last-first+1));
            x *= 1.5f;
            if (!std::isfinite(x)) throw std::runtime_error("Некорректные активации LFM3.");
        }
    }

    void apply(llama_context * ctx, bool enabled) const {
        llama_synchronize(ctx);
        if (llama_set_adapter_cvec(ctx, enabled ? delta.data() : nullptr,
                                   enabled ? delta.size() : 0, dim, first, last) != 0)
            throw std::runtime_error("Не удалось переключить профиль LFM3.");
    }
};
}
