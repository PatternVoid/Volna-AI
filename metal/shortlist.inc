// Only the drafter uses this packed output projection. The complete target
// vocabulary, shared token embeddings and pairwise selector weights stay intact.
#ifdef __linux__
// When the checkpoint shares its token embeddings with the output head,
// llama.cpp may create an AMX-packed duplicate for multiplication. The
// original embedding tensor remains host-readable for the row gather.
static ggml_tensor * volna_raw_output(const llama_model * target) {
    auto * embd = target->tok_embd;
    auto * out = target->output;
    if (!out || !embd || !embd->buffer || !ggml_backend_buffer_is_host(embd->buffer) ||
        embd->type != GGML_TYPE_Q6_K || out->type != embd->type ||
        !ggml_are_same_shape(out, embd) || !ggml_is_contiguous(embd) ||
        std::strcmp(embd->name, "token_embd.weight") != 0 || std::strcmp(out->name, embd->name) != 0)
        return nullptr;
    return embd;
}

extern "C" bool volna_cpu_raw_head(llama_model *);
extern "C" bool volna_cpu_raw_head(llama_model * target) {
    if (!target->output || !target->output->buffer) return false;
    if (ggml_backend_buffer_is_host(target->output->buffer)) return true;
    auto * raw = volna_raw_output(target);
    if (!raw) return false;
    target->output = raw;
    return true;
}
#endif

extern "C" bool volna_draft_vocab(llama_model *, const llama_model *, const int32_t *, int);
extern "C" bool volna_draft_vocab(llama_model * draft, const llama_model * target, const int32_t * ids, int n) {
    if (!draft || !target || !draft->dflash_selector_hidden || draft->d2t || n < 4096 || n >= 128000) return false;
    auto * model = static_cast<llama_model_dflash *>(draft);
    auto * full = model->output ? model->output : target->output;
    if (!full || !full->buffer || full->ne[1] != 128000 || !ggml_is_matrix(full) ||
        !ggml_is_contiguous(full)) return false;
#ifdef __linux__
    // ggml may repack some weight types on CPU. Only raw Q6_K rows are safe to copy.
    if (!ggml_backend_buffer_is_host(full->buffer) && full == target->output) full = volna_raw_output(target);
    if (!full) return false;
    if (full->type != GGML_TYPE_Q6_K || !ggml_backend_buffer_is_host(full->buffer)) return false;
#endif
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= full->ne[1] || (i && ids[i] <= ids[i-1])) return false;
    }
    ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) return false;
    auto type = full->type;
#ifdef __APPLE__
    // Optional experiment on the draft copy. Never change the tied target embeddings.
    const char * q4 = std::getenv("VOLNA_DRAFT_Q4");
    if (q4 && std::strcmp(q4, "1") == 0 && type == GGML_TYPE_Q6_K) type = GGML_TYPE_Q4_0;
#endif
    auto * head = ggml_new_tensor_2d(ctx.get(), type, full->ne[0], n);
    auto * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n);
    ggml_set_name(head, "volna.draft.output");
    ggml_set_name(map, "volna.draft.ids");
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(
            ctx.get(), ggml_backend_buffer_get_type(full->buffer)));
    if (!buffer) return false;
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Use the backend API even on unified memory. Stage at most 1024 rows.
    const size_t stride = full->nb[1];
    std::vector<char> chunk(1024*stride);
    const auto * src = ggml_get_type_traits(full->type);
    const auto * dst = ggml_get_type_traits(head->type);
    std::vector<float> rows;
    if (type != full->type) {
        if (!src->to_float || !dst->from_float_ref || head->nb[1] > stride) return false;
        rows.resize(1024*full->ne[0]);
    }
    for (int i = 0; i < n;) {
        const int first = ids[i], start = i;
        const int count = std::min(1024, int(full->ne[1]) - first);
        ggml_backend_tensor_get(full, chunk.data(), first*stride, count*stride);
        while (i < n && ids[i] < first + count) {
            std::memmove(chunk.data() + (i-start)*stride, chunk.data() + (ids[i]-first)*stride, stride);
            ++i;
        }
        if (!rows.empty()) {
            const int64_t elements = (i-start)*full->ne[0];
            src->to_float(chunk.data(), rows.data(), elements);
            dst->from_float_ref(rows.data(), chunk.data(), elements);
        }
        ggml_backend_tensor_set(head, chunk.data(), start*head->nb[1], (i-start)*head->nb[1]);
    }
    if (!rows.empty()) std::fprintf(stderr, "VOLNA_DRAFT_Q4 active\n");
    ggml_backend_tensor_set(map, ids, 0, n*sizeof(int32_t));
    model->volna_ctx = std::move(ctx);
    model->volna_buf = std::move(buffer);
    model->volna_ids = map;
    model->output = head;
    return true;
}
