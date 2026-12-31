    if (const auto * parent = volna_tree_parents()) {
        // The target batch occupies physical slots base..base+width-1. RoPE and SWA
        // instead use the depth of each node. Siblings must never attend to
        // one another, even if they are earlier in the flat input.
        const int width = volna_tree_width();
        GGML_ASSERT((width == 8 || width == 15) && causal && !alibi && !is_2d &&
                    args.n_tps == uint32_t(width) && args.n_stream == 1 && !args.block_uniform);
        const auto & cells = args.v_cells.at(args.seq_to_stream[0]);
        const llama_pos base = args.ubatch->pos[0];
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);
        int depth[15] = {};
        unsigned ancestry[15] = {1};
        for (int i = 1; i < width; ++i) {
            depth[i] = depth[parent[i]] + 1;
            ancestry[i] = ancestry[parent[i]] | (1u << i);
        }
        for (int64_t c = 0; c < args.n_kv; ++c) {
            const int32_t j = args.rows ? args.rows[c] : int32_t(c);
            const bool valid = j >= 0 && !cells.is_empty(j) && cells.seq_has(j, 0);
            const int32_t p = valid ? cells.pos_get(j) : -1;
            const int node = p - base;
            for (int i = 0; i < width; ++i) {
                bool visible = valid && (node < 0 || (node < width && (ancestry[i] & (1u << node))));
                if (visible && swa) {
                    const int logical = node < 0 ? p : base + depth[node];
                    visible = !llama_hparams::is_masked_swa(args.n_swa, args.swa_type, logical, base + depth[i]);
                }
                data[args.n_kv * i + c] = visible ? keep : drop;
            }
        }
        return;
    }
