    int length = 0;
    if (const auto * path = volna_tree_path(&length)) {
        // Keys were already rotated at the correct depths. Only edit the
        // cell index, never shift K with RoPE or round-trip K/V through RAM.
        const int width = volna_tree_width();
        if ((width != 8 && width != 15) || seq_id != 0 || p1 != -1 ||
                other || length < 1 || length > width) return false;
        const llama_pos base = p0 - length;
        auto & cells = v_cells[seq_to_stream[0]];
        auto & head = v_heads[seq_to_stream[0]];
        const auto & order = cells.seq_pos_get(0);
        auto it = order.lower_bound({base, 0});
        uint32_t slots[15];
        for (int i = 0; i < width; ++i, ++it) {
            if (it == order.end() || it->first != base + i || cells.seq_count(it->second) != 1) return false;
            slots[i] = it->second;
        }
        if (it != order.end()) return false;
        int kept = 0;
        for (int i = 0; i < width; ++i) {
            const auto idx = slots[i];
            if (kept == length || path[kept] != i) {
                cells.rm(idx);
                head = std::min(head, idx);
                continue;
            }
            if (kept != i) {
                const auto saved = cells.ext_get(idx);
                cells.rm(idx);
                cells.pos_set(idx, base + kept);
                cells.ext_set(idx, saved);
                cells.seq_add(idx, 0);
            }
            ++kept;
        }
        return kept == length && cells.seq_pos_max(0) == p0 - 1;
    }
