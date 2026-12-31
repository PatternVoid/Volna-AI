"""Small, version-checked LFM changes. One sequence, 8 or 15 flat candidate slots."""
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "llama-graph.cpp": "f6d9df5db62664289e634662bdd196e60c35b65d1fb84b16b9b28d0c77f8010a",
    "llama-kv-cache.cpp": "ff558c34f1812601b81b1b14d2b4f617ff993aabd0fc73ec358bdb5c6f67f500",
    "llama-memory-hybrid.cpp": "4fffe696d7a1474542073229bb0679636baea76e5f155a369517491b93ca6c96",
    "llama-memory-hybrid-iswa.cpp": "28a9c20027ec37a5197db7d09c4dae2cf592ca44ba3a299e37244540fdd22872",
}
API = """
#include <cstdint>
extern "C" bool volna_tree_graph();
extern "C" int volna_tree_width();
extern "C" const int32_t * volna_tree_parents();
extern "C" const int32_t * volna_tree_path(int * length);
"""


def insert(src, anchor, code):
    if src.count(anchor) != 1:
        raise ValueError("Не найдена точка подключения дерева b13368 " + anchor)
    return src.replace(anchor, anchor + "\n" + code)


def integrate(root):
    files = {}
    for name, digest in SOURCES.items():
        data = (root / "src" / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Ожидалась версия b13368 для {name}")
        files[name] = data.decode()
    # KV slots remain unique. Only the rotary embedding sees logical positions.
    files["llama-graph.cpp"] = insert(files["llama-graph.cpp"],
        "void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {", """
    if (const auto * parent = volna_tree_parents()) {
        const int width = volna_tree_width();
        GGML_ASSERT((width == 8 || width == 15) && pos && ubatch->pos &&
                    ubatch->n_tokens == uint32_t(width) && n_pos_per_embd == 1);
        llama_pos logical[15] = {ubatch->pos[0]};
        for (int i = 1; i < width; ++i) logical[i] = logical[parent[i]] + 1;
        ggml_backend_tensor_set(pos, logical, 0, width*sizeof(llama_pos));
        return;
    }""")
    cache = insert(files["llama-kv-cache.cpp"],
        "template<typename T, bool causal, bool swa, bool is_2d, bool alibi>\nstatic void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {",
        (HERE / "tree_mask.inc").read_text())
    # get_seq_cells walks physical bits. Recycled sibling slots can put
    # newer tokens before older ones. Reorder only the indirection vector.
    cache = insert(cache,
        "        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);", """
#if !defined(__APPLE__)
        if (volna_tree_graph() && n_slices == 1 && ubatch->n_seqs_unq == 1) {
            const auto end = std::find(data, data + n_rows, -1);
            const auto earlier = [&](int32_t a, int32_t b) { return cells.pos_get(a) < cells.pos_get(b); };
            if (!std::is_sorted(data, end, earlier)) std::sort(data, end, earlier);
        }
#endif""")
    files["llama-kv-cache.cpp"] = insert(cache,
        "bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {",
        (HERE / "tree_slots.inc").read_text())
    # LFM3 has interleaved sliding-window layers, LFM2-MoE uses the plain
    # hybrid cache. Their snapshot selection and position relabelling match.
    rollback = """
    int length = 0;
    if (const auto * path = volna_tree_path(&length)) {
        // Plane width-1-last stores the selected leaf's state. Select
        // by flat index first, then relabel the recurrent position by depth.
        const int width = volna_tree_width();
        if ((width != 8 && width != 15) || seq_id != 0 || p1 != -1 ||
                length < 1 || length > width || path[0] != 0) return false;
        for (int j = 1; j < length; ++j) {
            if (path[j] <= path[j-1] || path[j] >= width) return false;
        }
        const llama_pos endpoint = p0 - length + path[length - 1] + 1;
        if (!mem_recr->seq_rm(0, endpoint, -1)) return false;
        mem_recr->seq_add(0, endpoint - 1, -1, p0 - endpoint);
        return mem_recr->seq_pos_max(0) == p0 - 1 && mem_attn->seq_rm(0, p0, -1)
            && mem_attn->seq_pos_max(0) == p0 - 1;
    }"""
    for name in ("llama-memory-hybrid-iswa.cpp", "llama-memory-hybrid.cpp"):
        cls = Path(name).stem.replace("-", "_")
        files[name] = insert(files[name],
            f"bool {cls}::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {{", rollback)
    for name, content in files.items():
        (root / "src" / name).write_text(API + content)
