"""Optional x86-64 CPU projection for the shared LFM3 Q6_K output weights."""
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
CPU = "27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673"
QUANTS = "f9ea484711512d9e04d30424593c532a9653af2168e54cdbd67bd1d568876cb6"
GUARD = "#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)"
DECL = """void volna_cpu_head4(const char * weights, size_t weight_step, const char * inputs,
                      size_t input_step, char * output, size_t output_step,
                      int64_t begin, int64_t end, bool check);"""


def checked(file, digest):
    data = file.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected an unmodified llama.cpp b13368 {file.name}")
    return data.decode()


def integrate(root):
    cpu = Path(root) / "ggml/src/ggml-cpu"
    kernel = cpu / "arch/x86/quants.c"
    dispatch = cpu / "ggml-cpu.c"
    src = checked(kernel, QUANTS)
    code = checked(dispatch, CPU)
    start = "static void ggml_compute_forward_mul_mat_one_chunk("
    anchor = "    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;"
    if code.count(start) != 1 or code.count(anchor) != 1:
        raise ValueError("Unexpected b13368 CPU matmul dispatch")
    declaration = f"{GUARD}\n{DECL}\n"
    code = code.replace(start, declaration + "#endif\n\n" + start)
    # The b13368 tiled implementation returns before one_chunk for batches
    # of eight on AVX-512. Bypass only this one eligible projection.
    tiled = "    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {"
    if code.count(tiled) != 1:
        raise ValueError("Unexpected tiled CPU matmul dispatch")
    code = code.replace(tiled, GUARD + """
    const char * h4 = (src0->type == GGML_TYPE_Q6_K && src0->ne[0] == 2048 &&
                      src0->ne[1] == 128000 && src1->ne[1] == 8 &&
                      src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32)
                      ? getenv("VOLNA_CPU_HEAD4") : NULL;
    if (!(h4 && (strcmp(h4, "1") == 0 || strcmp(h4, "check") == 0)) &&
        ggml_compute_forward_mul_mat_tiled(params, dst)) {
#else
""" + tiled + "\n#endif")
    hook = (HERE / "cpu_head_dispatch.inc").read_text()
    code = code.replace(anchor, f"{anchor}\n\n{GUARD}\n{hook}\n#endif")
    body = (HERE / "cpu_head.inc").read_text()
    kernel.write_text(f"{src}\n{declaration}{body}\n#endif\n")
    dispatch.write_text(code)
