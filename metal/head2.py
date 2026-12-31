"""Share Q6_K high bits across SIMD lanes on the native tree8 head."""
from pathlib import Path
import sys


def integrate(root):
    metal = Path(root) / "ggml/src/ggml-metal"
    ops = metal / "ggml-metal-ops.cpp"
    shader = metal / "kernels/mul_mv_mma.metal"
    code, msl = ops.read_text(), shader.read_text()
    if ("VOLNA_LOCALITY" not in code or "kernel_volna_native_head(" not in msl or
            "VOLNA_HEAD2" in code or "kernel_volna_head2" in msl):
        raise ValueError("Apply once after native_head, recheck and locality")
    start = code.index("static bool volna_native_head(")
    end = code.index("\n}", start)
    body = code[start:end]
    guard = "    if (!enabled || !volna_tree_parents()) return false;"
    select = '    const char * name = "kernel_volna_native_head";'
    log = '    static const int logged = std::fprintf(stderr, "VOLNA_NATIVE_HEAD active\\n");'
    if any(body.count(key) != 1 for key in (guard, select, log)):
        raise ValueError("Unexpected native head dispatch")
    body = body.replace(guard, '''    static const bool head2 = [] {
        const char * flag = std::getenv("VOLNA_HEAD2");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if ((!enabled && !head2) || !volna_tree_parents()) return false;''')
    body = body.replace(select,
        '    const char * name = head2 ? "kernel_volna_head2" : "kernel_volna_native_head";')
    body = body.replace(log, log + r'''
    if (head2) {
        static const int active = std::fprintf(stderr, "VOLNA_HEAD2 active\n");
        (void) active;
    }''')
    msl += "\n" + Path(__file__).with_suffix(".metal").read_text()
    shader.write_text(msl)
    ops.write_text(code[:start] + body + code[end:])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -B metal/head2.py LLAMA_ROOT")
    integrate(sys.argv[1])
