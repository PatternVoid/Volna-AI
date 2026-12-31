"""Install an opt-in small-batch Q4_0 path in the b13368 AMX backend."""
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
MMQ = "0f95c80e0300eca3b3a3df07272042fee708425e19cd5f2c4cba7b253b26d226"


def integrate(root):
    file = Path(root) / "ggml/src/ggml-cpu/amx/mmq.cpp"
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != MMQ:
        raise ValueError("Expected an unmodified llama.cpp b13368 amx/mmq.cpp")
    code = raw.decode()
    namespace_end = "} // anonymous namespace"
    barrier = "    ggml_barrier(params->threadpool);\n\n    if (M == 1) {"
    if code.count(namespace_end) != 1 or code.count(barrier) != 1:
        raise ValueError("Unexpected b13368 AMX dispatch")
    code = code.replace('#include "amx.h"', '''#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "amx.h"''')
    code = code.replace(namespace_end, (HERE / "cpu_vnni.inc").read_text() + "\n" + namespace_end)
    code = code.replace(barrier, """    ggml_barrier(params->threadpool);

    if (!params->use_ref && TYPE == GGML_TYPE_Q4_0 && M >= 2 && M <= 8 &&
        n_batch == 1 && K % QK4_0 == 0 && N % (2*TILE_N) == 0 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        volna_vnni_dispatch(params, M, N, K, wdata, src0->data, dst->data, ldc)) {
        return;
    }

    if (M == 1) {""")
    file.write_text(code)
