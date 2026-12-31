"""Queue independent DFlash2 feature rows before waiting for target logits (b13368)."""
from pathlib import Path
import sys


def once(text, key, new):
    if text.count(key) != 1:
        raise ValueError("Expected one anchor in b13368: " + key)
    return text.replace(key, new)


def integrate(root):
    src = root / "src"
    path = src / "llama-context.cpp"
    code = path.read_text()
    key = 'extern "C" bool volna_is_verifying();'
    code = once(code, key, key + '\nextern "C" bool volna_flow_inject();')
    key = '    ggml_backend_t  inject_backend = nullptr;'
    code = once(code, key, key + r'''
    // The caller owns the target feature buffer until the matching fence.
    // Queue order (or an explicit Metal event) orders the producer and consumer.
    const bool flow = volna_flow_inject();
    if (flow) {
        GGML_ASSERT(inject_src && inject_src->volna_ordered && !inject_src->ev_layer_inp_written &&
                    model.arch == LLM_ARCH_DFLASH && inject_src->model.arch == LLM_ARCH_LFM3 &&
                    batch_inp.tokens.size() == 8 && cparams.n_seq_max == 1 &&
                    !cparams.pipeline_parallel && !cparams.cb_eval && !cparams.training &&
                    volna_is_mtl(inject_src->layer_inp_dev_dev) && backend_from_dev(inject_src->layer_inp_dev_dev) &&
                    std::getenv("LLAMA_SHARE_COMPUTE_BUFFERS") &&
                    std::strcmp(std::getenv("LLAMA_SHARE_COMPUTE_BUFFERS"), "0") == 0);
    }''')
    code = once(code, '            inject_src->synchronize();', '            if (!flow) inject_src->synchronize();')
    code = once(code, '            inject_src->ev_layer_inp_read_recorded = true;\n        } else {',
                '            inject_src->ev_layer_inp_read_recorded = true;\n        } else if (!flow) {')
    path.write_text(code)
    (src/"volna-flow-enabled").write_text("isolated tree8 KV projection\n")


if __name__ == "__main__":
    integrate(Path(sys.argv[1]))
