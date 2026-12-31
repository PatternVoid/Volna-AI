"""Opt-in Metal fast paths for the single-token target decode in b13368."""
from pathlib import Path
import sys


def once(code, key, new):
    if code.count(key) != 1:
        raise ValueError('Expected one b13368 source anchor near ' + key)
    return code.replace(key, new)


def context(code):
    key = 'extern "C" bool volna_is_verifying();'
    code = once(code, key, key + '\nextern "C" bool volna_single_decode();')
    # Track allocation epochs on every call, including prompt ingestion. A
    # reclaimed graph can reuse an address even when a step wasn't eligible.
    code = once(code, '    if (use_stream) {',
                '''    static const bool use_core = volna_env_one("VOLNA_CORE_STREAM");
    if (use_stream || use_core) {''')
    code = once(code, '        if (volna_reused && generation && (target || draft) && ubatch.n_tokens==8 && ubatch.n_seqs_unq==1 &&',
                '''        const bool single = use_core && model.arch==LLM_ARCH_LFM3 && !volna_tree_parents() &&
                            ubatch.n_tokens==1 && volna_single_decode();
        const bool tree8 = use_stream && (target || draft) && ubatch.n_tokens==8;
        if (volna_reused && generation && (single || tree8) && ubatch.n_seqs_unq==1 &&''')
    code = once(code, 'volna_stream_select(target ? 1 : 2, generation);',
                'volna_stream_select(single ? 3 : (target ? 1 : 2), generation);')
    return once(code, 'if (use_stream) volna_stream_select(0,0);', 'if (use_stream || use_core) volna_stream_select(0,0);')


def backend(code):
    code = once(code, '    uint64_t volna_runs;', '    uint64_t volna_runs, volna_single_runs;')
    return once(code, '    if (!ctx->volna_runs++) {',
                r'''    if (vs_phase==3) {
        if (!ctx->volna_single_runs++) fprintf(stderr,"VOLNA_CORE_STREAM active\n");
    } else if (!ctx->volna_runs++) {''')


def integrate(root):
    metal = root/'ggml/src/ggml-metal'
    for path, patch in [(root/'src/llama-context.cpp', context),
                        (metal/'ggml-metal-context.m', backend)]:
        path.write_text(patch(path.read_text()))


if __name__ == '__main__':
    integrate(Path(sys.argv[1]))
