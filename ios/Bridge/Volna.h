#ifndef VOLNA_IOS_BRIDGE_H
#define VOLNA_IOS_BRIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

// One live handle per process. All paths are local UTF-8 files.
// Pass "" for optional draft / shortlist. Creation and generation are blocking.
void *volna_create(const char *model, const char *draft, const char *shortlist,
                   int ctx, int threads);
void volna_destroy(void *handle);

// Input is the complete, template-rendered prompt. Use identical prompts in
// both arms. 0 = Original, 1 = Flow (tree width 8, 15 or 0 for auto), 2 = Wide80 (provide an
// unframed completion candidate). Returns JSON or NULL on error.
// Copy result and error strings on the calling thread before the next call.
const char *volna_generate(void *handle, const char *prompt, const char *candidate,
                           int mode, int cap, int tree_width);
const char *volna_error(void);

#ifdef __cplusplus
}
#endif
#endif
