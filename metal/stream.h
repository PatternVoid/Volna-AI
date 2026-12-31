// Volna's local Metal executor. Constants belong to the compiled program.
// Activations, KV, tree ancestry and position inputs stay in live MTLBuffers.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum vs_op { VS_PIPE, VS_BYTES, VS_BUFFER, VS_SCRATCH, VS_GRID, VS_SYNC, VS_END };
typedef struct {
    enum vs_op op;
    int index;
    union {
        struct { id object; size_t offset; } binding;
        struct { void *data; size_t length; } bytes;
        struct { uint32_t x, y, z, w, h, d; } grid;
    };
} vs_command;

typedef struct {
    const struct ggml_tensor * tensor;
    const void * data;
    const void * buffer;
    const void * sources[GGML_MAX_SRC];
    int32_t params[GGML_MAX_OP_PARAMS/sizeof(int32_t)];
} vs_node;

typedef struct {
    vs_command * code;
    size_t n, capacity;
    vs_node * inputs;
    int count;
    uint64_t generation;
    bool failed;
    const struct ggml_cgraph * graph;
} vs_program;

extern _Thread_local vs_program * vs_recording;

static inline void vs_append(vs_command command) {
    vs_program * p = vs_recording;
    if (!p || p->failed) return;
    if (p->n == p->capacity) {
        const size_t size = p->capacity ? 2*p->capacity : 512;
        if (size > 65536) { p->failed = true; return; }
        void * larger = realloc(p->code, size*sizeof(vs_command));
        if (!larger) { p->failed = true; return; }
        p->code = larger;
        p->capacity = size;
    }
    if (command.op == VS_BYTES) {
        void * data = malloc(command.bytes.length);
        if (!data) { p->failed = true; return; }
        memcpy(data, command.bytes.data, command.bytes.length);
        command.bytes.data = data;
    } else if (command.op == VS_BUFFER || command.op == VS_PIPE) {
        [command.binding.object retain];
    }
    p->code[p->n++] = command;
}
