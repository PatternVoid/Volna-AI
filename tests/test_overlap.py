"""Run the production DFlash queue transitions with a synchronous CPU test double."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PREAMBLE = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#define VOLNA_FLOW_BUILD
using Tokens = std::vector<int32_t>;
struct Queue {
    Queue * get() { return this; }
    bool busy = true;
    Tokens kv{100,101,102,0,1,2,3,4,5,6,7};
    int submissions = 0;
    float anchor = -1;
};
void llama_synchronize(Queue * q) { q->busy = false; }
int llama_n_ctx(Queue *) { return 100; }
Queue * llama_get_memory(Queue * q) { return q; }
bool llama_memory_seq_rm(Queue * q, int, int first, int) {
    assert(!q->busy && first >= 0 && first <= int(q->kv.size()));
    q->kv.resize(first);
    return true;
}
bool volna_flow_prune(Queue * q, int base, const Tokens * path) {
    assert(!q->busy && int(q->kv.size()) == base+8);
    const auto old = q->kv;
    q->kv.resize(base);
    for (int i : *path) q->kv.push_back(old.at(base+i));
    return true;
}
const float * llama_get_embeddings_nextn(Queue * q) {
    assert(q->busy);
    llama_synchronize(q);
    return &q->anchor;
}
const float * llama_get_logits(Queue *) { throw std::logic_error("unexpected DSpark"); }
struct Guide { virtual void commit_path(int, const Tokens &) = 0; };
struct Mock : public Guide {
    Queue ctx;
    int cursor = 3, pipe_mode = 3, draft_depth = 8, anchor = -1;
    bool staged = true, overlap = true, confirmed = false, dspark = false, compact = false;
    Tokens provisional;
    void inject(int base, int count, const int32_t * path) {
        assert(!ctx.busy && int(ctx.kv.size()) == base && cursor == base);
        ctx.kv.insert(ctx.kv.end(),path,path+count);
        cursor += count;
    }
    void submit(int base, int last, int n) {
        assert(!ctx.busy && int(ctx.kv.size()) == base && cursor == base);
        ctx.kv.insert(ctx.kv.end(),n,-9);
        ctx.anchor = last;
        ctx.busy = true;
        ++ctx.submissions;
    }
'''
CHECKS = r'''
};
int main() {
    const Tokens guessed{0,2,5}, accepted{100,101,102,0,2,5};
    for (int test = 0; test < 6; ++test) {
        Mock d;
        d.launch(3, guessed, 40);
        assert(d.ctx.busy && d.launched == 1 && d.ctx.submissions == 1);
        if (test == 5) {
            d.drain();
            assert(!d.ctx.busy && d.provisional.empty());
            continue;
        }
        if (test == 4) {
            d.commit_path(3, {0,1});
            assert(d.repaired == 1 && !d.ctx.busy && d.cursor == 5);
            assert((d.ctx.kv == Tokens{100,101,102,0,1}));
            assert(*d.predict(5,40,8) == 40 && !d.reused && d.ctx.submissions == 2);
            continue;
        }
        d.commit_path(3, guessed);
        assert(d.ctx.busy && d.confirmed);
        if (test == 3) {
            // A lookup or early exit discards the lattice.
            d.finish_stage();
            assert(!d.reused && d.ctx.submissions == 1);
        } else {
            // A new anchor or length invalidates an otherwise matching branch.
            int last = test == 1 ? 42 : 40;
            assert(*d.predict(6,last,test == 2 ? 4 : 8) == last);
            assert(d.reused == (test == 0) && d.ctx.submissions == 2-d.reused);
        }
        assert(!d.ctx.busy && d.provisional.empty() && d.ctx.kv == accepted);
    }
}
'''


class OverlapTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++17 compiler required')
    def test_queue(self):
        code = (ROOT / 'wide/draft.h').read_text()
        # Retain the queue methods verbatim while replacing llama.cpp calls
        # with a KV vector that asserts no memory edit occurs before its fence.
        fragments = [('    int launched =', '    int pipeline()'),
                     ('    void drain()', '\n#endif\n    void reset()'),
                     ('    void commit_path(', '    void inject('),
                     ('    const float * predict(', '    Tokens propose(')]
        methods = ''.join(code[code.index(a):code.index(b, code.index(a))] for a,b in fragments)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'queue'
            subprocess.run(['c++','-std=c++17','-x','c++','-','-o',binary],
                           input=PREAMBLE+methods+CHECKS, text=True, check=True)
            result = subprocess.run([binary], capture_output=True, text=True, check=True)
            self.assertEqual(result.stderr.splitlines().count('VOLNA_OVERLAP active'), 1)


if __name__ == '__main__':
    unittest.main()
