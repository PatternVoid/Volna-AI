"""Give the GPU a head start while the host encodes the remainder of the graph."""
from pathlib import Path
import sys


def integrate(root):
    path = root / "ggml/src/ggml-metal/ggml-metal-context.m"
    code = path.read_text()
    key = "                const int stop = i0 < ready ? ready : gf->n_nodes;"
    if code.count(key) != 1:
        raise ValueError("Apply after parallel.py")
    # Each split must start at a legal fusion boundary with a fresh encoder.
    # Never change a graph that has not qualified for stream replay.
    path.write_text(code.replace(key, r'''                int stop = i0 < ready ? ready : gf->n_nodes;
                if (!i0 && vs_recording == &ctx->volna_program) {
                    const char * win = getenv("VOLNA_WINDOW");
                    const int mode = win ? atoi(win) : 0;
                    if (mode >= 1 && mode <= 4 && (vs_phase == 1 || mode != 4)) {
                        const int initial[] = {0, 10, 32, 72, 32};
                        if (initial[mode] < stop) {
                            stop = initial[mode];
                            static bool logged = false;
                            if (!logged) {
                                fprintf(stderr,"VOLNA_WINDOW active %d\n",mode);
                                logged = true;
                            }
                        }
                    }
                }'''))


if __name__ == "__main__":
    integrate(Path(sys.argv[1]))
