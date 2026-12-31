"""Check Apple device, b13368 layer offload and actual dispatches."""
import re


KERNELS = ("single", "tile", "wide80", "eight")
TREE_WIDTHS = (8, 15)
TREE_KERNELS = tuple(f"tree{width}" for width in TREE_WIDTHS)


def inspect_log(stderr):
    lines = set(stderr.splitlines())
    gpu = next((line[len(b"VOLNA_GPU "):].decode("utf-8", "replace").strip()
                for line in lines if line.startswith(b"VOLNA_GPU ")), None)
    models = [(int(a), int(b)) for a, b in re.findall(rb"\boffloaded (\d+)/(\d+) layers to GPU\b", stderr)]
    transport = next((s for s in ("device", "host") if f"VOLNA_DFLASH ready {s}".encode() in lines), None)
    sizes = [int(n) for n in re.findall(rb"^VOLNA_DRAFT_IDS (\d+)$", stderr, re.MULTILINE)]
    kernels = [k for k in KERNELS + TREE_KERNELS if f"VOLNA_METAL active {k}".encode() in lines]
    return dict(gpu=gpu, gpu_layers=sum(a for a, _ in models), total_layers=sum(b for _, b in models),
                gpu_verified=bool(gpu and len(models) == 1 + bool(transport) and
                                  all(a == b and a > 0 for a, b in models)),
                dflash=bool(transport), feature_transport=transport,
                draft_vocab=sizes[0] if len(sizes) == 1 else None,
                tree_attention_groups=sorted({int(n) for n in re.findall(rb"VOLNA_TREE_ATTN groups=(\d+)", stderr)}),
                metal_log=b"ggml_metal" in stderr, kernels=kernels)
