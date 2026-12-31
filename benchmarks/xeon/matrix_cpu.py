"""Run the bilingual Matrix prompts with a local Volna 1.0.1 CPU build.
Prepare the cache first with Ubuntu.command --cpu --compact --shortlist --head4 --vnni --lab --card.
No downloads, tool execution, generated code execution or uploads.
"""
from argparse import ArgumentParser, Namespace
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, TemporaryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import matrix
import tasks
from public_cli import tools
from wide import app, m4, portable, vocab, weight_labels

DRAFT_SHA = "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707"
FREQ = "lfm3-2ac2333bb1f6509d193813f2d3620618c7a16dfc-freq.npy"
SIDES = ("original", "volna")


def sample(generate, trial, accelerated):
    category, lang, index, reverse, case = trial
    calls = category == "calls"
    cap = tools.CAP if calls else matrix.measure.CAP
    mode = "tools" if calls else "text"
    tree = accelerated and not calls
    r = generate(case["prompt"] if calls else case, 80 if accelerated else 1,
                 cap, mode=mode, draft_width=8, tree=tree)
    r["cap"] = cap
    ids = r["tokens"]
    m4.validate(ids, r, cap)
    if (not r["prompt_ids"] or len(r["prompt_ids"]) != r["prompt_tokens"]
            or r["stop"] != ("eos" if ids[-1] == m4.EOS else "limit")
            or r["mode"] != mode or r["tree"] is not tree or r["replays"]
            or r.get("direct_retry") or not (0 < r["wall_ms"] < math.inf)
            or sum(p["emitted"] for p in r["passes"]) != len(ids) - 1):
        raise ValueError("Unexpected worker output")
    if tree and not m4.tree_passes_match(r, 8):
        raise ValueError("Expected Tree 8")
    if not accelerated and any(p["source"] != "greedy" for p in r["passes"]):
        raise ValueError("Unexpected proposal in Original")
    wide80 = any(p["source"] == "schema" and p["width"] == 80 for p in r["passes"])
    if calls:
        valid = tools.check_calls(r["text"], case)[1] and r["stop"] == "eos"
    else:
        valid = tasks.check(category, index, r["text"], r["stop"])
    result = dict(tokens=len(ids), stop=r["stop"], valid=valid, total_ms=r["total_ms"],
                  ttft_ms=r["ttft_ms"], wall_ms=r["wall_ms"], passes=len(r["passes"]),
                  decode_tps=1000 * (len(ids)-1) / (r["total_ms"] - r["ttft_ms"]),
                  signature=matrix.measure.signature(r), wide80=wide80)
    return r, result


def block(cfg, trials, accelerated):
    worker = Namespace(**vars(cfg), tree=accelerated)
    if not accelerated:
        worker.draft = None
    records, raw = [], []
    with TemporaryFile() as log:
        with app.worker(worker, log=log) as generate:
            generate(matrix.measure.WARM, 80 if accelerated else 1, 24,
                     mode="text", draft_width=8, tree=accelerated)
            for trial in trials:
                r, result = sample(generate, trial, accelerated)
                raw.append(r)
                records.append(((r["prompt_ids"], r["tokens"], r["stop"]), result))
                print(SIDES[int(accelerated)], *trial[:3], round(result["decode_tps"], 2), flush=True)
        log.seek(0)
        proof = portable.cpu_evidence(log.read(), "tree" if accelerated else "greedy",
                                      raw, "1", True, "1")
    if (proof["gpu"] or proof["gpu_layers"] or proof["metal_log"] or not proof["mode_verified"]
            or proof["dflash"] != accelerated or (accelerated and
                (proof["head4_isa"] != "avx512-vnni" or not proof["vnni_verified"]
                 or not proof["shortlist_verified"] or not proof["head4_verified"]))):
        raise ValueError("Could not verify CPU dispatch")
    return records


def run(cache, variant):
    cpu = portable.cpu_info(16)
    if (cpu["system"] != "Linux" or cpu["machine"] != "x86_64"
            or not {"avx512bw", "avx512_vnni"} <= set(cpu["isa"])):
        raise ValueError("Requires Linux x86-64 with AVX-512 BW and VNNI")
    model = "LFM3-1.7B-QAD-Q4_0.gguf" if variant == "original" else "heretic/text.gguf"
    cfg = Namespace(model=cache/model, engine=cache/"build-cpu-x86_64/build/volna-wide",
                    draft=cache/"LFM3-1.7B-DFlash2-Q4_0.gguf", context=4096, ubatch=512, threads=16)
    hashes = {k: weight_labels.fingerprint(getattr(cfg, k)) for k in ("model", "draft", "engine")}
    weight_labels.identify("text", hashes["model"], variant)
    if hashes["draft"] != DRAFT_SHA:
        raise ValueError("Unexpected DFlash2 weights")
    trials = list(matrix.trial_list("text", False)) + list(matrix.trial_list("text", True))
    pairs = []
    with TemporaryDirectory() as tmp:
        ids = Path(tmp)/"draft.ids"
        ids.write_bytes(vocab.select((cache/FREQ).read_bytes()))
        os.environ.update(OMP_PROC_BIND="close", OMP_PLACES="cores", VOLNA_DRAFT_IDS=str(ids),
                          VOLNA_CPU_HEAD4="1", VOLNA_CPU_VNNI="1")
        # One worker at a time. Each block has 22 writing and 4 tool requests.
        for reverse in (False, True):
            subset = [t for t in trials if t[3] == reverse]
            if len(subset) != 26:
                raise ValueError("Unexpected trial schedule")
            order = SIDES[::-1] if reverse else SIDES
            results = {s: block(cfg, subset, s == "volna") for s in order}
            for trial, a, b in zip(subset, results["original"], results["volna"]):
                category, lang, index = trial[:3]
                pairs.append(dict(category=category, lang=lang, index=index, first=order[0],
                                  cap=tools.CAP if category == "calls" else matrix.measure.CAP,
                                  match=a[0] == b[0], original=a[1], volna=b[1]))
    return dict(variant=variant, cpu=cpu["model"], threads=16, sha256=hashes, pairs=pairs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--variant", choices=("original", "heretic"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = run(args.cache.resolve(), args.variant)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(sum(p["match"] for p in report["pairs"]), "of 52 pairs matched")
