# Wide80 · Tool-call generation on Apple M4 Max

[Back to Volna AI](../../README.md) · [Benchmark code](../../public_cli/tools.py) · [Request example](../../examples/inventory.json)

![9.11× faster decoding and 80.6% less time per batch on the release test](../../assets/agent.svg)

When a local agent needs to check four products, the model can spend more time writing the same tags and field names than deciding which values to use. Wide80 builds candidate sequences from the supplied schema and identifiers. LFM3 verifies the candidates in parallel, accepting only the matching prefix. A pass checks up to 79 proposed tokens plus the current token. There is no separate draft model running in this path.

## Try it locally

Run from the project root. These commands use the Mac installer, keep results local and never execute a tool. The first launch downloads the text package shared with chat.

```bash
/bin/bash Tools.command --benchmark --output my-run.json
/bin/bash Tools.command --input examples/inventory.json
/bin/bash Tools.command --input examples/inventory.json --original
```

The benchmark refuses to overwrite an existing file. Omit `--output` for terminal results only. Use `--input` to write the model's proposed XML calls to standard output. Diagnostics go to standard error. The [predictor](../../wide/predict.py) targets single-function schemas with one to three required string fields, repeated groups of short identifiers and predictable formatting. If the input is ambiguous, the predictor can return no proposals. The 320-token output cap favors small batches.

## Results with stock LFM3-1.7B QAD-Q4_0

| Run | Original tok/s | Wide80 tok/s | Decode ratio | Original ms | Wide80 ms | Time ratio | Exact replies |
|:---|---:|---:|---:|---:|---:|---:|---:|
| [Release · English](release.json) | 216.27 | 1,974.44 | 9.13× | 730.78 | 137.44 | 5.32× | 4/4 |
| [Release · Russian](release.json) | 216.29 | 1,966.68 | 9.09× | 737.52 | 147.10 | 5.01× | 4/4 |
| [Release · pooled](release.json) | **216.28** | **1,970.55** | **9.11×** | **734.15** | **142.27** | **5.16×** | **8/8** |
| [Earlier · nominal](nominal.json) | 217.23 | 1,932.23 | 8.90× | 733.85 | 145.89 | 5.03× | 8/8 |
| [Earlier · elevated thermal state](warm.json) | 199.09 | 1,527.98 | 7.67× | 808.46 | 180.18 | 4.49× | 8/8 |

The pooled row combines the two languages above it. All rows use the original Liquid AI weights. The earlier snapshots retain the stock pairs from a larger four-worker comparison. The release has two workers. This difference and changes in system load prevent isolating temperature as the cause of the variation.

### What the timer covers

- One warm worker per mode on a 32-core M4 Max GPU, 36 GiB unified memory, AC power, 4 CPU threads, 4096-token context and 512-token microbatch. All 25 layers ran on GPU. Logs confirm the Wide80 kernel and no DFlash2 in the workers.
- Two schemas, `truck_eta` with five vehicles and `check_stock` with four product records. Each runs in English and Russian, twice. The order of the two modes alternates and reverses in round two. The eight replies per mode contain 36 call records across four distinct prompts.
- The model receives only the prompt and, for Wide80, candidates prepared from the input. Each output is checked for syntax, argument names, values, order and end of sequence. Input IDs, output IDs and stop conditions must match Original. The reports store comparison hashes.
- Decode throughput pools **1,152 tokens after the first token of each reply** over the measured decode time. Mean batch time includes candidate preparation, prompt processing, first token and generation. The first token alone took 67.73 ms with Original and 68.71 ms with Wide80.
- These are small, repetitive batches. Other schemas, open-ended decisions and a single short call can see different gains. There is no network request, API execution, database access or result synthesis in the timer.

## For agent builders

At the measured batch size the model returned its proposed actions about **592 ms sooner**. The host can validate the four or five calls and start independent lookups as soon as they are ready. Where a typed program already has all the arguments and requires no interpretation, direct calls may be simpler.

Treat model output as untrusted. Check allowed tools and arguments in the host, enforce user permissions and obtain confirmation for consequential actions. This release is an inference component. Scheduling, memory, tool execution and the final response belong to the host.

The offline check `python3 -I -B public_cli/test_tools.py` verifies the release rollups, input/output signatures, dispatch evidence, fixtures and validation failures. It does not run the model.
