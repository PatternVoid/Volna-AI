# Volna Mac Benchmark

Compare **Original → Volna** on the same Mac, prompts and weights. Version **1.0.2** measures English and Russian prose, math, Python, tables, JSON and tool calls on LFM3-1.7B, LFM3-VL-2B and LFM3-Omni-2B. All three models receive text only. [Media tests](https://volna.patternvo.id/mac#media) run separately.

[Download the Mac benchmark](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.2/Volna-Mac-Benchmark-v1.0.2.zip) · [M4 Max reference](https://volna.patternvo.id/mac#reports) · [Community medians](https://volna.patternvo.id/community) · [Linux CPU tests](https://volna.patternvo.id/linux)

## Help test more Apple chips

Our reference machine is a single M4 Max. We need measurements from every Apple silicon chip, especially fanless MacBook Air and Mac mini. A slowdown helps us identify where to change the defaults. Plug in your Mac, turn off Low Power Mode and close GPU-heavy apps for comparable results.

## Run from the project folder

Use an Apple silicon Mac with macOS 13.3+, at least 8 GiB of unified memory, native Python 3.9+ and Apple Command Line Tools (`xcode-select --install`). First launch verifies the downloads and builds locally. Allow about 3.8 GB for all three stock models and drafts (1.3 GB for text alone), plus build files. The installer uses CMake 3.24+ or downloads a pinned copy. Verified files live in `~/Library/Application Support/Volna`.

> [!IMPORTANT]
> **Benchmark.command automatically sends one validated summary per model and weight set to Volna.** The operator receives each new summary and receipt ID in a private Telegram chat for review. Prompts, replies and raw measurements stay local. Use `bash Benchmark.command --local --open` to skip submission. [See what gets sent](#automatic-submission-and-local-reports).

Double-click `Benchmark.command` to run Standard on all three models, including any Heretic weights already installed. Use this command to test only stock weights.

```bash
/bin/bash Benchmark.command --standard --variant original --open
```

### What Standard runs

1. **72 timed prose replies.** Each of three modes runs six English and six Russian prompts twice. The second round reverses both mode and prompt order. This is the original two-round test.
2. **104 more timed replies.** The same [suite as Matrix.command](https://github.com/PatternVoid/Volna-AI/blob/main/benchmarks/workloads/README.md) runs 52 pairs. Each pair compares Original with one accelerated mode on the same prompt. Each language gets six prose pairs and four pairs each for math, Python, tables, JSON and tool calls. Each of two tool requests runs twice. This stage reuses the prose prompts in a different order and times them separately.

| Run | Timed replies per model and weight set | All three stock models | All three with both weight sets |
|:---|---:|---:|---:|
| Standard (default) | 176 | 528 | 1,056 |
| `--standard --prose-only` | 72 | 216 | 432 |
| `--quick` | 12 | 36 | 72 |

Use `bash Benchmark.command --standard --prose-only --variant original --open` to repeat the earlier stock test. Quick runs four prose prompts once per mode. Neither option runs the extra pairs. The standalone `Matrix.command` and `Tools.command` tests always keep results local.

### Read the gains by task

Select **Six workloads** in the overview or **Compare six workloads** in a model report. Under **Speed by workload**, use the English or Russian table. Each arrow shows Original → Volna on one weight set.

| Column | What to look for |
|:---|:---|
| Decode and Ratio | Higher tok/s means faster generation after the first token. Below 1× means Original was faster. A single mismatch hides the ratio for the row. |
| To stop | Lower is better. Mean milliseconds include processing the prompt and preparing the answer in a running engine. Loading weights, grading and executing tools are outside the timer. |
| Exact | Pairs with identical input and output tokens and stop reasons. Both answers can still be wrong. |
| Passed | Volna replies that passed the task check. Prose is ungraded. Failed checks still contribute to the timings. |
| EOS | Volna replies that ended naturally. The remaining replies reached 320 tokens for calls or 192 for other tasks. |
| Peak and Thermal | Highest available GPU temperature sampled for Volna and worst macOS thermal state across both modes. Missing measurements appear as dashes. |

The [checks](https://github.com/PatternVoid/Volna-AI/blob/main/benchmarks/workloads/README.md#what-the-checks-measure) cover Python syntax, expected numbers in math and the requested values and structure in tables and JSON. Tool checks cover two repeated schemas and verify the ordered calls and arguments. The benchmark never executes generated code or functions. These small checks cannot establish general model accuracy or predict the speed of an entire agent.

## Choosing models and weights

```bash
bash Benchmark.command --quick
bash Benchmark.command --model text --variant original
bash Benchmark.command --model vl --variant original --local
bash Benchmark.command --model omni --variant both
bash Benchmark.command --model text --heretic
```

`--model` accepts `all` (default), `text`, `vl` or `omni`. The default `--variant auto` includes each original and its local Heretic counterpart when present. Choose `original`, `heretic` or `both` to require a particular set. Use `--heretic` as a shortcut for `--variant heretic`. An explicit request for Heretic or both weight sets installs any missing variants in the Volna cache. Volna verifies a 17–20 MB change package from the release, builds a separate GGUF locally and checks SHA-256. Keep about 1.05 GB free per modified model. For existing verified `text.gguf`, `vl.gguf` and `omni.gguf` files, use a directory specified by `--weights` or `models/heretic` in the checkout. These custom locations require the files in advance. Model files are never uploaded. A failed model is reported separately. Excessive thermal pressure stops the remaining queue.

The client tests one model and weight set at a time. Omni may require a separate engine build for DSpark.

## Automatic submission and local reports

The client sends each summary over HTTPS after measuring that model and weight set. It never scans previous reports for upload. The legacy `--share` flag still works. For a local run with the report open and no submission, use the following command.

```bash
bash Benchmark.command --local --open
```

To submit a specific saved summary after reviewing it, or retry after a network failure, use the current client. Existing `share.json` files work without repeating the benchmark.

```bash
bash Benchmark.command --send "/path/to/share.json"
```

The client first sends the SHA-256 digest of the summary to request a single-use ticket. It then sends the summary with that ticket. The ticket expires after 90 seconds. If your network changes during the upload, retry with `--send`.

Each run creates a folder under `~/Library/Application Support/Volna/macbench/reports`. For a batch, open the top-level `report.html` for a comparison or a subfolder such as `omni-heretic` for the individual files.

| File | Contents |
|---|---|
| `report.html` | Standalone charts, comparison and warnings |
| `details.json` | Summary, prose measurements, token comparison hashes, fan readings and Metal evidence |
| `matrix/` | Local measurements for all 52 pairs. These files can contain generated text. |
| `share.json` | Summary for submission, created only for results passing the submission checks |

A full run uses `volna-mac-v3`. The **same summary** contains both stages.

- Mac family, chip, RAM, GPU core count when available, macOS major version, power settings, model, weights and test protocol.
- Per prose mode, token counts and agreement, decode rates overall and by language, first-token and total times, temperature, thermal state, GPU power and energy metrics where available.
- Per workload and language, both decode rates and mean times to stop, pair and match counts, Volna task passes and natural stops, peak Volna GPU temperature and maximum thermal state across both modes.

**If the initial prose test fails validation**, including a token mismatch, Volna skips the second stage and sends nothing for that combination. A mismatch in the second stage is included in the counts and hides only that row’s ratio. If the second stage fails to complete, Volna can still submit the validated prose results. Prose-only summaries use `volna-mac-v1` for stock LFM3-1.7B and `volna-mac-v2` for the other combinations.

The upload excludes prompts, generated text, usernames, paths, serial numbers, raw traces, per-case hashes and persistent device IDs. The endpoint sees a source address for delivery and rate limiting. The database stores the summary, its hash and aggregate write counts without IP addresses. Individual reports have no public read endpoint. Duplicate summaries count once. Hashes of rejected reports can block retries for up to seven days.

[Community comparisons](https://volna.patternvo.id/community) show **prose medians from at least three approved reports** under stable conditions. A single Mac can contribute several runs. Groups match Mac family, chip, GPU cores, RAM, macOS major version, model, weights, suite and baseline output token count. Quick and Standard stay separate. Eligible runs use AC power, Low Power Mode off and nominal thermal state. The workload breakdown requires at least three comparable extended reports with nominal thermal readings across all twelve rows. These results are self-reported.

## Why the extra modes?

**Original** (`greedy` in JSON) generates one token at a time with the selected target weights. Stock and Heretic refer to the weights. All ratios use the matching Original baseline.

- On LFM3-1.7B and VL, **Fast** and **Flow** use DFlash2 with an eight-position tree. Comparing the two isolates Flow’s extra Metal verifier and parallel matrix work.
- On Omni, **Fusion** and **Spark** use [DSpark](https://huggingface.co/Soulfate24/LFM3-Omni-2B-DSpark-Paretrix-GGUF). Spark reuses predictions and changes GPU scheduling. Both modes recheck close decisions using the accepted prefix. The timings include these checks.
- The paired tasks use **Flow** on text and VL, **Spark** on Omni and **Wide80** for calls on every model. Wide80 proposes repeated fields from the schema and request. The target verifies up to 80 positions at a time.

## What the numbers mean

Decode throughput divides the tokens after each first token by their summed decode time. Time to first token and time to stop are averages per answer. The initial prose test checks actual GPU offload and tree use, with a 4,096-token context, four CPU threads and a 512-token microbatch. Each mode runs in its own process with warm-ups. Standard pauses 15 seconds before each prose block and can pause five more times for thermal pressure.

For prose, read-only IOReport counters measure whole-GPU energy and performance states during the timed block, including prompt processing. CPU, display and other system energy are excluded. The top GPU mode comes from the available state indices. [Temperature channels](https://github.com/vladkens/macmon/issues/12) vary by chip. We use the median of available valid Tg readings after warm-up and after each answer. Start and end values average complete rounds. The paired tasks sample before and after each generation. Volna never changes fan or power settings.

Run `bash Benchmark.command --help` for all options. The bundle includes the client and build sources. Weights and the pinned llama.cpp source are fetched separately under their own terms.
