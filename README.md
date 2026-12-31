[![Volna AI · Local LFM3 inference on Apple silicon and Linux x86-64](assets/cover.png)](https://volna.patternvo.id/)

<div align="center">

**[Download Volna AI](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-AI-v1.0.0.zip)** &nbsp; · &nbsp; [Benchmark your Mac](#benchmark-your-mac) &nbsp; · &nbsp; [Website](https://volna.patternvo.id/) &nbsp; · &nbsp; [Russian results](docs/README.ru.md) &nbsp; · &nbsp; [MIT](LICENSE)

</div>

# Volna AI

**9.13× faster tool-call decoding on Apple M4 Max.** Volna AI prepared a batch of four or five function calls in **137.4 ms** on average, down from **730.8 ms** with the same LFM3-1.7B weights. A local agent gets its next actions about **0.59 seconds sooner**.

[![Wide80 on LFM3-1.7B · 9.13× decode speed, 81.2% less time per batch, 4/4 exact English replies and 18 calls](assets/agent-en.svg)](benchmarks/tool-calls/README.md)

Volna runs Liquid AI’s LFM3 models locally on Apple silicon and Linux x86-64. Use the Mac runtime to draft tool calls, read images, transcribe recordings or generate text at **351.2 tok/s** on our M4 Max. On Linux, the text model runs entirely on CPU. All local timings on this page use English prompts.

[How it helps a local agent](#why-local-agents-benefit) · [Text results](#apple-m4-max-results) · [CPU results](#cpu) · [Model quality](#quality)

## Run on a Mac

Use an Apple silicon Mac with **8 GiB or more**, macOS 13.3+, native Python 3.9+ and Apple Command Line Tools. If you need the tools, run `xcode-select --install` once and finish the installer.

```bash
git clone https://github.com/PatternVoid/Volna-AI.git
cd Volna-AI
/bin/bash Volna.command --ask "Why do ocean waves break near the shore?" --stats
```

The first launch downloads roughly 1.3 GB of text weights, verifies the files and builds the Metal engine. Allow a few minutes. Volna fetches CMake if needed. No model account or pip install required. The cache lives in `~/Library/Application Support/Volna`.

Run `/bin/bash Volna.command` for a prompt loop. Each line starts a fresh conversation. Type `/exit` to quit. **Chat and media stay local.** Only the benchmark has a results uploader.

<details>
<summary><strong>Switch models, compare modes or try a photo and a recording</strong></summary>

```bash
/bin/bash Volna.command --mode original --ask "Explain ocean tides." --stats
/bin/bash Volna.command --mode flow --ask "Explain ocean tides." --stats
/bin/bash Volna.command --family vl --ask "Write a short lighthouse story."
/bin/bash Volna.command --family omni --ask "Why is the ocean salty?"
```

For files, put the path last. Media uses a separate build with a media projector. Both models return text.

```bash
/bin/bash Media.command vl --ask "Describe the chart in this photo." chart.png
/bin/bash Media.command omni --ask "Transcribe this recording." memo.wav
```

| Model | Inputs | Draft | Text modes |
|:---|:---|:---|:---|
| LFM3-1.7B | Text | DFlash2 | Original · Fast · **Flow** |
| LFM3-VL-2B | Text, image | DFlash2 | Original · Fast · **Flow** |
| LFM3-Omni-2B | Text, image, audio | DSpark | Original · Fusion · **Spark** |

Bold shows the default accelerated text mode. Use `--cap 192` to match the benchmark output limit.

</details>

## Turn on Heretic

Double-click **Heretic.command** on a Mac or add one flag. Switch back by omitting it.

```bash
/bin/bash Volna.command --heretic --stats
/bin/bash Volna.command --family vl --heretic --ask "Draft a catalog entry."
/bin/bash Volna.command --family omni --heretic --ask "Write a radio script."
```

Heretic uses modified LFM3 weights intended to reduce refusals. On first use Volna downloads a **17–20 MB** model-specific update, applies it to a separate local copy and checks the result. Allow an extra 1.05 GB per model. Responses can change and refusals can still occur. [Setup, behavior and model license](docs/HERETIC.md)

## Why local agents benefit

Ask a personal assistant to check four inventory records. The language model writes a structured request for each item. Your app can validate the requests, query the inventory system and summarize the results. Volna shortens the first step.

**Original** writes one token at a time. **Wide80** uses the tool schema and the identifiers in your question to propose repeated fields in advance. LFM3 checks up to 80 positions in one pass. The model still decides which tokens to accept. No additional draft model runs for these calls.

| M4 Max · English | Original tok/s | Wide80 tok/s | Decode speedup | Mean time per batch |
|:---|---:|---:|---:|---:|
| [Release run](benchmarks/tool-calls/release.json) | 216.27 | **1,974.44** | **9.13×** | 730.8 → **137.4 ms** |
| [Earlier run](benchmarks/tool-calls/nominal.json) | 218.61 | 1,929.16 | **8.82×** | 726.2 → 141.2 ms |
| [Elevated thermal state](benchmarks/tool-calls/warm.json) | 198.62 | 1,529.04 | **7.70×** | 806.0 → 175.0 ms |

In the release run, **4/4 batches matched Original** and all **18 calls** had the expected arguments. We ran two English tasks twice each, checking inventory for four items and arrival times for five trucks. Decode speed excludes the first token. Including prompt processing and the first token, **batch preparation took 81.2% less time**. Timing ends before the app executes any calls.

Try the benchmark and read the `EN` row, or supply a [schema and request](examples/inventory.json). Both commands stay local and only generate proposed calls.

```bash
/bin/bash Tools.command --benchmark
/bin/bash Tools.command --input examples/inventory.json
```

**Why use this model for an agent?** The target file is about 1.05 GB. In [Liquid AI’s BFCL v4 evaluation](https://arxiv.org/pdf/2612.00514#page=25), LFM3-1.7B scored **71.39** on function calling, compared with **55.12** for Qwen3.5-4B and **62.83** for Qwen3.5-9B. Those scores measure BF16 model quality. The speed ratios above compare two ways to run the same quantized LFM3 locally. Other models have no head-to-head timing in this test.

[Inspect the protocol and limits](benchmarks/tool-calls/README.md) · [Read the predictor](wide/predict.py) · [Read the verifier](wide/verify.h)

## Benchmark your Mac

**Help us measure how performance changes across M-series Macs.** We have a full M4 Max run. A Mac mini, a fanless MacBook Air or an older Pro can tell us how much of that gain survives on other chips and cooling systems.

> [!IMPORTANT]
> **Benchmark.command automatically submits a validated summary** to [Volna](https://volna.patternvo.id/) for review. The operator receives it in a private Telegram chat. It includes Mac specs, test settings, speed, token agreement, power and thermal metrics. Prompts, replies, paths, serial numbers and raw traces stay local. Add `--local` to skip submission. [Details and data fields](macbench/README.md#automatic-submission-and-local-reports)

In the project folder, plug in your Mac, disable Low Power Mode and close heavy GPU workloads. Run the same test as this release.

```bash
/bin/bash Benchmark.command --standard --variant original --open
```

The three stock models take about **3.8 GB** of weight downloads in total. The report opens locally with throughput, time to first token, full reply time, GPU temperature and energy per 1,000 tokens.

| What you want | Command |
|:---|:---|
| Quick sample on the text model | `/bin/bash Benchmark.command --quick --model text --open` |
| Full run with no submission | `/bin/bash Benchmark.command --standard --variant original --local --open` |
| Compare stock and Heretic | `/bin/bash Benchmark.command --variant both --open` |

[Download the standalone Mac benchmark](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-Mac-Benchmark-v1.0.0.zip) · [Read the instructions](macbench/README.md) · [See the prompts](experiments/stride/corpus.py)

## Apple M4 Max results

**351.2 tokens/s on English prose.** On a MacBook Pro with M4 Max, Flow increased LFM3-1.7B throughput from 216.6 to **351.2 tokens/s**. The average reply took **596 ms**, down from 932 ms. All 12 Flow replies matched Original token for token.

[![M4 Max · LFM3-1.7B on English prose · Original 216.6 to Flow 351.2 tok/s](assets/decode-en.svg)](benchmarks/m4-max/text-original/details.json)

[Download the offline results](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-M4-Max-v1.0.0.zip) · [Inspect the measurements](benchmarks/m4-max) · [Read the protocol](benchmarks/README.md)

**108 timed English replies** across three models, three modes and two passes over six writing prompts. All **72 accelerated replies** matched Original on token IDs and stop conditions. This checks output fidelity on the tested cases. Factual accuracy requires a separate evaluation.

| Stock model · mode | Original tok/s | Volna tok/s | Speedup | First token (ms) | Full reply (ms) | Exact |
|:---|---:|---:|---:|---:|---:|---:|
| [LFM3-1.7B](benchmarks/m4-max/text-original/details.json) · **Flow** | 216.6 | **351.2** | **1.62×** | 49.3 → 51.5 | 932 → **596** | 12/12 |
| LFM3-1.7B · Fast | 216.6 | 331.4 | 1.53× | 49.3 → 50.4 | 932 → 627 | 12/12 |
| [LFM3-VL-2B](benchmarks/m4-max/vl-original/details.json) · **Flow** | 215.5 | **313.1** | **1.45×** | 49.4 → 50.7 | 895 → **632** | 12/12 |
| LFM3-VL-2B · Fast | 215.5 | 297.7 | 1.38× | 49.4 → 46.6 | 895 → 659 | 12/12 |
| [LFM3-Omni-2B](benchmarks/m4-max/omni-original/details.json) · **Spark** | 216.0 | **261.4** | **1.21×** | 48.6 → 51.6 | 925 → **776** | 12/12 |
| LFM3-Omni-2B · Fusion | 216.0 | 249.6 | 1.16× | 48.6 → 52.3 | 925 → 811 | 12/12 |

**Original** runs the same target weights in the same engine, one token at a time, with drafting off. Each table row uses only `lang: en` records from the linked run. Throughput counts decode tokens after the first token. Arrows show mean times from Original to the accelerated mode. All three models received **text input only**.

MacBook Pro · Apple M4 Max · 32 GPU cores · 36 GiB · AC power · nominal macOS thermal state throughout the samples. [All nine results, including temperature and energy](benchmarks/README.md)

## How Volna gets faster

1. **Propose several continuations.** A small DFlash2 or DSpark model predicts likely next tokens and arranges them in a tree. The target checks multiple positions in a pass.
2. **Keep the target in control.** The engine commits the accepted prefix. For close decisions it rechecks the prediction against the accepted context. The benchmark compares token IDs and stop conditions against Original.
3. **Reduce GPU work.** Flow combines paired quantized matrix loads, a native Metal verifier and concurrent feature projection. Spark adapts the tree for Omni. The shipped benchmark uses the same profile for every run of a given mode.

Explore the [tree implementation](wide/tree.h), [Metal kernels](metal), [mode settings](wide/draft_profile.py) and [verification code](macbench/measure.py).

<a id="cpu"></a>

## Linux x86-64 · CPU only

On Ubuntu 24.04, from the project folder, install the build tools and run the local calibration once.

```bash
sudo apt install build-essential cmake python3 curl tar libdigest-sha-perl
/bin/bash Ubuntu.command --cpu --tune
/bin/bash Ubuntu.command --cpu --ask "Explain binary search."
/bin/bash Ubuntu.command --cpu --lab --card
```

For prose on the tested Intel Xeon Gold 5412U, choose `--original`. The CPU suite uses a different mix of prompts and worker configurations. [See CPU settings and results for tool calls, code and prose](benchmarks/README.md#xeon-cpu) · [Raw results](benchmarks/xeon/results.json)

<a id="quality"></a>

## Why LFM3-1.7B?

At 1.7 billion parameters, LFM3 led this group on instruction following, function calling and LiveCodeBench v6. Qwen3.5-9B led on repository fixes and graduate-level science.

| Benchmark | LFM3-1.7B | MiniCPM5-2B | Gemma 4 E4B | Qwen3.5-4B | Qwen3.5-9B |
|:---|---:|---:|---:|---:|---:|
| IFEval · instructions | **96.66** | 87.83 | 90.02 | 92.52 | 92.08 |
| BFCL v4 · function calls | **71.39** | 62.65 | 48.25 | 55.12 | 62.83 |
| LiveCodeBench v6 · coding | **73.46** | 70.52 | 71.00 | 61.99 | 69.86 |
| SWE-bench Verified · OpenCode | 43.40 | 34.80 | 0.50 | 41.20 | **51.20** |
| GPQA Diamond · science | 63.37 | 65.15 | 57.88 | 75.76 | **80.40** |

[Liquid AI evaluated these models in BF16 using vLLM](https://arxiv.org/pdf/2612.00514#page=25). Higher scores are better. Volna measures local inference speed separately.

**Math on the 1.05 GB model.** In [Liquid AI’s quantization study](https://arxiv.org/pdf/2612.00514#page=45), LFM3-1.7B scored **95.0** on MATH-500 with QAD-Q4_0, versus 94.2 with Q4_K_M and 96.6 with BF16. The study used thinking mode on AMD MI325X GPUs. File size excludes the draft model and runtime memory.

## Contribute

Run the [Mac benchmark](#benchmark-your-mac) or [open an issue](https://github.com/PatternVoid/Volna-AI/issues) with your chip, OS, mode and a minimal reproduction. Please remove private paths and content from logs. To check a change without downloading weights, run `/bin/bash tests/run.sh`. To verify the published measurements, run `python3 benchmarks/verify.py`.

[Volna AI brand kit](assets/brand/README.md) · [Releases](https://github.com/PatternVoid/Volna-AI/releases) · [Website](https://volna.patternvo.id/)

[Pattern Void](https://patternvo.id/) publishes the Volna AI code under the [MIT license](LICENSE). The [model weights and third-party components](THIRD_PARTY_NOTICES.md) have their own terms. The release contains source and installers. Weights download separately.
