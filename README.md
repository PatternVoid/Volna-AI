[![Volna AI · Local LFM3 inference on Apple silicon](assets/cover.png)](https://volna.patternvo.id/mac)

<div align="center">

**[Download Volna AI](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.2/Volna-AI-v1.0.2.zip)** &nbsp; · &nbsp; [Run on a Mac](#run-on-a-mac) &nbsp; · &nbsp; [Benchmark your Mac](#benchmark-your-mac) &nbsp; · &nbsp; [iPhone](#iphone) &nbsp; · &nbsp; [Android](#android) &nbsp; · &nbsp; [Mac reports](https://volna.patternvo.id/mac#reports) &nbsp; · &nbsp; [Russian results](docs/README.ru.md) &nbsp; · &nbsp; [MIT](LICENSE)

</div>

# Volna AI

**We got Liquid AI’s LFM3-1.7B running up to 9× faster, fully on-device.** It hits **1,974 tok/s on an M4 Max** and **261 tok/s on an iPhone 15 Pro** on repetitive tool calls. Ordinary text runs at **351 tok/s on the Mac (1.6×)** and **63 tok/s on the iPhone (1.7×)**.

Run Liquid AI’s LFM3 models locally on **Apple silicon**. Write text, prepare tool calls for a personal agent, read images or transcribe audio. Volna uses Metal and keeps your prompts and files on your Mac.

**iPhone and Android.** Build the Volna Lab benchmark from source to run the same weights on your phone. Tool calls decoded **2.51× faster on a Samsung SM-G986B**. [iPhone results](#iphone) · [Android results](#android)

| Apple M4 Max · stock LFM3-1.7B | What we measured in English |
|:---|:---|
| **[9.13× faster tool-call decoding](#why-local-agents-benefit)** | 216.27 → 1,974.44 tok/s on two repeated schemas. All four batches matched Original. |
| **[351 tok/s on prose](#apple-m4-max-results)** | 216.6 → 351.2 tok/s with Flow. All 12 replies matched Original and reached the 192-token limit. |
| **[81% less time to prepare calls](https://volna.patternvo.id/mac#tools)** | 730.8 → 137.4 ms per batch of four or five calls, including the prompt and first token. Execution is separate. |

**Original** uses the same engine and weights, one token at a time. Decode speed excludes the first token. The two tool metrics describe the same run on one MacBook Pro with 32 GPU cores.

**Have an Apple silicon Mac?** [Benchmark your chip](#benchmark-your-mac) and help us find where Volna speeds up or slows down. We need results from every chip and cooling design, especially MacBook Air and Mac mini.

[Models and modes](#modes) · [Heretic](#turn-on-heretic) · [Six workloads](#six-workloads-on-the-same-m4-max) · [Images and audio](#images-and-audio) · [Model quality](#quality) · [Linux CPU](#cpu) · [iPhone 15 Pro](#iphone) · [Samsung](#android)

<a id="platforms"></a>

## Mac, Linux, iPhone and Android

**Wide80 cut the time to prepare a batch of tool calls by 49–81%** across four devices. For prose, Flow helped on the two Apple GPUs. Original was faster on the Xeon and Samsung CPUs.

[Inside the Android test](docs/ANDROID.md) · [How we compare devices](benchmarks/platforms/README.md) · [Russian prompts](docs/README.ru.md#platforms)

| Device | Prose tok/s | Prose × | Tool calls tok/s | Calls × | Batch ms |
|:---|---:|---:|---:|---:|---:|
| [MacBook Pro · M4 Max](#apple-m4-max-results) | 216.6 → 351.2 | 1.62× | 216.3 → 1974.4 | **9.13×** | 731 → 137 (−81%) |
| [Xeon Gold 5412U](#cpu) | 106.3 → 99.5 | — (3/6) | 102.6 → 358.4 | **3.49×** | 1710 → 630 (−63%) |
| [iPhone 15 Pro · A17 Pro](#iphone) | 37.5 → 62.8 | 1.68× | 37.0 → 261.4 | **7.07×** | 4328 → 976 (−77%) |
| [Samsung · Exynos 990](#android) | 15.6 → 8.5 | 0.54× | 16.0 → 40.2 | **2.51×** | 10519 → 5363 (−49%) |

English prompts · stock LFM3-1.7B · **Original → Volna** on the same device. Rates exclude the first token. Batch time includes prompt processing and generation of four or five calls, ending before execution. All tool arguments passed. The Xeon prose ratio is withheld because only three of six replies matched. The phones ran one passage each, so compare modes within rows.

## Run on a Mac

Use an Apple silicon Mac with **8 GiB or more**, macOS 13.3+, native Python 3.9+ and Apple Command Line Tools. If you need the tools, run `xcode-select --install` once and finish the installer.

```bash
git clone https://github.com/PatternVoid/Volna-AI.git
cd Volna-AI
/bin/bash Volna.command --ask "Why do ocean waves break near the shore?" --stats
```

The first launch downloads roughly 1.3 GB of text weights, verifies the files and builds the Metal engine. Allow a few minutes. Volna fetches CMake if needed. No model account or pip install required. The cache lives in `~/Library/Application Support/Volna`.

Run `/bin/bash Volna.command` for a prompt loop. Each line starts a fresh conversation. Type `/exit` to quit. **Chat and media stay local.** Only the benchmark has a results uploader.

**Which mode should I use?** Leave the defaults on. Volna picks **Flow** for text with LFM3-1.7B and VL, and **Spark** for text with Omni. The [mode comparison](#modes) explains what the extra benchmark rows measure.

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

| Model | Inputs | Draft | Default for text |
|:---|:---|:---|:---|
| LFM3-1.7B | Text | DFlash2 | **Flow** |
| LFM3-VL-2B | Text, image | DFlash2 | **Flow** |
| LFM3-Omni-2B | Text, image, audio | DSpark | **Spark** |

Use `--cap 192` to match the benchmark output limit.

</details>

## Why local agents benefit

Ask a personal assistant to check four inventory records. The language model writes a structured request for each item. Your app can validate the requests, query the inventory system and summarize the results. Volna shortens the first step.

[![Wide80 on LFM3-1.7B · 9.13× decode speed, 81.2% less time per batch, 4/4 exact English replies and 18 calls](assets/agent-en.svg)](benchmarks/tool-calls/README.md)

**Original** writes one token at a time. **Wide80** uses the tool schema and the identifiers in your question to propose repeated fields in advance. LFM3 checks up to 80 positions in one pass. The model still decides which tokens to accept. No additional draft model runs for these calls.

| M4 Max · English | Original tok/s | Wide80 tok/s | Decode speedup | Mean time per batch |
|:---|---:|---:|---:|---:|
| [Release run](benchmarks/tool-calls/release.json) | 216.27 | **1,974.44** | **9.13×** | 730.8 → **137.4 ms** |
| [Earlier run](benchmarks/tool-calls/nominal.json) | 218.61 | 1,929.16 | **8.82×** | 726.2 → 141.2 ms |
| [Elevated thermal state](benchmarks/tool-calls/warm.json) | 198.62 | 1,529.04 | **7.70×** | 806.0 → 175.0 ms |

In the release run, **4/4 batches matched Original** and all **18 calls** had the expected arguments. We ran two English tasks twice each, checking inventory for four items and arrival times for five trucks. Decode speed excludes the first token. Including prompt processing and the first token, **batch preparation took 81.2% less time**. Timing ends before the app executes any calls. The comparisons used different worker setups, so heat alone cannot explain the differences between runs.

Try the benchmark and read the `EN` row, or supply a [schema and request](examples/inventory.json). Both commands stay local and only generate proposed calls.

```bash
/bin/bash Tools.command --benchmark
/bin/bash Tools.command --input examples/inventory.json
```

**Why use this model for an agent?** The target file is about 1.05 GB. In [Liquid AI’s BFCL v4 evaluation](https://arxiv.org/pdf/2612.00514v1#page=25), LFM3-1.7B scored **71.39** on function calling, compared with **55.12** for Qwen3.5-4B and **62.83** for Qwen3.5-9B. Those scores measure BF16 model quality. The speed ratios above compare two ways to run the same quantized LFM3 locally. Other models have no head-to-head timing in this test.

[View tool-call results](https://volna.patternvo.id/mac#tools) · [Inspect the protocol and limits](benchmarks/tool-calls/README.md) · [Read the predictor](wide/predict.py) · [Read the verifier](wide/verify.h)

## Apple M4 Max results

**351.2 tokens/s on English prose.** On a MacBook Pro with M4 Max, Flow increased LFM3-1.7B throughput from 216.6 to **351.2 tokens/s**. Generating 192 tokens took **596 ms** on average, down from 932 ms. All 12 Flow replies matched Original token for token.

[![M4 Max · LFM3-1.7B on English prose · Original 216.6 to Flow 351.2 tok/s](assets/decode-en.svg)](benchmarks/m4-max/text-original/details.json)

[Explore the results online](https://volna.patternvo.id/mac#standard) · [Inspect the measurements](benchmarks/m4-max) · [Read the protocol](benchmarks/README.md)

**108 timed English generations** across three models, three modes and two passes over six writing prompts. All **72 accelerated outputs** matched Original on token IDs and stop conditions. **96 of 108 reached the 192-token cap.** The table compares the default on each model with Original.

| Stock model · mode | Original tok/s | Volna tok/s | Speedup | First token (ms) | Time to stop (ms) | Exact |
|:---|---:|---:|---:|---:|---:|---:|
| [LFM3-1.7B](benchmarks/m4-max/text-original/details.json) · **Flow** | 216.6 | **351.2** | **1.62×** | 49.3 → 51.5 | 932 → **596** | 12/12 |
| [LFM3-VL-2B](benchmarks/m4-max/vl-original/details.json) · **Flow** | 215.5 | **313.1** | **1.45×** | 49.4 → 50.7 | 895 → **632** | 12/12 |
| [LFM3-Omni-2B](benchmarks/m4-max/omni-original/details.json) · **Spark** | 216.0 | **261.4** | **1.21×** | 48.6 → 51.6 | 925 → **776** | 12/12 |

**Original** runs the same target weights in the same engine, one token at a time, with drafting off. Each table row uses only `lang: en` records from the linked run. Throughput counts decode tokens after the first token. Arrows compare means. The first token is timed inside the engine. Time to stop includes processing the prompt and generating up to 192 tokens or an earlier end marker. The CLI prints the output when generation stops. All three models received **text input only**.

<a id="modes"></a>

<details>
<summary><strong>Why does the benchmark also run Fast and Fusion?</strong></summary>

The extra modes show which optimizations save time on your GPU. Each comparison uses the same target weights and draft model.

- **Fast → Flow** on LFM3-1.7B and VL. Both use DFlash2 to propose a tree with eight positions. Fast groups independent rechecks. Flow adds a native Metal verifier and runs part of the matrix work in parallel. On our M4 Max, that last step took LFM3-1.7B from **331.4 to 351.2 tok/s**.
- **Fusion → Spark** on Omni. Both use DSpark. Fusion combines GPU operations. Spark also reuses predictions and changes how the GPU schedules the work. That took Omni from **249.6 to 261.4 tok/s** on the same prompts.

For everyday use, omit `--mode`. To isolate the difference, try `--mode fast` or `--family omni --mode fusion` with the same prompt. The benchmark runs these comparisons automatically.

| Stock model · mode | Original tok/s | Volna tok/s | Speedup | First token (ms) | Time to stop (ms) | Exact |
|:---|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B · Fast | 216.6 | 331.4 | 1.53× | 49.3 → 50.4 | 932 → 627 | 12/12 |
| LFM3-VL-2B · Fast | 215.5 | 297.7 | 1.38× | 49.4 → 46.6 | 895 → 659 | 12/12 |
| LFM3-Omni-2B · Fusion | 216.0 | 249.6 | 1.16× | 48.6 → 52.3 | 925 → 811 | 12/12 |

</details>

MacBook Pro · Apple M4 Max · 32 GPU cores · 36 GiB · AC power · nominal macOS thermal state throughout the samples. [Compare temperature and energy](https://volna.patternvo.id/mac#thermals) · [All nine results](benchmarks/README.md)

### Six workloads on the same M4 Max

A separate run compared stock and Heretic weights across all three models. All **156 English pairs** matched within their weight set. Here is the stock LFM3-1.7B portion. We include every output, even when it failed the task or reached the limit.

| English task | Original tok/s | Volna tok/s | Speedup | Task check in both modes |
|:---|---:|---:|---:|:---|
| Prose | 215.4 | 344.4 | 1.60× | 6 prompts, ungraded |
| Markdown tables | 215.7 | 937.6 | 4.35× | 3/4 correct tables |
| JSON | 216.7 | 763.2 | 3.52× | 4/4 correct arrays |
| Python | 216.7 | 627.9 | 2.90× | 1/4 parsed |
| Math | 216.1 | 610.7 | 2.83× | 0/4 passed the number checks |
| Tool calls | 217.2 | 1,971.7 | 9.08× | 4/4 valid batches |

**For this tool format, choose LFM3-1.7B.** VL and Omni each passed 0/4 batch checks on both weight sets. The scripts check Python syntax only. All four stock 1.7B math outputs hit the 192-token limit. Matching Original measures consistency, and these small task checks give no general accuracy score.

[Compare all models and weights online](https://volna.patternvo.id/mac#reports) · [English timings and checks](benchmarks/workloads/README.md) · [Download paired timings](benchmarks/workloads/pairs.csv)

### Images and audio

On three images, stock VL decoded at **470.2 tok/s** with an eight-position tree, up from 220.1. Mean time including image processing fell from 515 to 301 ms. Across the media suite, all 96 accelerated outputs matched Original. Of 128 timed generations, 88 reached the 96-token limit. The test measures speed and agreement. We did not grade transcription or image understanding.

[Compare images, audio and combined input](https://volna.patternvo.id/mac#media) · [Media test protocol](benchmarks/media/README.md)

## How Volna gets faster

1. **Propose several continuations.** A small DFlash2 or DSpark model predicts likely next tokens and arranges them in a tree. The target checks multiple positions in a pass.
2. **Keep the target in control.** The engine commits the accepted prefix. For close decisions it rechecks the prediction against the accepted context. The benchmark compares token IDs and stop conditions against Original.
3. **Reduce GPU work.** Flow combines paired quantized matrix loads, a native Metal verifier and concurrent feature projection. Spark adapts the tree for Omni. The shipped benchmark uses the same profile for every run of a given mode.

**What comes from Liquid AI, and what we have not compared.** Liquid AI trained LFM3 and the DFlash2 draft models. It also publishes its own engine, [lfm3-metal](https://github.com/Liquid4All/lfm3-metal), and reports [1,353 tok/s on an M5 Max](https://www.liquid.ai/blog/lfm3-dflash2), up from 400 without a draft. That test uses a newer chip, different prompts, sampling and a 15-position tree. We have no head-to-head result against lfm3-metal. Volna builds on a patched llama.cpp, and every Volna ratio on this page is against Original in the same build.

Explore the [tree implementation](wide/tree.h), [Metal kernels](metal), [mode settings](wide/draft_profile.py) and [verification code](macbench/measure.py).

## Turn on Heretic

Double-click **Heretic.command** on a Mac or add one flag. Switch back by omitting it.

```bash
/bin/bash Volna.command --heretic --stats
/bin/bash Volna.command --family vl --heretic --ask "Draft a catalog entry."
/bin/bash Volna.command --family omni --heretic --ask "Write a radio script."
```

Heretic uses modified LFM3 weights intended to reduce refusals. On first use Volna downloads a **17–20 MB** model-specific update, applies it to a separate local copy and checks the result. Allow an extra 1.05 GB per model. Responses can change and refusals can still occur. [Setup, behavior and model license](docs/HERETIC.md)

<a id="quality"></a>

## Why LFM3-1.7B?

In Liquid AI’s evaluation, LFM3-1.7B led the five models below on IFEval, BFCL v4 and LiveCodeBench v6. Qwen3.5-9B led on repository fixes and graduate-level science.

| Benchmark | LFM3-1.7B | MiniCPM5-2B | Gemma 4 E4B | Qwen3.5-4B | Qwen3.5-9B |
|:---|---:|---:|---:|---:|---:|
| IFEval · instructions | **96.66** | 87.83 | 90.02 | 92.52 | 92.08 |
| BFCL v4 · function calls | **71.39** | 62.65 | 48.25 | 55.12 | 62.83 |
| LiveCodeBench v6 · coding | **73.46** | 70.52 | 71.00 | 61.99 | 69.86 |
| SWE-bench Verified · OpenCode | 43.40 | 34.80 | 0.50 | 41.20 | **51.20** |
| GPQA Diamond · science | 63.37 | 65.15 | 57.88 | 75.76 | **80.40** |

[Liquid AI evaluated these models in BF16 using vLLM](https://arxiv.org/pdf/2612.00514v1#page=25). Higher scores are better. Volna measures local inference speed separately.

**Benchmark sharing across devices.** Current Mac, Linux CPU, Android and iOS benchmark builds automatically submit eligible summaries for review. [What goes to the server, how to turn it off and how to retry](docs/BENCHMARK-SHARING.md).

## Benchmark your Mac

**We need measurements from more chips.** Our reference is one M4 Max with 32 GPU cores. How much speed does a fanless MacBook Air sustain? Does the same optimization help a Mac mini? Every Apple silicon chip helps, from base models to Pro, Max and Ultra. A slowdown helps us decide where to change the default.

Plug in your Mac, turn off Low Power Mode and close GPU-heavy apps. **Double-click `Benchmark.command`** for all three models and any Heretic weights already installed. To test only stock weights, run the command below. The first run downloads up to 3.8 GB of stock weights.

> [!IMPORTANT]
> **Volna automatically sends one validated summary per model and weight set** for review. The operator receives it in a private Telegram chat. It covers Mac specs, settings, power, temperatures, speed, timing and counts of matches, passed checks and natural stops by task and language. Prompts, replies, paths, serial numbers and raw reports stay local. Add `--local` to skip submission. [Details and data fields](macbench/README.md#automatic-submission-and-local-reports)

```bash
/bin/bash Benchmark.command --standard --variant original --open
```

**New in v1.0.2.** After 72 timed prose replies per model and weight set, Standard adds 52 paired comparisons in English and Russian (104 more replies). Each pair uses the same prompt and weights for Original and Volna.

**Open “Six workloads” in the report** to compare prose, math, Python, tables, JSON and tool calls by language. **Ratio** compares decoding after the first token. **To stop** measures the average wait including the prompt. A mismatch hides the ratio for that row. Check **Passed** and **EOS** for task checks and natural stops. Matching replies can still be wrong. The test checks Python syntax and proposed calls without executing either.

| What you want | Command |
|:---|:---|
| Four prose prompts per mode | `/bin/bash Benchmark.command --quick --model text --open` |
| Earlier two-round prose test | `/bin/bash Benchmark.command --standard --prose-only --variant original --open` |
| Full run with no submission | `/bin/bash Benchmark.command --standard --variant original --local --open` |
| Compare stock and Heretic | `/bin/bash Benchmark.command --variant both --open` |

The standalone `Matrix.command` and `Tools.command` tests stay local. [Compare with the M4 Max](https://volna.patternvo.id/mac#reports) or [see community prose medians](https://volna.patternvo.id/community). Each group needs three approved reports under stable conditions with the same configuration. One Mac can contribute multiple runs.

[Mac benchmark guide](https://volna.patternvo.id/mac#run) · [Download the standalone Mac benchmark](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.2/Volna-Mac-Benchmark-v1.0.2.zip) · [Read the instructions](macbench/README.md) · [Prose prompts](experiments/stride/corpus.py) · [Task checks](benchmarks/tasks.py)

<a id="cpu"></a>
<a id="run-on-ubuntu"></a>

## Linux x86-64 · CPU only

In our [v1.0.1 test](benchmarks/xeon/README.md#english-results) on one Xeon Gold 5412U with 16 threads, stock LFM3-1.7B decoded **English tool calls 3.49× faster** and **tables 2.21× faster** in the six-workload test. **Use Original for prose on this CPU.** Tree 8 was slower and matched only 3/6 English replies.

[Run on Ubuntu](benchmarks/xeon/README.md#run-on-ubuntu) · [CPU measurements and checks](benchmarks/xeon/README.md#english-results) · [Interactive Linux reports](https://volna.patternvo.id/linux)

<a id="iphone"></a>

## Volna Lab on iPhone 15 Pro

**One A17 Pro, one complete paired run.** The same stock LFM3-1.7B weights as on Mac generated all six responses locally. All 964 output tokens matched Original across the English and Russian prompts. The English results below include the time to prepare the entire batch.

| Prompt | Tokens | Original tok/s | Volna tok/s | Decode | Request ms | Full request |
|:---|---:|---:|---:|---:|---:|---:|
| Prose | 192 | 37.5 | 62.8 | 1.68× | 5329 → 3270 | 1.63× |
| 5 truck arrival queries | 150 | 37.2 | 264.8 | 7.12× | 4420 → 970 | 4.56× |
| 4 inventory checks | 140 | 36.8 | 258.0 | 7.01× | 4236 → 983 | 4.31× |

Flow verifies eight-position DFlash2 trees for prose. Wide80 verifies batches built from a known tool schema and identifiers in the prompt. Full request time includes prompt processing and candidate preparation. No external services ran. One immediate repeat stopped under high thermal load, so sustained throughput remains open.

[All six measurements and thermal notes](benchmarks/iphone/README.md) · [Build the iPhone benchmark on a Mac](ios/README.md) · [Russian results](docs/README.ru.md#iphone)

The iPhone benchmark is available as source for development signing. It uses about **1.28 GB** of model files. There is no App Store, TestFlight or signed IPA release.

<a id="android"></a>

## Volna Lab on Samsung SM-G986B

**Four inventory checks took 5.37 seconds instead of 10.47** on the Exynos 990 with four CPU threads. Wide80 helped both English batches. Original was faster on prose. The table shows the same stock LFM3-1.7B weights on Android 13, with the same CPU optimizations on both sides.

| English prompt | Original tok/s | Volna tok/s | Decode ratio | Request ms | Full ratio |
|:---|---:|---:|---:|---:|---:|
| Prose · Tree8 | 15.58 | 8.48 | 0.54× | 13299 → 23590 | 0.56× |
| 4 inventory checks | 15.67 | 39.13 | 2.50× | 10474 → 5370 | 1.95× |
| 5 truck arrival queries | 16.37 | 41.35 | 2.53× | 10563 → 5355 | 1.97× |

All four bilingual tool batches passed before a thermal stop on prose. The prose result comes from a separate run with 45-second rests before each response. An intermittent test used one command at a time with the models in memory. The phone stayed at light thermal pressure over four commands with 30-second pauses. No external tools ran.

Build the APK from source on a Mac and install it on your phone over USB. [Step-by-step Android guide](android/README.md).

[Why the Samsung CPU favored tool calls](docs/ANDROID.md) · [Samsung results and thermal traces](android/measurements/README.md) · [Build the Android benchmark](android/README.md) · [Russian results](docs/README.ru.md#android)

## Contribute

Run the [Mac benchmark](#benchmark-your-mac) or [open an issue](https://github.com/PatternVoid/Volna-AI/issues) with your chip, OS, mode and a minimal reproduction. Please remove private paths and content from logs. To check a change without downloading weights, run `/bin/bash tests/run.sh`. To verify the published measurements, run `python3 benchmarks/verify.py`. Check both device tables with `python3 -B benchmarks/platforms/verify.py`.

[Volna AI brand kit](assets/brand/README.md) · [Releases](https://github.com/PatternVoid/Volna-AI/releases) · [Mac reports](https://volna.patternvo.id/mac#reports) · [Community](https://volna.patternvo.id/community)

[Pattern Void](https://patternvo.id/) publishes the Volna AI code under the [MIT license](LICENSE). The [model weights and third-party components](THIRD_PARTY_NOTICES.md) have their own terms. The release contains source and installers. Weights download separately.
