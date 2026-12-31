# Volna Mac Benchmark

Compare LFM3-1.7B, LFM3-VL-2B and LFM3-Omni-2B on the same Russian and English writing tasks. Each model runs with original weights and, when selected, modified Heretic weights. This suite measures text generation. Image and audio processing are outside the timing window. See speed, time to first token, exact token agreement, temperatures and GPU energy in the report on your Mac. [Explore the M4 Max results online](https://volna.patternvo.id/#standard).

## Help test more Apple chips

We have detailed measurements from one M4 Max. We need results across M1 through M5, from fanless MacBook Air to Mac mini and Macs with Pro, Max and Ultra chips. Slower runs help identify when a different default would work better. Use the standard command below for a direct comparison. No account or manual upload is required.

## Run from the project folder

**The benchmark automatically sends a validated summary for each completed model and weight combination to [Volna](https://volna.patternvo.id/).** The operator receives each new summary and its receipt ID in a private Telegram chat for review. To keep all results on this Mac, use `bash Benchmark.command --local`. Full reports, prompts, generated text and per-answer traces stay local in every mode.

```bash
/bin/bash Benchmark.command --standard --variant original --open
```

Double-clicking `Benchmark.command` also starts the standard test and opens the local HTML report. There is no confirmation prompt. The standard test runs twelve prompts twice per mode and weight set, reversing both the order of modes and prompts. Use standard for comparisons between machines. For a shorter run use `bash Benchmark.command --quick` to run four prompts per mode once. Quick and standard results are kept separate.

**Requirements** include an Apple silicon Mac with macOS 13.3 or newer, 8 GiB or more of unified memory, native Python 3.9+ and Apple Command Line Tools. Run `xcode-select --install` if they are missing. The installer uses CMake 3.24+ or downloads a pinned copy for the build. First use downloads about 3.8 GB of model and draft weights for all three originals (about 1.3 GB for text alone), plus build sources and about 56 MB if CMake is missing, verifies the files and builds locally. Allow extra disk space for compilation. No administrator access, Python packages, model account or separate GPU is required for the benchmark itself. The project caches verified files in `~/Library/Application Support/Volna`. Keep the Mac plugged in, turn off Low Power Mode and close heavy GPU jobs for the most comparable results.

Hardware testing so far covers an M4 Max. Other M-series Macs, including Mac mini, can run the same protocol. Compatibility, sensor access, token agreement and speed need verification on each device. The launcher tries native arm64 Python even when started from a translated shell.

## Choosing models and weights

```bash
bash Benchmark.command --quick
bash Benchmark.command --model text --variant original
bash Benchmark.command --model vl --variant original --local
bash Benchmark.command --model omni --variant both
bash Benchmark.command --model text --heretic
```

`--model` accepts `all` (default), `text`, `vl` or `omni`. The default `--variant auto` includes each original and its local Heretic counterpart when present. Choose `original`, `heretic` or `both` to require a particular set. Use `--heretic` as a shortcut for `--variant heretic`. An explicit request for Heretic or both weight sets installs any missing variants in the Volna cache. Volna verifies a 17–20 MB change package from the release, builds a separate GGUF locally and checks SHA-256. Keep about 1.05 GB free per modified model. For existing verified `text.gguf`, `vl.gguf` and `omni.gguf` files, use a directory specified by `--weights` or `models/heretic` in the checkout. These custom locations require the files in advance. Model files are never uploaded. A failed model is reported separately. Excessive thermal pressure stops the remaining queue.

The client runs one model at a time. A full six-way comparison generates 432 replies in standard mode or 72 in quick mode. The overview links to per-model reports with temperature charts. A cold start can include a second engine build for DSpark.

## Automatic submission and local reports

Each valid model and weight combination sends its summary over HTTPS after the measurements finish. The client never scans previous reports for upload. The legacy `--share` flag still works. For a local run with the report open and no submission, use the following command.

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
| `details.json` | Local measurements by case, token comparison hashes, fan readings and Metal evidence |
| `share.json` | Summary for submission, created only for results passing the submission checks |

The upload includes the chip, Mac family, GPU core count if available, RAM, macOS major version, power mode, test version, model, weight variant and aggregate performance, thermal and agreement statistics. No generated text, prompts, usernames, file paths, serial numbers, raw traces, per-case hashes or persistent device IDs are uploaded. The network endpoint sees a source address when delivering and rate-limiting requests. The database retains the submitted summary, its content hash and aggregate write counts. It stores no IP addresses.

New summaries enter a review queue. Only approved results can affect aggregate comparisons. Identical summaries are counted once. Rejected summaries are removed from the queue and their hashes can block repeats for up to seven days. Individual reports have no public read endpoint. The collector validates structure and consistency. Community measurements remain self-reported.

## Why the extra modes?

Volna chooses Flow for text with LFM3-1.7B and VL, and Spark for text with Omni. The benchmark adds one intermediate step on each model. Compare Fast with Flow to measure the additional Metal verifier and parallel matrix work. Compare Fusion with Spark to see how reusing predictions and scheduling GPU operations affect Omni. You can leave mode selection to Volna.

## What the numbers mean

- Each comparison uses one local Metal worker build and one target weight set. Original generates one token at a time with the selected weights. The JSON identifier is `greedy`. Stock and Heretic refer to the weights used in every mode. Text and VL compare Fast and Flow with the matching public DFlash2 draft and an eight-position tree. Omni uses the [DSpark draft](https://huggingface.co/Soulfate24/LFM3-Omni-2B-DSpark-Paretrix-GGUF) with Fusion and Spark. Each ratio uses the matching Original baseline. Both Omni text modes now recheck close decisions in a separate context using the accepted prefix. The timing includes that work. Counts and elapsed time are available in the local block data. The public summary format is unchanged.
- The original 1.7B benchmark preserves `volna-mac-v1`. Additional targets and weight variants use `volna-mac-v2`. Each test uses a 4096-token context, four CPU threads, a 512-token microbatch and a maximum of 192 generated tokens per answer. Standard adds a 15-second pause before each block, with up to five additional pauses for thermal pressure. Each mode loads in its own process, runs warm-ups and exits before the next mode starts.
- Decode throughput divides all tokens after each first token by their summed decode time. Time to first token and full wall time are averages per answer. Checks cover the exact input and output token IDs, the stop reason, GPU offload and actual tree dispatch. Token disagreement suppresses the speedup claim and prevents sharing. Agreement checks fidelity to the baseline. It cannot establish factual accuracy.
- GPU energy and performance states use read-only IOReport counters. Power includes the GPU work during the measured block, including prompt processing. It covers the whole GPU. CPU, display and system energy are outside this measurement. The top GPU mode is derived from the available state indices on each device. [Temperature channels](https://github.com/vladkens/macmon/issues/12) vary across chips. Temperature is the median of available valid Tg readings, sampled after warm-up and after each answer. Start and end values average complete rounds. Peak is the highest sample. Fanless models or sleeping sensors may yield missing fields. Missing metrics appear as dashes. No fan or power setting is changed.
- The server's primary summary includes AC-powered runs with Low Power Mode off and nominal thermal state throughout the samples. A warm Mac or a background job can still affect the result.

Run `bash Benchmark.command --help` for all options. The bundle includes the client and build sources. Weights and the pinned llama.cpp source are fetched separately under their own terms.
