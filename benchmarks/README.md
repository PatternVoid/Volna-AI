# Volna benchmark results

[Live reports](https://volna.patternvo.id/mac#reports) · [Six workloads](workloads/README.md) · [Media](media/README.md) · [Source measurements](m4-max/) · [Verification script](verify.py) · [Xeon CPU](#xeon-cpu) · [iPhone results](iphone/README.md)

**216 timed replies** on one MacBook Pro with an Apple M4 Max, 32 GPU cores and 36 GiB of unified memory. All 144 accelerated replies matched the corresponding Original result. These measurements cover English and Russian prose on stock weights, including **text input only** for VL and Omni.

## Generation speed

Flow reduced average time to generate 192 tokens on LFM3-1.7B by **300 ms**. The gain depended on the language. Spark on Omni reached 261.41 tok/s in English and 216.72 in Russian, just 1.24 tok/s above the Russian baseline.

| Stock model | Mode | Decode tok/s | EN tok/s | RU tok/s | First token ms | To stop ms | vs Original | Tokens | Exact |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B | Original | 216.73 | 216.58 | 216.88 | 52.50 | 934.45 | 1.00× | 4608 | 24/24 |
| LFM3-1.7B | Fast | 313.33 | 331.42 | 297.11 | 52.93 | 663.00 | 1.45× | 4608 | 24/24 |
| LFM3-1.7B | Flow | 329.11 | 351.21 | 309.62 | 53.96 | 634.79 | 1.52× | 4608 | 24/24 |
| LFM3-VL-2B | Original | 215.86 | 215.48 | 216.23 | 51.40 | 903.33 | 1.00× | 4434 | 24/24 |
| LFM3-VL-2B | Fast | 281.24 | 297.65 | 266.80 | 51.61 | 705.49 | 1.30× | 4434 | 24/24 |
| LFM3-VL-2B | Flow | 295.64 | 313.13 | 280.28 | 53.10 | 675.14 | 1.37× | 4434 | 24/24 |
| LFM3-Omni-2B | Original | 215.74 | 216.01 | 215.48 | 52.19 | 926.22 | 1.00× | 4546 | 24/24 |
| LFM3-Omni-2B | Fusion | 228.49 | 249.64 | 210.52 | 53.74 | 878.99 | 1.06× | 4546 | 24/24 |
| LFM3-Omni-2B | Spark | 237.06 | 261.41 | 216.72 | 53.38 | 848.79 | 1.10× | 4546 | 24/24 |

**Decode** divides the total number of tokens after the first in each reply by their combined decode time. The overall rate uses both languages together. **First token** and **To stop** are arithmetic means. Time to stop includes prompt processing and generation up to 192 tokens or an earlier end marker. The ratio compares decode speed with Original on the same model. Tokens include the first token of each reply.

## Temperature and energy

| Stock model | Mode | Start °C | End °C | Peak °C | GPU W | J/1k tokens | Top state % | Thermal |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| LFM3-1.7B | Original | — | 68.70 | 74.30 | 21.57 | 111.02 | 98.12 | Nominal |
| LFM3-1.7B | Fast | 52.62 | 76.32 | 79.05 | 30.52 | 113.79 | 97.65 | Nominal |
| LFM3-1.7B | Flow | 54.85 | 77.12 | 77.95 | 31.09 | 111.61 | 97.26 | Nominal |
| LFM3-VL-2B | Original | 59.75 | 76.62 | 78.80 | 22.27 | 115.29 | 98.04 | Nominal |
| LFM3-VL-2B | Fast | — | 83.53 | 85.10 | 31.20 | 128.06 | 98.03 | Nominal |
| LFM3-VL-2B | Flow | 61.08 | 83.88 | 84.75 | 31.67 | 125.26 | — | Nominal |
| LFM3-Omni-2B | Original | 59.02 | 75.42 | 75.85 | 22.26 | 114.59 | — | Nominal |
| LFM3-Omni-2B | Fusion | 59.40 | 78.32 | 79.80 | 24.94 | 122.83 | — | Nominal |
| LFM3-Omni-2B | Spark | 59.75 | 78.47 | 79.80 | 24.93 | 118.78 | — | Nominal |

The Mac ran macOS 27 on AC power with Low Power Mode off. All recorded macOS thermal states were nominal. Each GPU temperature sample is the median of the available Tg sensors. Start and end are averages across the two rounds. Peak is the highest observed sample. A dash means the counter or at least one required reading was unavailable.

Power and energy cover the whole GPU during the timed blocks. Top state is the average percentage of active GPU time in the highest performance state. On LFM3-1.7B, Flow used **31.09 W** versus **21.57 W** for Original. Shorter reply times brought energy per 1,000 tokens close to baseline at **111.61 J** versus **111.02 J**.

## Measurement method

1. **Keep the target fixed.** Each comparison uses one engine and one set of target weights. Original emits one token at a time. Fast and Flow use DFlash2 with eight tree positions. Fusion and Spark use DSpark on Omni. See the [mode settings](../macbench/profiles.py).
2. **Repeat the same prompts.** The [standard suite](../macbench/measure.py) runs six [writing prompts](../experiments/stride/corpus.py) per language twice per mode. The second round reverses both prompt and mode order. Each reply has a 192-token cap. Each block starts with a warm-up, at least 15 seconds of cooling and a second warm-up. The timed results exclude loading and warm-ups.
3. **Check every reply.** Each case records a SHA-256 digest of the prompt token IDs, output token IDs and stop reason. The first Original result for that case is the reference for both rounds. These checks measure agreement on this sample. They cannot establish factual accuracy, general quality or performance on untested prompts.

### Verify the published results offline

From the repository root, run the following with Python 3.9 or later. The script uses the standard library and needs no model files, GPU or network.

```bash
python3 benchmarks/verify.py
```

The script also checks the English prose and tool-call rows in the main README and their two charts. It recalculates three summaries from the saved blocks, checks the prompt schedule and stored digests, validates the metrics and compares both tables, the [chart](../assets/decode.svg) and four HTML reports with the released files. It works in memory and returns a nonzero exit code on a mismatch. This checks consistency of the archive. Only a new run can measure your machine.

| Stock weights | Per-reply data | Summary | Online report |
|:---|:---|:---|:---|
| LFM3-1.7B-QAD-Q4_0 | [Details](m4-max/text-original/details.json) | [JSON](m4-max/text-original/share.json) | [View](https://volna.patternvo.id/mac#standard) |
| LFM3-VL-2B-QAD-Q4_0 | [Details](m4-max/vl-original/details.json) | [JSON](m4-max/vl-original/share.json) | [View](https://volna.patternvo.id/mac#standard) |
| LFM3-Omni-2B-Q4_0 | [Details](m4-max/omni-original/details.json) | [JSON](m4-max/omni-original/share.json) | [View](https://volna.patternvo.id/mac#standard) |

To run the same suite on an Apple silicon Mac, plug it in, turn off Low Power Mode and close GPU-heavy apps. The first run downloads and verifies the required files. This command keeps the results local. Omitting `--local` enables [automatic summary submission](../macbench/README.md#automatic-submission-and-local-reports).

```bash
/bin/bash Benchmark.command --standard --prose-only --variant original --local --open
```

### Rebuild the report pages

Use a new directory for the [Mac](https://volna.patternvo.id/mac), [Linux](https://volna.patternvo.id/linux), [iPhone](https://volna.patternvo.id/iphone) and [community](https://volna.patternvo.id/community) pages. The generator reads published test results and the [external iPhone data](iphone/results.json). The live service fills the community page with moderated aggregates. For a single self-contained report, omit `--site` and supply a new filename ending in `.html`.

```bash
python3 -I -B benchmarks/explorer.py benchmarks/workloads/summary.csv --site reports
python3 -I -B benchmarks/test_explorer.py
```

## Xeon CPU

**Volna AI v1.0.1 · LFM3-1.7B · Ubuntu 24.04 · 16 threads · no GPU.** We built the published installer on a Xeon Gold 5412U and ran the built-in four-round suite twice, once per weight set. All 112 pairs matched. The rates below are decode tokens per second. Each ratio compares adjacent columns on the same weights.

| Task | Stock | Stock + Volna | Ratio | Heretic | Heretic + Volna | Ratio | Pairs per weight set |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 106.24 | 88.56 | 0.83× | 98.39 | 89.74 | 0.91× | 16 |
| Code | 105.74 | 130.74 | 1.24× | 100.22 | 137.10 | 1.37× | 16 |
| Tool calls | 104.17 | 357.23 | 3.43× | 98.73 | 349.91 | 3.54× | 16 |
| Familiar calls | 100.82 | 350.64 | 3.48× | 95.74 | 365.37 | 3.82× | 8 |

Original finished prose sooner on average. Code ran faster with Tree 8 in all eight rounds across the two weight sets. On stock weights, Wide80 reduced the mean time to prepare a batch of tool calls from **1,790 to 680 ms**. The code and prose tasks use both languages. All tool prompts here are Russian. The separate six-workload test covers both languages on the same prompts as the Mac.

[Interactive CPU results](https://volna.patternvo.id/linux) · [Test design, timing by round and reproduction](xeon/README.md) · [Stock card](xeon/card.md) · [Heretic card](xeon/heretic.md) · [Aggregate JSON](xeon/results.json)

## Volna Lab on iPhone 15 Pro

One complete paired test on the A17 Pro used the Mac stock LFM3-1.7B Q4_0 and DFlash2 files. Flow reached **60.6 tok/s in Russian** and **62.8 tok/s in English**. Wide80 prepared batches of four or five calls in 970–1,065 ms after warm-up. All six replies matched. A second run stopped at high thermal load. These are short-run measurements.

[All six pairs](iphone/README.md) · [Device JSON](iphone/iphone-15-pro.json) · [Developer build instructions](../ios/README.md)

### External measurements from Liquid AI and Private Mind

The following tests used other devices, apps, prompts and sampling settings. Compare rates only within the same row.

Liquid AI reports mean decode rates in tokens per second. **Speedup** compares the two runs with the same sampling settings. Greedy decoding always takes the most likely next token and is shown separately.

| Device | Model | Benchmark | No draft | DFlash2 | Speedup | DFlash2 greedy |
|:---|:---|:---|---:|---:|---:|---:|
| iPhone 17 Pro | LFM3-1.7B | SpecForge (50 quick) | 69.1 | 246.0 | 3.56× | 277.2 |
| iPhone 18 Pro | LFM3-1.7B | SpecForge (2,320 text) | 104.9 | 395.6 | 3.77× | 461.1 |
| iPhone 18 Pro | LFM3-VL-2B | MMSpec (600 vision) | 106.7 | 352.3 | 3.30× | 382.9 |

The iPhone 17 Pro used a 50-prompt subset. The iPhone 18 Pro used the full text suite. Compare modes within each row. The Mac tests use different prompts and decoding settings.

The developer of Private Mind reported **≈40 tok/s** for text and **≈20 tok/s** with a photo on an **iPhone 16 Pro**. No paired DFlash2 measurement was provided.

[Liquid AI measurements](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/README.md#L31-L45) · [Decoding settings](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/ios/README.md#L89-L96) · [Private Mind report](https://www.reddit.com/r/LocalLLaMA/comments/1xjcipv/lfm317b_and_lfm3vl2b_running_fully_offline_on/)

[Method and source data](iphone/README.md) · [Web report](https://volna.patternvo.id/iphone)
