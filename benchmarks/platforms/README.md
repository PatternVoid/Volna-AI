# How to read the device comparison

[English table](../../README.md#platforms) · [Таблица на русском](../../docs/README.ru.md#platforms) · [Android case study](../../docs/ANDROID.md)

All rows compare **stock LFM3-1.7B QAD Q4_0** with the same target weights on the same device. Original selects one token per step. Volna uses an eight-position tree with DFlash2 for prose and Wide80 for two tool schemas. The Mac and iPhone use a GPU. The Linux and Android measurements use only the CPU.

A [follow-up on the iPhone and Samsung](MOBILE_CONTROL.md) separately checks tool preparation, thermal readings and report delivery. Its results stay outside the comparison tables.

## Which runs count?

Counts below are **per language**. A pair consists of Original and one alternative on the same prompt. Exactness means that emitted tokens and the stopping condition match within a pair. The two language tables use separate groups of measurements.

| Device | Prose pairs matched | Tool batches matched | Valid calls per mode | Evidence |
|:---|---:|---:|---:|:---|
| MacBook Pro · Apple M4 Max, 32 GPU cores | 12/12 | 4/4 | 18/18 | [Standard prose](../m4-max/text-original/details.json) · [Release tools](../tool-calls/release.json) |
| Ubuntu · Xeon Gold 5412U, 16 CPU threads | 3/6 | 4/4 | 18/18 | [Stock matrix](../xeon/matrix-original.json) · [Repeat check](../xeon/repeat-original.json) |
| iPhone 15 Pro · A17 Pro GPU | 1/1 | 2/2 | 9/9 | [One paired run](../iphone/iphone-15-pro.json) |
| Samsung SM-G986B · Exynos 990, four CPU threads | 1/1 | 2/2 | 9/9 | [Separate prose](../../android/measurements/text.json) · [Completed tool pairs](../../android/measurements/paired.json) |

The **MacBook** ran six prose prompts twice. The tool rows come from the release run, separate from the Mac six-workload and thermal comparisons. The **Xeon** ran the same six writing prompts once. We used its [bilingual matrix](../xeon/README.md#six-workloads-in-english-and-russian). The release installer’s four-round test has different prompts and a shorter prose limit.

The **phones** ran the first [prose prompt](../../ios/assets.py) in each language. An immediate iPhone repeat stopped at elevated thermal pressure. The Samsung finished the tool pairs before a thermal stop on prose. Its prose results come from a separate run with at least 45 seconds of rest before every measured answer. The [intermittent Android test](../../android/measurements/agent.json) used only one mode and contributes no ratios.

These samples describe each machine and build under the recorded conditions. They differ in prompt count, repetitions and cooling. Compare decoding modes within a device. The [community page](https://volna.patternvo.id/community) lists eligible groups separately.

## What the numbers measure

- **Prose** uses a limit of 192 output tokens. The Xeon reproduced three of six replies per language. Its two speeds remain visible for diagnosis. We omit the ratio whenever the outputs differ.
- **Tool calls** use the same [inventory and truck arrival prompts](../../public_cli/tools.py). A batch generates four inventory calls or five arrival queries. The MacBook and Xeon repeat each twice per language. The phones run each once. The argument checks cover the expected function names, order and values. External systems never receive these calls.
- **Tokens per second** pools tokens and time. For each reply we remove its first token, sum the remaining counts across the group and divide by total decoding seconds. This weights each second equally. Ratios divide the Volna rate by the Original rate, before rounding. Values below 1 indicate a slowdown.
- **Batch ms** is the arithmetic mean of complete local request times for the tool batches. This includes processing the prompt, preparing proposals and generating the final token. It excludes loading, warm-up, deliberate cooling and execution of the proposed calls. The percentage shows how much less time the batch took, computed from the unrounded means.

For example, the Samsung produced 140 and 150 output tokens for the two English batches. Excluding the first token of each leaves 288 decoded tokens per mode. The pooled rate rose from 16.0 to 40.2 tok/s. Including the rest of the request reduced the average wait from 10.52 to 5.36 seconds. The user saves **49%** of the time spent preparing a batch.

## Check the numbers locally

From the repository root, use Python 3. The checks use the saved measurements and require no model, network or attached device.

```bash
python3 -B benchmarks/verify.py
python3 -B android/measurements/verify.py
python3 -B benchmarks/platforms/verify.py
```

The [platform checker](verify.py) recalculates the table cells before formatting English and Russian separately. It checks both README files.
