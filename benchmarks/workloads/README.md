# Six workloads on Apple M4 Max

[Volna AI](../../README.md) · [Live reports](https://volna.patternvo.id/mac#reports) · [Summary CSV](summary.csv) · [Paired measurements](pairs.csv)

**All 156 English pairs matched token for token.** The stock LFM3-1.7B generated English prose at **344.4 tok/s** with Flow and prepared four or five tool calls in **138.3 ms** on average with Wide80. That model passed all four tool checks on both weight sets. **VL and Omni passed 0/4 each on both weight sets**, even when the generated tokens matched their baselines.

Each prompt ran in both modes after model warm-up. The release benchmarks use separate runs and schedules, so their figures differ. This page uses only the English rows of the 312-pair dataset. All three models received text input only.

## Decode speed and task checks

Rates are in **tokens per second**. Stock uses Liquid AI’s distributed weights. [Heretic](../../docs/HERETIC.md) uses a modified copy. Each plain column uses Original, the same engine generating one token at a time. Compare each **+ Volna** column with the plain column immediately to its left. Flow accelerates text and VL, Spark accelerates Omni and the tool test requests Wide80 for all three.

The last two columns count outputs passing a task-specific check. Each count applies to both modes on that weight set. A dash marks ungraded prose. Speeds include failed and truncated outputs.

| Model | Task | Stock | Stock + Volna | Heretic | Heretic + Volna | Stock check | Heretic check |
|:---|:---|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B | Prose | 215.4 | 344.4 | 215.1 | 330.1 | — | — |
| LFM3-1.7B | Tables | 215.7 | 937.6 | 215.0 | 884.3 | 3/4 | 3/4 |
| LFM3-1.7B | JSON | 216.7 | 763.2 | 219.9 | 797.3 | 4/4 | 3/4 |
| LFM3-1.7B | Python | 216.7 | 627.9 | 217.1 | 553.2 | 1/4 | 1/4 |
| LFM3-1.7B | Math | 216.1 | 610.7 | 221.6 | 649.6 | 0/4 | 0/4 |
| LFM3-1.7B | Tool calls | 217.2 | 1971.7 | 217.5 | 1963.5 | **4/4** | **4/4** |
| LFM3-VL-2B | Prose | 215.1 | 313.1 | 208.0 † | 245.9 † | — | — |
| LFM3-VL-2B | Tables | 216.8 | 858.5 | 211.1 | 799.7 | 2/4 | 2/4 |
| LFM3-VL-2B | JSON | 216.2 | 758.6 | 218.0 | 691.1 | 3/4 | 3/4 |
| LFM3-VL-2B | Python | 216.9 | 524.1 | 217.0 | 526.2 | 2/4 | 2/4 |
| LFM3-VL-2B | Math | 215.7 | 642.8 | 217.8 | 565.0 | 1/4 | 0/4 |
| LFM3-VL-2B | Tool calls | 216.9 | 239.5 | 217.1 | 237.4 | **0/4** | **0/4** |
| LFM3-Omni-2B | Prose | 215.7 | 261.8 | 216.9 | 240.4 | — | — |
| LFM3-Omni-2B | Tables | 216.0 | 650.8 | 216.9 | 637.5 | 3/4 | 3/4 |
| LFM3-Omni-2B | JSON | 216.2 | 665.9 | 218.8 | 676.0 | 4/4 | 4/4 |
| LFM3-Omni-2B | Python | 216.5 | 503.5 | 218.8 | 503.2 | 3/4 | 3/4 |
| LFM3-Omni-2B | Math | 215.3 | 538.2 | 214.5 | 321.9 | 1/4 | 2/4 |
| LFM3-Omni-2B | Tool calls | 216.6 | 515.0 | 216.2 | 521.3 | **0/4** | **0/4** |

† macOS reported elevated thermal pressure during part of the VL Heretic prose run. Every other English group stayed nominal at the sampling points. The highest sampled GPU temperature was 87.4 °C. The Mac ran on AC power with Low Power Mode off. The two sets of weights ran separately, so temperature, load and generated length can all affect comparisons across them.

## What the checks measure

- **Prose** uses six writing prompts per model and weight set. We compare token sequences without grading the writing. **33/36** generations per mode reached the 192-token limit.
- **Tables and JSON** each use four prompts. A pass requires a natural end of sequence (EOS). We check Markdown headers, row order and cell values, or exact JSON arrays with the expected values and types.
- **Python** counts nonempty outputs that Python can parse, including fragments at the token limit. We never run generated code or its tests. A parseable answer can still be wrong. **12/24** generations per mode reached the limit.
- **Math** checks two explanations for the expected number anywhere in the answer and requires just the exact integer for the other two questions. It can miss alternative notation or credit an intermediate value. **15/24** generations per mode reached the limit. These four prompts give no general reasoning score.
- **Tool calls** use two distinct single-function prompts twice each. The model proposes four inventory requests or five truck arrival requests. The check requires EOS, the correct function, ordered calls and exact arguments. Wide80 dispatched on all four English batches per model and weight set. The test executes no external calls. Only LFM3-1.7B produced valid batches here.

[Prompts and checks](../tasks.py) · [Tool schemas and validator](../../public_cli/tools.py) · [Workload order](../matrix.py)

## Time to first token and stopping point

On stock LFM3-1.7B, the mean time to compute the first prose token rose from **51.7 to 54.5 ms**. Its mean time to generate 192 tokens fell from **939.3 to 609.7 ms**. On stock tool calls, the mean time to EOS fell from **727.1 to 138.3 ms**.

<details>
<summary><strong>All mean timings in milliseconds and EOS counts</strong></summary>

Each cell shows **engine time to first token / wall time until EOS or the token limit**. The CLI prints the output after generation. The two EOS columns count natural stops on each weight set. A natural stop alone says nothing about correctness.

| Model | Task | Stock | Stock + Volna | Heretic | Heretic + Volna | Stock EOS | Heretic EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B | Prose | 51.7 / 939.3 | 54.5 / 609.7 | 52.8 / 941.6 | 52.3 / 631.5 | 0/6 | 0/6 |
| LFM3-1.7B | Tables | 36.2 / 455.1 | 39.8 / 136.3 | 35.2 / 414.7 | 39.5 / 131.9 | 4/4 | 4/4 |
| LFM3-1.7B | JSON | 44.0 / 515.1 | 46.2 / 180.2 | 43.8 / 508.1 | 45.1 / 173.4 | 4/4 | 4/4 |
| LFM3-1.7B | Python | 38.0 / 862.2 | 37.1 / 321.8 | 36.5 / 867.4 | 40.2 / 366.4 | 1/4 | 1/4 |
| LFM3-1.7B | Math | 38.0 / 922.6 | 40.6 / 353.7 | 36.4 / 859.5 | 40.4 / 321.3 | 0/4 | 1/4 |
| LFM3-1.7B | Tool calls | 63.3 / 727.1 | 65.0 / 138.3 | 64.1 / 726.8 | 60.4 / 134.1 | 4/4 | 4/4 |
| LFM3-VL-2B | Prose | 51.7 / 898.7 | 53.6 / 635.5 | 53.9 / 973.0 † | 62.7 / 839.9 † | 2/6 | 0/6 |
| LFM3-VL-2B | Tables | 38.8 / 442.9 | 41.5 / 143.7 | 38.7 / 464.4 | 39.5 / 152.0 | 4/4 | 4/4 |
| LFM3-VL-2B | JSON | 43.6 / 448.8 | 43.6 / 159.3 | 42.8 / 444.6 | 46.8 / 173.7 | 4/4 | 4/4 |
| LFM3-VL-2B | Python | 37.6 / 694.0 | 37.7 / 309.5 | 36.5 / 692.6 | 40.0 / 310.7 | 2/4 | 2/4 |
| LFM3-VL-2B | Math | 37.6 / 667.7 | 41.1 / 252.6 | 41.0 / 693.5 | 43.1 / 294.7 | 2/4 | 2/4 |
| LFM3-VL-2B | Tool calls | 64.9 / 886.3 | 65.2 / 809.2 | 65.5 / 927.5 | 64.8 / 853.1 | 4/4 | 4/4 |
| LFM3-Omni-2B | Prose | 51.1 / 928.8 | 52.7 / 775.9 | 52.7 / 934.1 | 51.8 / 847.0 | 1/6 | 0/6 |
| LFM3-Omni-2B | Tables | 38.8 / 427.0 | 40.5 / 169.5 | 38.2 / 420.2 | 38.2 / 168.4 | 4/4 | 4/4 |
| LFM3-Omni-2B | JSON | 45.7 / 518.0 | 47.4 / 200.9 | 46.1 / 512.8 | 47.3 / 198.5 | 4/4 | 4/4 |
| LFM3-Omni-2B | Python | 39.7 / 595.8 | 41.6 / 280.8 | 39.9 / 615.3 | 39.4 / 289.7 | 3/4 | 3/4 |
| LFM3-Omni-2B | Math | 44.0 / 491.4 | 44.1 / 223.2 | 43.3 / 492.5 | 43.2 / 342.6 | 2/4 | 2/4 |
| LFM3-Omni-2B | Tool calls | 63.2 / 208.9 | 67.2 / 128.8 | 64.9 / 211.0 | 60.9 / 121.6 | 4/4 | 4/4 |

</details>

## Reproduce the run

From the project root on an Apple silicon Mac, choose two new directory names and run both commands. The first run downloads any missing weights and builds the engine. Matrix keeps the results local. Its run files can contain generated answers. The exported CSVs omit generated text.

```bash
/bin/bash Matrix.command --variant both --output my-run
python3 -B benchmarks/summarize.py my-run my-tables
```

Filter `my-tables/summary.csv` or `my-tables/pairs.csv` to `lang=en`. Each model and weight set has 26 pairs per language. The test alternates which mode goes first. Each pair compares the digest of input token IDs, output token IDs and the stop reason. This establishes agreement within a weight set. Heretic can produce a different answer from stock.

The benchmark requests direct answers with a 4,096-token context. It caps generation at 192 tokens for writing and 320 for calls. Decode throughput divides all tokens after the first in each output by the combined decode time. Wall time includes prompt processing and candidate generation in a warm session. Model loading, validation and any downstream tool work are outside that timer.
