# LFM3-1.7B on Linux x86-64

[Volna AI](../../README.md) · [Interactive CPU reports](https://volna.patternvo.id/linux) · [Release v1.0.1](https://github.com/PatternVoid/Volna-AI/releases/tag/v1.0.1) · [Build and hardware](environment.json)

**Use Original for open-ended prose on this Xeon.** Tree 8 slowed down writing in both tests and changed some replies in the longer test. Structured requests benefited most.

[Run on Ubuntu](#run-on-ubuntu) · [English results](#english-results) · [Four-round benchmark](#four-rounds-with-the-release-installer) · [Bilingual data](#six-workloads-in-english-and-russian)

We downloaded the v1.0.1 archive from the PatternVoid release, verified its SHA-256 and built it from scratch on the server. This release adds checks for the weight variant on Linux. Its CPU inference kernels are unchanged from v1.0.0.

**Current development build.** Completed CPU comparisons automatically submit an aggregate for review. Use `--local` to skip submission or `bash Ubuntu.command --send FILE.share.json` to retry. Historical v1.0.1 runs predate this option. [Submission details](../../docs/BENCHMARK-SHARING.md).

## Run on Ubuntu

Use an Ubuntu x86-64 machine. From a terminal, run

```bash
sudo apt install git build-essential cmake python3 curl tar libdigest-sha-perl ca-certificates
git clone https://github.com/PatternVoid/Volna-AI.git
cd Volna-AI
/bin/bash Ubuntu.command --cpu --original --ask "Explain binary search."
```

For local calibration, run `/bin/bash Ubuntu.command --cpu --tune`. The built-in `--lab` benchmark uses a separate four-round schedule with different prompts and token limits. [Reproduce the measurements](#reproduce-the-release-test)

## English results

We built [v1.0.1](https://github.com/PatternVoid/Volna-AI/releases/tag/v1.0.1) on an Intel Xeon Gold 5412U using 16 threads and no GPU. We tested LFM3-1.7B with the **English prompts from the six-workload test** using a separate Linux measurement script. Each row compares the same weights in the same binary. Original generates one token at a time. Volna uses Wide80 for tool calls and Tree 8 for the other tasks.

**Stock weights.** Decode speed rose **3.49× for tool calls** and **2.21× for tables**. Mean time to prepare a batch of four or five tool calls fell from 1,710 to 630 ms. All 18 calls had the expected arguments. On prose, Tree 8 was slower and reproduced only **3/6** outputs exactly.

| Task | Original tok/s | Volna tok/s | Ratio | Time to stop (ms) | Exact | Passed |
|:---|---:|---:|---:|---:|---:|---:|
| Prose | 106.3 | 99.5 | — | 2010 → 2108 | 3/6 | — |
| Python | 106.8 | 155.3 | 1.45× | 1795 → 1260 | 4/4 | 1/4 |
| Math | 105.6 | 163.5 | 1.55× | 1944 → 1262 | 4/4 | 0/4 |
| JSON | 105.6 | 210.4 | 1.99× | 1127 → 649 | 4/4 | 4/4 |
| Tables | 106.9 | 235.9 | 2.21× | 965 → 486 | 4/4 | 3/4 |
| Tool calls | 102.6 | 358.4 | 3.49× | 1710 → 630 | 4/4 | 4/4 |

<details>
<summary><strong>See the same six tasks with Heretic weights</strong></summary>

| Task | Original tok/s | Volna tok/s | Ratio | Time to stop (ms) | Exact | Passed |
|:---|---:|---:|---:|---:|---:|---:|
| Prose | 104.0 | 90.5 | — | 2068 → 2320 | 2/6 | — |
| Python | 106.3 | 163.6 | 1.54× | 1820 → 1211 | 4/4 | 1/4 |
| Math | 105.3 | 178.4 | 1.69× | 1855 → 1121 | 4/4 | 0/4 |
| JSON | 104.6 | 225.1 | 2.15× | 1162 → 601 | 4/4 | 3/4 |
| Tables | 106.7 | 231.3 | 2.17× | 891 → 454 | 4/4 | 3/4 |
| Tool calls | 103.4 | 345.5 | 3.34× | 1718 → 651 | 4/4 | 4/4 |

</details>

On [repeat](#repeating-the-prose-differences), the same three stock and four Heretic prose pairs differed. Exact counts pairs with identical tokens and stop reasons. A dash in Ratio means at least one output differed. Passed counts task checks for Volna. We checked syntax for Python, graded the requested format and values for JSON and tables, and checked the proposed tool calls without executing them. Prose was ungraded. The tiny math sample is sensitive to truncation and formatting. Generations stop at 192 tokens or 320 for calls.

## Four rounds with the release installer

The built-in test uses the same CPU executable as the six-workload test. In the main tool group, preparing four to eight calls on stock weights took **680 ms** on average, down from **1,790 ms**.

**112 of 112 pairs matched** across the two weight sets. Every pair had identical input tokens, output tokens and stop reason. The table shows decode tokens per second. Original is the same binary generating one token at a time. Tree 8 uses DFlash2 for prose and code. Wide80 proposes repeated fields from a schema and identifiers in the prompt, then asks LFM3 to verify up to 80 positions together.

| Task | Stock | Stock + Volna | Ratio | Heretic | Heretic + Volna | Ratio | Pairs per weight set |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 106.24 | 88.56 | 0.83× | 98.39 | 89.74 | 0.91× | 16 |
| Code | 105.74 | 130.74 | 1.24× | 100.22 | 137.10 | 1.37× | 16 |
| Tool calls | 104.17 | 357.23 | 3.43× | 98.73 | 349.91 | 3.54× | 16 |
| Familiar calls | 100.82 | 350.64 | 3.48× | 95.74 | 365.37 | 3.82× | 8 |

**What was actually correct?** We checked the function, parameter names, values, order and natural stop for each batch. Each mode on each weight set produced **24/24 valid batches and 124/124 calls with the expected arguments**. These are six distinct prompts repeated four times. They ask for truck arrival times, order status and stock levels. The app never executed a call. [Argument checks](calls.json) · [Validator](check_calls.py)

| Weights | Task | Round 1 | Round 2 | Round 3 | Round 4 | First token (ms) | Time to stop (ms) | Time ratio |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Stock | Prose | 0.84× | 0.85× | 0.81× | 0.84× | 111.7 → 96.8 | 1308.9 → 1532.3 | 0.85× |
| Stock | Code | 1.25× | 1.24× | 1.18× | 1.27× | 125.2 → 107.3 | 1327.8 → 1079.8 | 1.23× |
| Stock | Tool calls | 3.60× | 3.52× | 3.21× | 3.40× | 345.3 → 258.0 | 1789.6 → 679.9 | 2.63× |
| Stock | Familiar calls | 3.85× | 3.44× | 3.36× | 3.28× | 357.6 → 244.2 | 1867.3 → 678.9 | 2.75× |
| Heretic | Prose | 1.07× | 0.80× | 0.82× | 0.97× | 113.3 → 101.0 | 1405.5 → 1517.4 | 0.93× |
| Heretic | Code | 1.55× | 1.24× | 1.26× | 1.43× | 120.4 → 102.4 | 1389.0 → 1029.8 | 1.35× |
| Heretic | Tool calls | 3.87× | 3.31× | 3.23× | 3.78× | 340.9 → 260.6 | 1864.5 → 691.2 | 2.70× |
| Heretic | Familiar calls | 4.69× | 3.25× | 3.23× | 4.25× | 344.9 → 228.2 | 1934.3 → 645.3 | 3.00× |

The round columns show the ratio of Volna to Original decode speed in that round. Timing columns give means across all four rounds, Original → Volna. Time ratio divides Original time by Volna time. Values below 1 mean a slowdown.

- The [pinned comparison set](https://github.com/rothenberger01/lfm3-m4-lab/tree/b305693a3f755067115fb492c928d9eb4b2a94d5/comparison) has one English and three Russian prose prompts, two English and two Russian code prompts, and six Russian tool prompts. Four exercise variations in field order, schema and identifiers. The other two use familiar truck arrival requests. We preserve the dataset’s separate groups.
- Every prose and code generation reached the **128-token limit**. All tool batches ended naturally within 320 tokens. Matching tokens cannot establish factual correctness or working code.
- Each round changed the prompt order. Original ran first in rounds 1 and 3. Volna ran first in rounds 2 and 4. The first measurement on each worker followed a 24-token warm-up. We kept every round.
- Speeds are pooled within a task. We divide all tokens after each first token by their combined decode time. First token measures the engine's latency including input processing. Time to stop includes local worker communication and proposal preparation. The [stock](card.md) and [Heretic](heretic.md) cards use the engine timer for mean total, which excludes local communication. Both timings appear in the [round data](results.json).

## Six workloads in English and Russian

The English rows below are the same measurements as the [English results](#english-results). **90/104 pairs matched** across both languages. The two modes agreed on all 80 pairs outside prose. On prose they matched on 6/12 pairs with stock weights and 4/12 with Heretic. We report those rates for diagnosis only. The results do not establish whether one continuation was better.

The [Linux measurement script](matrix_cpu.py) runs the same [writing tasks](../tasks.py) and [tool schemas](../../public_cli/tools.py) as the Mac matrix on LFM3-1.7B. Each language and weight set has 26 pairs. The six prose prompts run once. Tables, JSON, Python and math each have four prompts. Two tool prompts run twice each. The four tool batches contain 18 requested calls in total.

| Language | Task | Stock tok/s | Ratio | Exact | Passed | Heretic tok/s | Ratio | Exact | Passed |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| English | Prose | 106.3 → 99.5 | — | 3/6 | — | 104.0 → 90.5 | — | 2/6 | — |
| English | Python | 106.8 → 155.3 | 1.45× | 4/4 | 1/4 | 106.3 → 163.6 | 1.54× | 4/4 | 1/4 |
| English | Math | 105.6 → 163.5 | 1.55× | 4/4 | 0/4 | 105.3 → 178.4 | 1.69× | 4/4 | 0/4 |
| English | JSON | 105.6 → 210.4 | 1.99× | 4/4 | 4/4 | 104.6 → 225.1 | 2.15× | 4/4 | 3/4 |
| English | Tables | 106.9 → 235.9 | 2.21× | 4/4 | 3/4 | 106.7 → 231.3 | 2.17× | 4/4 | 3/4 |
| English | Tool calls | 102.6 → 358.4 | 3.49× | 4/4 | 4/4 | 103.4 → 345.5 | 3.34× | 4/4 | 4/4 |
| Russian | Prose | 105.7 → 82.0 | — | 3/6 | — | 104.1 → 83.1 | — | 2/6 | — |
| Russian | Python | 105.6 → 145.2 | 1.37× | 4/4 | 0/4 | 102.6 → 141.0 | 1.37× | 4/4 | 0/4 |
| Russian | Math | 107.1 → 123.6 | 1.15× | 4/4 | 0/4 | 104.3 → 143.6 | 1.38× | 4/4 | 0/4 |
| Russian | JSON | 109.7 → 197.3 | 1.80× | 4/4 | 3/4 | 107.0 → 183.5 | 1.72× | 4/4 | 3/4 |
| Russian | Tables | 106.8 → 210.6 | 1.97× | 4/4 | 3/4 | 102.6 → 209.1 | 2.04× | 4/4 | 3/4 |
| Russian | Tool calls | 100.3 → 383.0 | 3.82× | 4/4 | 4/4 | 99.4 → 354.2 | 3.56× | 4/4 | 4/4 |

Each cell with an arrow compares Original → Volna. Exact counts matching tokens and stops. Passed counts accelerated outputs meeting the task check. A dash in that column means ungraded prose. A failed or truncated answer still contributes to the measured speed. We suppress the ratio if any pair in a row differs.

<details>
<summary><strong>First token, time to stop and natural stops for all 24 comparisons</strong></summary>

Both time columns are means in milliseconds. EOS counts accelerated generations that ended naturally. This test allows 192 tokens for writing and 320 for tool calls.

| Language | Task | Stock first | Stock to stop | EOS | Heretic first | Heretic to stop | EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| English | Prose | 211.8 → 188.3 | 2009.7 → 2108.4 | 0/6 | 228.6 → 208.2 | 2068.0 → 2319.6 | 0/6 |
| English | Python | 121.4 → 109.8 | 1794.9 → 1259.9 | 1/4 | 124.3 → 109.7 | 1819.7 → 1210.7 | 1/4 |
| English | Math | 134.0 → 92.7 | 1944.3 → 1261.8 | 0/4 | 122.7 → 98.8 | 1855.0 → 1121.2 | 1/4 |
| English | JSON | 160.6 → 163.3 | 1127.2 → 648.6 | 4/4 | 185.8 → 147.0 | 1162.2 → 600.8 | 4/4 |
| English | Tables | 119.7 → 103.3 | 965.3 → 486.4 | 4/4 | 125.7 → 101.3 | 890.9 → 454.2 | 4/4 |
| English | Tool calls | 304.6 → 227.0 | 1709.8 → 629.6 | 4/4 | 324.6 → 233.2 | 1718.4 → 650.8 | 4/4 |
| Russian | Prose | 270.3 → 255.0 | 2078.7 → 2585.5 | 0/6 | 264.0 → 260.7 | 2100.2 → 2559.7 | 0/6 |
| Russian | Python | 183.5 → 167.8 | 1993.5 → 1484.1 | 0/4 | 188.8 → 166.0 | 2051.1 → 1521.8 | 0/4 |
| Russian | Math | 168.6 → 160.0 | 1533.0 → 1342.0 | 2/4 | 193.9 → 147.5 | 1232.8 → 902.1 | 2/4 |
| Russian | JSON | 190.2 → 147.9 | 1258.1 → 741.5 | 4/4 | 190.1 → 161.4 | 1355.1 → 840.8 | 4/4 |
| Russian | Tables | 164.1 → 150.3 | 1194.9 → 673.2 | 3/4 | 161.2 → 154.0 | 1244.5 → 685.8 | 3/4 |
| Russian | Tool calls | 370.0 → 238.0 | 1807.3 → 615.0 | 4/4 | 371.6 → 251.6 | 1822.2 → 659.0 | 4/4 |

</details>

**What the checks cover.** Tables and JSON must match the expected values and structure. Python checks syntax without running generated code. Two math prompts look for a number anywhere in the answer. The other two require a specific integer alone. Tool validation checks the ordered calls and arguments. See the [full scoring notes](../workloads/README.md#what-the-checks-measure). A handful of prompts cannot establish a model quality score.

The worker order follows the Mac test’s per-pair choices. To avoid competing for the same CPU, the script groups the 26 Original-first pairs together and the 26 Volna-first pairs together. Each worker starts with a 24-token warm-up. The two weight sets run separately. The host is shared, so its load and different generated sequences can affect comparisons between weight sets. Compare the two modes **within a weight set**.

[Stock paired timings](matrix-original.json) · [Heretic paired timings](matrix-heretic.json) · [Recalculate the tables](overview.py)

### Repeating the prose differences

We repeated all 12 writing prompts per weight set in reverse prompt order, running Tree 8 first. Each mode reproduced its own earlier tokens and stop reason **24/24 times** across both weight sets. The two modes disagreed on the same 14 texts as before. Every prose run reached 192 tokens. The positions below count from the first generated token, starting at 1. A dash here means an exact match.

| Weights | Language | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 | Prompt 5 | Prompt 6 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Stock | English | — | 183 | — | 105 | 145 | — |
| Stock | Russian | — | — | 60 | — | 150 | 153 |
| Heretic | English | 139 | — | 182 | — | 58 | 162 |
| Heretic | Russian | 109 | 154 | 172 | — | 182 | — |

The four-round test used different prompts and a shorter limit. It cannot rule out divergence on longer or different requests. The repeat establishes reproducibility on this machine. It does not isolate the underlying cause.

[Repeat script](repeat.py) · [Stock replay](repeat-original.json) · [Heretic replay](repeat-heretic.json)

## Hardware and limitations

- One Intel Xeon Gold 5412U host exposing 24 logical CPUs. The Ubuntu 24.04.5 container had 18 logical CPUs, a 10 GiB memory limit and reduced priority. The worker used 16 threads, OpenMP binding to nearby cores, a 4,096-token context and a microbatch of 512.
- GCC 13.3, CMake 3.28.3, llama.cpp b13368, native x86-64 build, CUDA off. The worker checks GPU offload, the 53,612-entry DFlash2 vocabulary, the four-row output projection and AVX-512 VNNI dispatch. The target model retains its full vocabulary. Host architecture was checked independently. The worker log alone cannot rule out emulation.
- The container exposed no CPU temperature sensor. The CPU quota counters showed no throttling during these runs. This does not rule out thermal effects, changes in clock frequency or contention.
- These findings apply to this CPU, LFM3-1.7B, the two target weight sets and the measured prompts. The Linux run did not use Metal, VL or Omni.

## Reproduce the release test

Use Ubuntu x86-64 with AVX-512 BW and VNNI for this exact configuration. From the Volna AI folder, install the dependencies once. For a general CPU setup, see the [Linux quick start](#run-on-ubuntu).

```bash
sudo apt install build-essential cmake python3 curl tar libdigest-sha-perl ca-certificates
export VOLNA_THREADS=16
nice -n 15 /bin/bash Ubuntu.command --cpu --compact --shortlist --head4 --vnni --lab --card
nice -n 15 /bin/bash Ubuntu.command --cpu --compact --shortlist --head4 --vnni --lab --card --heretic
```

The installer downloads and verifies the files, then prints the report paths. These lab commands use explicit settings independently of `--tune`. The two card files show engine timings. Keep the raw JSON files private because they include prompts and generated content.

### Reproduce the extra measurements

Use the current repository checkout for the additional Python scripts. The original v1.0.1 ZIP contains the Linux engine and the four-round test. Run both commands above first to prepare the cache. Use new output paths.

```bash
cache=${VOLNA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/volna}
nice -n 15 python3 -I -B benchmarks/xeon/matrix_cpu.py "$cache" --variant original --output stock-pairs.json
nice -n 15 python3 -I -B benchmarks/xeon/matrix_cpu.py "$cache" --variant heretic --output heretic-pairs.json
nice -n 15 python3 -I -B benchmarks/xeon/repeat.py "$cache" stock-pairs.json --output stock-repeat.json
nice -n 15 python3 -I -B benchmarks/xeon/repeat.py "$cache" heretic-pairs.json --output heretic-repeat.json
```

To verify your own four-round reports, substitute the two JSON paths printed by `Ubuntu.command` in stock and Heretic order.

```bash
python3 -I -B benchmarks/xeon/summarize.py stock.json heretic.json > my-summary.json
python3 -I -B benchmarks/xeon/check_calls.py stock.json heretic.json > my-calls.json
```

All Linux measurements stay local. The built-in test and the added scripts do not submit results to the Mac benchmark service.
