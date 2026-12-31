# Samsung SM-G986B · Exynos 990

[Install Volna Lab](../README.md) · [iPhone 15 Pro](../../benchmarks/iphone/README.md) · [Mac](../../README.md)

**One command took 2.29 seconds on average.** We issued four commands with a 30-second pause after each. From the first sampled command to the end of the last pause, the Android SKIN reading fell from **37.5 to 36.4 °C**. In a separate benchmark, back-to-back generations for a longer answer triggered a thermal stop.

![Two temperature traces on Samsung. The intermittent run ended at 36.4 °C. The paired test stopped at 42.1 °C.](temperature.svg)

Both tests used the same phone on USB power with the app in the foreground. The chart includes startup and waiting. The four large dots mark samples taken during the single commands. Each panel has its own elapsed-time axis. We ran the paired benchmark on the right first. The phone was still cooling when we started the intermittent test. These are observations from one device, with different starting conditions and workloads. They cannot isolate the effect of Volna on heating or establish battery life.

## A short command every half minute

We loaded both models once and kept them in memory through all four pauses. Wide80 proposed a single function call from the supplied schema and identifiers. The verifier checked it against the target model. All four function names and argument sets passed the independent check. The test generated requests locally. It made no network calls and timed no external services.

| Command | Language | Output tokens | Request ms | Android status after 30 s |
|---|---|---:|---:|---|
| Truck arrival time | RU | 30 | 2178 | Light |
| Inventory check | EN | 35 | 2291 | Light |
| Inventory check | RU | 35 | 2429 | Light |
| Truck arrival time | EN | 30 | 2254 | Light |

The four requests took **9.15 s** plus **120 s** of intentional idle time. The 7.1% share of request time describes the schedule. CPU utilization and power consumption were not measured. During the commands and pauses, sampled SKIN values stayed within 36.4–37.5 °C and battery readings within 36.5–37.5 °C. Android reported light thermal pressure throughout. Initial model loading is excluded from request time. This test ran only the optimized path, so it provides no speedup ratio.

[Command report](agent.json) · [Sensor samples, about every 2 seconds](agent-sensors.csv)

## Four completed pairs before the thermal stop

The paired benchmark generated each response twice, alternating which mode ran first. Both modes used the same four CPU threads and packed weights. Original generated one token per step. Wide80 verified up to 80 positions per pass. All **580 output tokens** matched Original across the four batches, including **18 validated calls**. These are two specific schemas, with the same input format as the iPhone test.

| Task | Original tok/s | Volna tok/s | Decode gain | Request ms | Full gain | Checks |
|---|---:|---:|---:|---:|---:|---|
| 4 inventory checks EN | 15.7 | 39.1 | 2.50× | 10474 → 5370 | 1.95× | passed |
| 4 inventory checks RU | 15.8 | 47.3 | 2.99× | 10466 → 4553 | 2.30× | passed |
| 5 truck ETA queries EN | 16.4 | 41.3 | 2.53× | 10563 → 5355 | 1.97× | passed |
| 5 truck ETA queries RU | 15.8 | 48.2 | 3.04× | 11117 → 4689 | 2.37× | passed |

The phone cooled between pairs. The two arms of each pair ran consecutively. During the subsequent English prose pair, Android reported severe thermal pressure. The guard stopped generation and discarded the incomplete pair. The last sampled SKIN reading was **42.1 °C**, with a battery reading of **39.0 °C**. The guard uses the Android status, so 42.1 °C is specific to this observation. The Russian passage was still pending when the run ended.

[Partial report, original failure preserved](paired.json) · [Sensor samples, about every 9 seconds](paired-sensors.csv)

## Separate prose test

Both 192-token passages matched Original, but **Original was faster for prose in both languages**. This run added at least 45 seconds of rest before every measured response. Original ran first in Russian, then Tree8 ran first in English. The rest intervals were outside both timers. The binary used the same native inference library as the earlier test. The highest sampled SKIN reading in this separate run was **39.9 °C**. Android reported light thermal pressure in all samples.

| Task | Original tok/s | Volna tok/s | Decode gain | Request ms | Full gain | Checks |
|---|---:|---:|---:|---:|---:|---|
| Prose RU | 14.2 | 7.2 | 0.51× | 14829 → 27862 | 0.53× | passed |
| Prose EN | 15.6 | 8.5 | 0.54× | 13299 → 23590 | 0.56× | passed |

[Prose report](text.json) · [Prose temperatures](text-sensors.csv)

## How to reproduce

This Android 13 test used the stock LFM3-1.7B QAD Q4_0, DFlash2 Q4_0 and 24,576-entry shortlist from the Mac package. The CPU build enabled ARM dot product and FP16 vector instructions with experimental Q4_0 row packing. The engine reported 200 packed tensors. These measurements compare decoding modes within that build. The test does not isolate the benefit of packing or measure GPU performance or general model quality.

Rates count tokens after the first token. Full request time includes prompt processing, proposal preparation and generation. Pair comparisons exclude warm-up, model loading and cooling. The app checks prompt IDs, emitted token IDs and termination reason before reporting a gain. A failed comparison has no published speedup. The device JSON omits absolute start times here. Single-command starts use offsets from the first command. The CSVs show elapsed time on the sampling computer.

Follow the [build instructions](../README.md#thermal-check-for-an-intermittent-agent). Current builds add cooling time before each measured prose answer when thermal waiting is on. The original paired run predates this extra pause. To check the stored reports and regenerate the graph from the repository root, run

```bash
python3 -B android/measurements/verify.py
python3 -B android/report.py --partial android/measurements/paired.json
python3 -B android/report.py android/measurements/text.json
python3 -B android/measurements/plot.py > android/measurements/temperature.svg
```
