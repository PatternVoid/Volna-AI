# Volna Lab on iPhone 15 Pro

[Build and install with Xcode](../../ios/README.md) · [Device JSON](iphone-15-pro.json) · [Mac measurements](../README.md) · [External data](results.json)

**An English passage of 192 tokens took 3.27 seconds instead of 5.33.** The phone also prepared five truck arrival queries in 970 ms instead of 4,420 ms. All generation ran locally on the A17 Pro GPU. This is one complete paired run on iOS 27.2.1, with a warm-up for each mode.

| Prompt | Tokens | Original tok/s | Volna tok/s | Decode | Request ms | Full request |
|:---|---:|---:|---:|---:|---:|---:|
| Prose · RU | 192 | 37.0 | 60.6 | 1.64× | 5450 → 3449 | 1.58× |
| Prose · EN | 192 | 37.5 | 62.8 | 1.68× | 5329 → 3270 | 1.63× |
| 5 truck arrival queries · RU | 150 | 37.3 | 261.8 | 7.01× | 4467 → 1065 | 4.19× |
| 5 truck arrival queries · EN | 150 | 37.2 | 264.8 | 7.12× | 4420 → 970 | 4.56× |
| 4 inventory checks · RU | 140 | 37.4 | 272.2 | 7.29× | 4233 → 1032 | 4.10× |
| 4 inventory checks · EN | 140 | 36.8 | 258.0 | 7.01× | 4236 → 983 | 4.31× |

## What the phone did

- **Original** generates one token at a time in the same app, with the same weights and draft resident in memory. It provides a baseline within Volna Lab. We did not run a separate Liquid AI app on this phone.
- **Flow** verifies an eight-position DFlash2 tree. Generating the 191 tokens after the first took 73 steps in Russian and 80 in English, down from 191 in each language.
- **Wide80** reads a function schema and the identifiers in a prompt. It proposes a batch and the model checks up to 80 positions at a time. Five `truck_eta` calls ask for arrival times at depots. Four `check_stock` calls identify products, sites and batches. Both tasks completed verification in two steps per language. Network calls and execution of the tools are outside this test.

The runner alternated the order within pairs. Decode speed excludes the first token. Full request time includes prompt processing, candidate preparation and generation, measured before external validation. Ratios use unrounded times. Model loading and warm-up are excluded. The app checked prompt IDs, all **964 output tokens**, stop reasons and the arguments and order of all **18 calls**. Agreement on six prompts cannot establish general answer quality.

## Heat and repeatability

iOS reported fair thermal conditions at the start and end of every measured request. An immediate repeat in reverse order reached serious thermal pressure and stopped after five pairs. English prose had fallen to 45.5 tok/s with Flow and 34.8 with Original. This incomplete repeat is excluded from the table. The short warm-up check, a suspended run and CPU simulator runs are also excluded. These numbers do not predict sustained generation speed.

## Can I install it?

The [iPhone developer benchmark](../../ios/README.md) uses the same **1.28 GB** of files as the Mac text profile. No extra model conversion, mobile checkpoint or fine-tuning is needed. Build and sign the app on a Mac, then copy the files once. There is no signed IPA, App Store or TestFlight build. This benchmark runs six fixed prompts. It does not provide general chat, image input or audio.

To recompute the table from the saved report, run `python3 -B ios/report.py benchmarks/iphone/iphone-15-pro.json` from the project root.

## External measurements

Liquid AI and Private Mind ran different apps and prompts on other iPhone models. Compare speeds within a matched pair only.

Liquid AI reports mean decode rates in tokens per second. **Speedup** compares the two runs with the same sampling settings. Greedy decoding always takes the most likely next token and is shown separately.

| Device | Model | Benchmark | No draft | DFlash2 | Speedup | DFlash2 greedy |
|:---|:---|:---|---:|---:|---:|---:|
| iPhone 17 Pro | LFM3-1.7B | SpecForge (50 quick) | 69.1 | 246.0 | 3.56× | 277.2 |
| iPhone 18 Pro | LFM3-1.7B | SpecForge (2,320 text) | 104.9 | 395.6 | 3.77× | 461.1 |
| iPhone 18 Pro | LFM3-VL-2B | MMSpec (600 vision) | 106.7 | 352.3 | 3.30× | 382.9 |

The iPhone 17 Pro used a 50-prompt subset. The iPhone 18 Pro used the full text suite. Compare modes within each row. The Mac tests use different prompts and decoding settings.

The developer of Private Mind reported **≈40 tok/s** for text and **≈20 tok/s** with a photo on an **iPhone 16 Pro**. No paired DFlash2 measurement was provided.

[Liquid AI measurements](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/README.md#L31-L45) · [Decoding settings](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/ios/README.md#L89-L96) · [Private Mind report](https://www.reddit.com/r/LocalLLaMA/comments/1xjcipv/lfm317b_and_lfm3vl2b_running_fully_offline_on/)

## How to read the comparison

Liquid AI used its own Metal engine with one sequence at a time, Q4_0 weights for both models, thinking enabled and a 15-node draft tree. The small draft model proposes continuations. The target model checks multiple candidates in one pass.

| Column | Liquid AI setting | Next-token selection |
|:---|:---|:---|
| No draft | `plain-card` | Uses the model card's sampling settings |
| DFlash2 | `dflash2-card` | Uses the same sampling settings with the draft model |
| DFlash2 greedy | `dflash2` | Takes the highest-scoring token with the draft model |

On the iPhone 18 Pro text run, **395.6 ÷ 104.9 = 3.77×**. The 461.1 tok/s run also changed how tokens were selected. The source gives no matching greedy baseline. The ratios here use the published means. They measure generation throughput only and say nothing about time to first token, task accuracy or exact output agreement.

## iPhone 16 Pro · Private Mind

In the [developer's account](https://www.reddit.com/r/LocalLLaMA/comments/1xjcipv/lfm317b_and_lfm3vl2b_running_fully_offline_on/), LFM3-1.7B ran on the GPU with 4-bit MLX weights. The first token arrived in under half a second. With a photo, LFM3-VL-2B took about nine seconds to produce the first token. These are approximate timings from a different app.

## Model files on disk

For storage planning, these are the combined file sizes in our **Mac** cache, rounded in decimal GB. Each row counts the model, the corresponding draft and any media projector. The iPhone engines may package different files. Runtime memory also depends on the context and buffers.

| Model | Draft | Media projector | Total on disk |
|:---|:---|:---|---:|
| LFM3-1.7B | DFlash2 | None | 1.28 GB |
| LFM3-VL-2B | DFlash2 | Vision | 1.66 GB |
| LFM3-Omni-2B | DSpark | Vision and audio | 2.15 GB |

The external tests cover text and vision. We have no Volna Lab phone measurements for VL, Omni or Heretic.
