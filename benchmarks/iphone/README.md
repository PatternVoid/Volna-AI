# LFM3 on iPhone

[Volna AI](../../README.md) · [Web report](https://volna.patternvo.id/iphone) · [Source data](results.json) · [Mac measurements](../README.md) · [Linux measurements](../xeon/README.md)

## Decode speed

**These are external measurements.** Volna AI v1.0.2 ships for Mac and Linux. We have not tested Volna on iPhone.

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

The cited iPhone tests cover text and vision only. They do not establish Omni, Heretic or Wide80 performance on a phone.
