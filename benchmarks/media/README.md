# Media benchmarks on Apple M4 Max

[Volna AI](../../README.md) · [Aggregate results](summary.json) · [Test inputs](../../wide/media_cases.py) · [Measurement code](../../wide/media_bench.py)

**96 of 96 accelerated replies matched Original** across two rounds with stock and Heretic weights. On three images, LFM3-VL-2B with stock weights and Tree 8 decoded at **470.16 tok/s**, up from **220.13 tok/s**. Mean time per request fell from 515.47 to 300.70 ms. The median first token arrived about 4 ms later.

**88 of the 128 timed replies reached the 96-token limit.** The remaining 40 ended naturally. The timings cover the generated portion of each answer. The tests used three images, one synthesized voice memo and one image paired with that same memo. Two rounds repeat those inputs. Small differences between Tree 8 and Adaptive provide little evidence for choosing one over the other on new inputs.

## Reading the tables

- **Original** generates one token at a time with the same target weights as the accelerated mode. Every ratio uses the Original row for that model, input type and weight set.
- **Decode** divides all generated tokens after each first token by the combined decoding time. **TTFT** is the median time to the first token. **Mean total** includes media encoding, prompt processing and generation. Model loading and warm-ups are excluded.
- **Exact** counts replies with matching inputs, generated sequence and stop reason. Original rows use the first round as their reference. Accelerated rows use Original from the same round. **EOS** counts replies that ended naturally. Matching sequences can contain mistakes. We did not score image understanding, transcription accuracy or answer quality.

## LFM3-VL-2B · Images

Three diagrams test chart reading, grid extraction and route comparison. Each mode ran six times per weight set.

| Weights | Mode | Decode tok/s | vs Original | Median TTFT (ms) | Mean total (ms) | Exact | EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Stock | Original | 220.13 | 1.00× | 103.58 | 515.47 | 6/6 | 2/6 |
| Stock | Tree 8 | 470.16 | 2.14× | 107.73 | 300.70 | 6/6 | 2/6 |
| Stock | Tree 15 | 407.17 | 1.85× | 108.33 | 330.92 | 6/6 | 2/6 |
| Stock | Adaptive | 469.46 | 2.13× | 108.00 | 301.09 | 6/6 | 2/6 |
| Heretic | Original | 218.88 | 1.00× | 103.92 | 537.88 | 6/6 | 0/6 |
| Heretic | Tree 8 | 466.39 | 2.13× | 108.14 | 311.98 | 6/6 | 0/6 |
| Heretic | Tree 15 | 380.79 | 1.74× | 108.23 | 357.70 | 6/6 | 0/6 |
| Heretic | Adaptive | 459.65 | 2.10× | 108.30 | 315.04 | 6/6 | 0/6 |

## LFM3-Omni-2B · Images

Omni received the same three diagrams and questions as VL.

| Weights | Mode | Decode tok/s | vs Original | Median TTFT (ms) | Mean total (ms) | Exact | EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Stock | Original | 215.35 | 1.00× | 106.37 | 518.07 | 6/6 | 2/6 |
| Stock | Tree 8 | 330.36 | 1.53× | 110.60 | 379.03 | 6/6 | 2/6 |
| Stock | Tree 15 | 265.99 | 1.24× | 110.78 | 444.20 | 6/6 | 2/6 |
| Stock | Adaptive | 329.86 | 1.53× | 110.99 | 379.82 | 6/6 | 2/6 |
| Heretic | Original | 215.96 | 1.00× | 106.37 | 515.32 | 6/6 | 2/6 |
| Heretic | Tree 8 | 294.62 | 1.36× | 110.77 | 410.79 | 6/6 | 2/6 |
| Heretic | Tree 15 | 241.91 | 1.12× | 109.84 | 475.12 | 6/6 | 2/6 |
| Heretic | Adaptive | 295.63 | 1.37× | 110.53 | 409.71 | 6/6 | 2/6 |

## LFM3-Omni-2B · Audio

The model transcribed a synthesized voice memo and summarized two transfers. Both rounds used the same recording.

| Weights | Mode | Decode tok/s | vs Original | Median TTFT (ms) | Mean total (ms) | Exact | EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Stock | Original | 215.11 | 1.00× | 92.49 | 506.23 | 2/2 | 2/2 |
| Stock | Tree 8 | 346.22 | 1.61× | 96.13 | 353.19 | 2/2 | 2/2 |
| Stock | Tree 15 | 284.54 | 1.32× | 96.70 | 409.48 | 2/2 | 2/2 |
| Stock | Adaptive | 346.86 | 1.61× | 96.72 | 353.31 | 2/2 | 2/2 |
| Heretic | Original | 215.35 | 1.00× | 93.27 | 506.55 | 2/2 | 2/2 |
| Heretic | Tree 8 | 360.05 | 1.67× | 96.92 | 344.11 | 2/2 | 2/2 |
| Heretic | Tree 15 | 300.40 | 1.39× | 96.02 | 392.29 | 2/2 | 2/2 |
| Heretic | Adaptive | 365.20 | 1.70× | 96.16 | 339.86 | 2/2 | 2/2 |

## LFM3-Omni-2B · Image and audio together

The model used an inventory chart and the spoken transfers to calculate updated quantities. All replies reached the output limit.

| Weights | Mode | Decode tok/s | vs Original | Median TTFT (ms) | Mean total (ms) | Exact | EOS |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Stock | Original | 214.69 | 1.00× | 179.44 | 621.94 | 2/2 | 0/2 |
| Stock | Tree 8 | 331.23 | 1.54× | 187.45 | 474.27 | 2/2 | 0/2 |
| Stock | Tree 15 | 278.70 | 1.30× | 187.90 | 528.77 | 2/2 | 0/2 |
| Stock | Adaptive | 331.27 | 1.54× | 187.40 | 474.18 | 2/2 | 0/2 |
| Heretic | Original | 218.14 | 1.00× | 178.56 | 614.05 | 2/2 | 0/2 |
| Heretic | Tree 8 | 363.54 | 1.67× | 187.91 | 449.23 | 2/2 | 0/2 |
| Heretic | Tree 15 | 312.38 | 1.43× | 186.58 | 490.69 | 2/2 | 0/2 |
| Heretic | Adaptive | 364.96 | 1.67× | 187.15 | 447.45 | 2/2 | 0/2 |

## Reproduce locally

From the repository root on an Apple silicon Mac, use the following commands. First use downloads the models and builds the media engine. Heretic creates separate modified weights. The audio fixture uses the macOS Samantha voice, which can vary by system.

```bash
/bin/bash Media.command vl --rounds 2 --cap 96 --card
/bin/bash Media.command vl --heretic --rounds 2 --cap 96 --card
/bin/bash Media.command omni --rounds 2 --cap 96 --card
/bin/bash Media.command omni --heretic --rounds 2 --cap 96 --card
```

The benchmark runs locally. Keep the detailed reports private. They contain enough data to reconstruct model inputs and replies. The [published JSON](summary.json) contains aggregates only.

### Run conditions

- Volna AI v1.0.0 on Apple M4 Max, Metal, llama.cpp b13368, four CPU threads, 4,096 context positions and a microbatch of 512. The target weights were checked against the stock and Heretic SHA-256 values in the [release manifest](../../macbench/variants.json).
- The first round ran Original, Tree 8, Tree 15 and Adaptive in order. The second round reversed the modes and the input order. Each worker warmed up before timing. Every timed request recomputed media features. This suite did not record a temperature trace.
- Adaptive used a tree cost ratio of 1.34. Of 726 observed adaptive tree passes, 724 used eight positions and two used fifteen.
