# Heretic mode

Heretic is an optional set of modified LFM3 weights for text, VL and Omni. The interface and acceleration profiles stay the same. This is an experimental change to refusal behavior. It can also change the quality of individual answers. It does not guarantee that a model will answer every prompt.

## Start in one step

On Mac, open `Heretic.command` or run the command below.

```bash
/bin/bash Volna.command --heretic
```

Use `/bin/bash Volna.command` to return to stock. No persistent setting changes. `--mode original` controls **decoding** and can be combined with either weight set.

| Goal | Command |
|:---|:---|
| Original decoding with modified weights | `/bin/bash Volna.command --heretic --mode original --stats` |
| Flow with modified VL weights | `/bin/bash Volna.command --family vl --heretic --stats` |
| Spark with modified Omni weights | `/bin/bash Volna.command --family omni --heretic --stats` |
| Ask about an image | `/bin/bash Media.command vl --heretic --ask "Read the chart." chart.png` |
| Transcribe a recording | `/bin/bash Media.command omni --heretic --ask "Transcribe." memo.wav` |
| Generate proposed tool calls | `/bin/bash Tools.command --heretic --input examples/inventory.json` |
| Text on Ubuntu x86-64 | `/bin/bash Ubuntu.command --cpu --heretic --ask "Write a review."` |

## What gets installed

The first request for a model checks the matching Liquid AI GGUF, downloads a release artifact and checks its pinned SHA-256 digest, then applies the changes to a new local copy. The installer verifies the final digest before activating the file. All three changes together download about 56 MB. Allow another 1.05 GB per modified GGUF alongside the stock models and drafts.

| Model | Change package | Extra disk space |
|:---|:---|---:|
| LFM3-1.7B | [Text · 19.0 MB](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-Heretic-text-v1.0.0.zip) | 1.05 GB |
| LFM3-VL-2B | [VL · 19.4 MB](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-Heretic-vl-v1.0.0.zip) | 1.05 GB |
| LFM3-Omni-2B | [Omni · 17.2 MB](https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/Volna-Heretic-omni-v1.0.0.zip) | 1.05 GB |

The cache lives in `~/Library/Application Support/Volna/heretic` on macOS or `~/.cache/volna/heretic` on Linux with the default cache settings. If a modified file exists with an unexpected hash, the installer stops. Move the unexpected file aside before retrying. The original target is always retained.

These unofficial changes modify selected Q4_0 projection scales. The [LFM Open License](../licenses/LFM-Open-License.txt) covers the modified models. The [manifest](../macbench/variants.json) provides the source, package and result hashes. See the [local installer](../macbench/variants.py) and [notices](../THIRD_PARTY_NOTICES.md).

## Check speed and token agreement

To compare both weight sets locally, run the standard suite with uploads off.

```bash
/bin/bash Benchmark.command --variant both --local --open
```

The benchmark compares each accelerated answer against Original on the same weights. An exact match shows that acceleration preserved the output for that test. Changing from stock to Heretic can change the answer. Review the [benchmark submission policy](../macbench/README.md) before dropping `--local`.
