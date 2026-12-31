# Third-party notices

Volna’s [MIT license](LICENSE) covers PatternVoid’s code. Third-party components retain their own terms. The installers download the files needed for the selected mode and verify their SHA-256 hashes.

## Runtime and build tools

- **[llama.cpp and ggml, b13368](https://github.com/ggml-org/llama.cpp/tree/b13368)** · Copyright (c) 2023–2026 The ggml authors. The build fetches the upstream source and applies Volna’s integration patches locally. The [upstream MIT notice](licenses/llama.cpp.txt) covers upstream code, including excerpts in the patches.
- **[CMake 3.31.10](https://github.com/Kitware/CMake/blob/v3.31.10/Copyright.txt)** · Copyright 2000–2024 Kitware, Inc. and Contributors. The Mac installer downloads this build tool when a suitable local version is unavailable.

## Models and token frequencies

The weights, media projectors and frequency table are downloaded separately under the [LFM Open License v1.0](https://www.liquid.ai/lfm-license). Review its commercial use and redistribution terms before deployment. Links below point to the exact model revisions selected by Volna.

| Target weights by Liquid AI | Draft weights | Draft publisher |
|---|---|---|
| [LFM3-1.7B QAD Q4_0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) | [DFlash2 Q4_0](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/tree/d061c25fbbc1c516a1e0ff077e0195bf860d2277) | Liquid AI |
| [LFM3-VL-2B QAD Q4_0 and F16 projector](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849) | [DFlash2 Q4_0](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2-GGUF/tree/029d22bdaef815fd6ec44e9a6b01521b947a1729) | Liquid AI |
| [LFM3-Omni-2B Q4_0 and F16 projector](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72) | [DSpark Lite 32K Paretrix Balanced](https://huggingface.co/Soulfate24/LFM3-Omni-2B-DSpark-Paretrix-GGUF/tree/8b5de34e80d76ccdeb8996193d01208f7edbce7c) | Soulfate24 |

Volna builds the DFlash2 shortlist locally from Liquid AI’s [token frequency table](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/token_freq_mix.npy). See the [license at that revision](https://github.com/Liquid4All/lfm3-metal/blob/2ac2333bb1f6509d193813f2d3620618c7a16dfc/LICENSE).

## Ubuntu benchmark inputs

The optional Ubuntu comparison downloads `prompts.json` and `plan.json` from [TASOR Lab’s pinned comparison dataset](https://github.com/rothenberger01/lfm3-m4-lab/tree/b305693a3f755067115fb492c928d9eb4b2a94d5/comparison). These files remain separate from the release. The Mac benchmark uses Volna’s own bilingual writing tasks.

## Optional Volna Heretic changes

Pattern Void modified Q4_0 projection scales for the three Liquid AI models above using Heretic calibration. These are unofficial modifications. The separate change packages include a modification notice and the [LFM Open License v1.0](licenses/LFM-Open-License.txt), which governs the modified weights. [Release checksums](macbench/variants.json) identify each original model, change package and final local file. No GGUFs are included in this repository.
