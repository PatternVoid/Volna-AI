# Volna JNI benchmark core

Build from the project root with `bash android/native/build.sh`. The native build uses CMake, Ninja, Python 3 and Android NDK r29. It writes `dist/Volna-Android/native/libvolna.so`. Rebuild the APK after changing this library.

- `VOLNA_SOURCE` selects the Volna-AI checkout containing `metal/` and `wide/`.
- `VOLNA_LLAMA_ARCHIVE` points to the pinned llama.cpp b13368 tarball. The build verifies its SHA-256 before extraction.
- `ANDROID_NDK_HOME` overrides the SDK's `ndk/29.0.14206865` directory.
- The default target is arm64-v8a with baseline ARMv8-A instructions and a statically linked C++ runtime. An optional `VOLNA_ARM_ARCH=armv8.2-a+dotprod+fp16` build requires both dot product and FP16 vector instructions. Use that option only on hardware confirmed to support them.
- The library targets native API 26. The surrounding application can set a higher minimum Android version.

The JNI class is `id.patternvo.volna.bench.Engine`. Create one handle with the local LFM3-1.7B QAD Q4_0 model, DFlash2 Q4_0 draft, 24,576-entry shortlist and four CPU threads. The engine adds the tokenizer's Cyrillic pieces. It keeps the target output projection intact and prunes only the draft vocabulary. Calls are serialized because the verifier publishes one active tree to ggml. Release the handle in a `finally` block.

| Mode | Generation |
|---|---|
| 0 | Original, one target token per pass |
| 1 | DFlash2 drafts a tree with 8 or 15 positions, or dynamic width when the width argument is 0 |
| 2 | Wide80 verifies a candidate supplied by the caller in blocks of up to 80 tokens |

The CPU verifier uses the same weights and prompt templates as the iPhone test. It does not require Metal, Vulkan or an Android NPU. The app must check exact input IDs, output tokens, stop conditions and tool arguments for each measured pair. A benchmark on a physical phone is needed to establish any speedup.

## Optional Q4_0 packing experiment

On devices with ARM dot product and FP16 vector support, build a separate library for an A/B test.

```bash
VOLNA_ANDROID_NATIVE="$PWD/dist/Volna-Android/repack" \
VOLNA_ARM_ARCH=armv8.2-a+dotprod+fp16 \
VOLNA_ANDROID_REPACK=1 bash android/native/build.sh
```

The output is `dist/Volna-Android/repack/libvolna.so`. The generic build remains in its own directory. The experiment interleaves Q4_0 projection rows for the CPU kernels when loading both models. A type guard preserves the original Q6_K output rows and Q8_0 selector tables. The feature is disabled by default. Loading may take longer and use additional memory. Floating-point accumulation may differ, so also compare Original to the unpacked build when evaluating exactness.

The repack build fails initialization if no matrices were packed. It logs the count under `VolnaNative` and adds `repacked_q4_tensors` to the native generation JSON. This count indicates that loading used the requested format. It cannot establish an improvement in speed or token agreement.
