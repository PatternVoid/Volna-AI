# Where benchmark results go

Current development builds save the full report on your device. By default, a completed, eligible benchmark submits a short summary to [Volna](https://volna.patternvo.id) for review. The operator receives a private Telegram notification. **You can disable submission before any run.** Existing installations and release archives retain their original behavior until updated.

| Platform | Standard sender | Keep this run local | After a network failure |
|---|---|---|---|
| Apple silicon | [Benchmark.command](../macbench/README.md) | `--local` | Use `--send` with the saved `share.json` |
| Linux x86-64 CPU | [Ubuntu.command](../benchmarks/xeon/README.md#run-on-ubuntu) default CPU check or `--cpu --lab` | `--local` | Run `bash Ubuntu.command --send FILE.share.json` |
| iOS | [Volna Lab](../ios/README.md) on a physical device | Turn on **Только локально** or pass `--local` to the runner | Retry in the app |
| Android | [Volna Lab](../android/README.md) on a physical device, including the four-command test | Turn on **Только локально** or add `--local` to the runner | Retry in the app or use the [USB relay](../android/README.md#automatic-benchmark-summaries) |

The Android Mac runner can relay its own queued summary over USB if the phone is offline. Both the switch and `--local` disable this fallback. For an earlier queued result, use `bash android/device.sh relay` and reopen Volna Lab.

Only benchmark flows have a sender. Personal chat, user files and prompts, model responses, token IDs, file paths, hostnames, serial numbers and account information stay out of these reports. Standalone research scripts, including the bilingual Linux matrix, are separate from the standard senders. Old local reports are never uploaded in bulk. Keep a local copy of anything you need to retain.

## What each summary contains

- **Mac** sends the [existing Mac metrics](../macbench/README.md#automatic-submission-and-local-reports), including model, weights, chip, power, temperatures where available, timings, checks and per-language results.
- **Linux CPU** sends a recognized CPU model, thread count, weight variant, tree width, kernel options, task group, number of requests, generated tokens after the first, and pooled engine timings. The sender compares Original with the tree worker or Wide80. Engine time excludes interprocess communication. It skips GPU runs, diagnostics, custom weights, unknown processor labels and failed comparisons.
- **Mobile** sends a device model code or a generic class, major OS version, backend configuration, suite, order, fixed task IDs, token counts, timings and check flags. It includes OS thermal levels at the beginning and end of each response. The detailed temperature logs recorded by a connected Mac stay local. The single-command test includes just the accelerated times. Mobile uploads require stock model files and the standard eight-position configuration. Emulators, smoke tests, interrupted runs and incomplete suites are excluded. A completed pair with differing tokens is marked as such and receives no speedup claim.

The receiver requires a one-use ticket tied to the summary, validates the fields and throttles writes. A receipt confirms intake or a duplicate. The service cannot independently verify the claimed hardware or measurements. New mobile and CPU reports are kept out of the public Mac aggregate. The current mobile apps are development builds. No application-store release is required to run a locally signed build.
