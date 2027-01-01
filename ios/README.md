# Volna Lab for iPhone

[Read the iPhone 15 Pro results](../benchmarks/iphone/README.md) · [See the benchmark site](https://volna.patternvo.id/iphone) · [Model licenses](../THIRD_PARTY_NOTICES.md)

**This is a developer benchmark distributed as source.** There is no App Store listing, public TestFlight link or downloadable signed IPA. You can read the results without installing anything. To run the benchmark on an iPhone, build and sign it on a Mac using your own Apple development identity. The current interface is in Russian. The test inputs cover English and Russian.

The iPhone uses **the same stock GGUF weights as Volna on Mac**. No mobile checkpoint or conversion is needed. The app runs locally on the phone after a one-time copy. It includes six test prompts and checks their outputs. It has no chat interface. The phone keeps the full JSON report locally and automatically submits a compact summary after eligible tests.

| File transferred to the phone | Purpose | Size |
|---|---|---:|
| `LFM3-1.7B-QAD-Q4_0.gguf` | Target model that approves each output token | 1,049.6 MB |
| `LFM3-1.7B-DFlash2-Q4_0.gguf` | Draft model for prose | 231.9 MB |
| `24576.ids` | Token shortlist built from the pinned frequency table | 98 KB |

Allow about **1.28 GB** for these files, plus space for the app and working memory. File size and peak memory use are different measurements. The [model and token table terms](../THIRD_PARTY_NOTICES.md#models-and-token-frequencies) apply separately from the repository’s MIT license.

## Build on a Mac

Use an Apple silicon Mac with full Xcode selected, an iOS SDK compatible with the phone, a native Python 3.9+ installation, CMake 3.24+ and Ninja. The deployment target is iOS 17. The measured device was an iPhone 15 Pro. Performance and compatibility on other devices remain open questions.

Start from the root of a current source checkout. Replace the example identifier with your own development bundle ID and keep it consistent through signing and installation.

```bash
export VOLNA_BUNDLE_ID=org.example.VolnaLab
bash ios/prepare.sh
bash ios/build.sh iphoneos
```

`prepare.sh` uses the shared Mac cache in `~/Library/Application Support/Volna`. It verifies existing files, downloads missing weights and pinned llama.cpp b13368 source, and builds the shortlist when needed. Close other Volna sessions first. No Mac benchmark runs during setup. `build.sh` applies the Flow patches and builds an unsigned arm64 app under `dist/Volna-iOS/iphoneos`.

## Sign and install

Pair the iPhone with Xcode and enable Developer Mode. Use a development profile that includes this device and matches your bundle ID or a team wildcard. Your Mac must have the matching Apple Development certificate and private key in Keychain. If needed, use a local iOS app project in Xcode with the same identifier and your development team to provision the device first.

Set `PROFILE` to your local development provisioning profile and `PHONE` to the identifier shown by the first command. Keep those values, the signed app and local build logs private.

```bash
xcrun devicectl list devices
PROFILE="/path/to/your.mobileprovision"
PHONE="your-device-identifier"
APP="dist/Volna-iOS/iphoneos/VolnaBench.app"
python3 -B ios/sign.py "$PROFILE"
xcrun devicectl device install app --device "$PHONE" "$APP"
python3 -B ios/device.py weights --device "$PHONE"
```

The signing helper uses the local Keychain through `codesign`. Rebuilding creates a fresh unsigned device app, so repeat the signing and installation steps after code changes. Prefer USB for the file transfer. If a transfer times out, wait for it to stop, check sizes with `python3 -B ios/device.py files --device "$PHONE"` and retry `weights`. The app checks all three SHA-256 digests before loading the model.

## Benchmark sharing

After a completed `paired`, `text` or `tools` run on a physical device with the standard eight-position tree, the app submits a summary to `https://volna.patternvo.id`. It includes the device model code, iOS major version, suite and order, task IDs, token counts, timings, thermal levels, token agreement and tool validation. The summary excludes prompts, answers, token IDs, start times, device names and serial numbers. The app skips simulator, smoke, experimental-width, cancelled and failed runs. Inference works offline.

Enable **Только локально** before starting to disable uploads and clear the pending queue. This setting persists. For one launch from a Mac, append `--local` to `python3 -B ios/device.py run`. The app checks that delivery succeeded and keeps up to eight unconfirmed summaries for manual retries. Use **Повторить отправку** to retry one pending summary when back online. Opening a saved report never triggers a submission. The share icon exports the full local JSON through the system share sheet.

## Measure on the phone

Start Volna Lab and tap **Запустить тест** to run the full suite. Leave the app in the foreground. Switching apps interrupts the run. The share button exports a local JSON report. To start from your Mac and copy back the results, keep the phone unlocked and run these commands one at a time.

```bash
python3 -B ios/device.py run --device "$PHONE" --suite smoke
python3 -B ios/device.py run --device "$PHONE"
python3 -B ios/device.py run --device "$PHONE" --reverse --wait-cool
```

The first command checks a short Russian passage and one English tool batch. The next two run the full suite in opposite orders. Let the phone cool between tests. `--wait-cool` waits up to 150 seconds before model loading for a nominal thermal state or 45 consecutive seconds at fair. A serious or critical thermal state stops the test. iOS reports thermal categories here, not temperatures in degrees.

Each run prints a filename under `dist/Volna-iOS`. Use `python3 -B ios/device.py fetch --device "$PHONE"` to copy the latest result after a manual test. Supply the actual paths of your two completed full reports to generate a Markdown comparison.

```bash
python3 -B ios/report.py dist/Volna-iOS/iphone-FIRST.json dist/Volna-iOS/iphone-SECOND.json
```

Use the same device, build, tree setting and suite across runs. Keep short checks separate. The report rejects simulator runs, incomplete suites and duplicate timestamps. A mismatched pair suppresses gains for that task.

## What is timed

| Mode | Workload |
|---|---|
| **Original** | The same engine and weights, one token at a time. The draft model stays resident. |
| **Flow** | DFlash2 proposes an eight-position tree and LFM3 verifies it. Text generation is capped at 192 tokens per prompt in the full suite. |
| **Wide80** | The app builds a candidate from the input schema and supplied identifiers. LFM3 checks up to 80 positions at once. One task prepares five truck arrival queries and another prepares four inventory checks. No external functions run. |

Each mode gets a warm-up. The runner alternates which mode goes first for each prompt. It checks input IDs, output IDs and the stop reason. For tool batches it also validates the ordered calls, parameters and values against a separate reference digest. Decode rate excludes the first token. Full request time includes prompt processing and candidate preparation. Model loading, warm-up, external validation and tool execution are outside the timer.

Use `--suite text` or `--suite tools` to isolate a workload. The experimental `--tree 15` and `--tree 0` options select a larger tree or adaptive width. The published iPhone 15 Pro run used the default width of eight.

## Simulator limits

`bash ios/build.sh iphonesimulator` builds for an arm64 simulator. This version uses the CPU graph because the simulator lacks the required Metal operations. The three files still belong in the app’s Documents directory. A simulator check diverged at token 18 of the Russian passage. All 192 tokens matched on the tested phone. Use the simulator for UI and integration checks only.


## Check the submission code offline

The test uses the archived iPhone measurements and a mock transport. It does not contact the server or need a connected phone.

```bash
mkdir -p dist/Volna-iOS
xcrun --sdk macosx swiftc -swift-version 5 -parse-as-library \
  ios/App/Report.swift ios/App/BenchmarkShare.swift ios/Tests/Share.swift \
  -o dist/Volna-iOS/share-test
dist/Volna-iOS/share-test benchmarks/iphone/iphone-15-pro.json
```
