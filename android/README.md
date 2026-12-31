# Volna Lab for Android

A local benchmark for arm64 Android phones. The app uses the same stock LFM3-1.7B QAD Q4_0 model, DFlash2 Q4_0 draft, 24,576-entry shortlist and six prompts as [Volna Lab on iPhone](../ios/README.md). It runs the CPU verifier on four threads. Inference works offline. The app requests internet access for benchmark summaries. The interface is in Russian.

[Samsung results and thermal traces](measurements/README.md)

## Automatic benchmark summaries

Completed tests on physical phones send a small summary to [Volna](https://volna.patternvo.id) by default. Enable **Только локально** on the phone before starting to keep measurements local. The setting persists. For a single local run use `bash android/device.sh run paired --local` or `python3 -B android/agent_run.py --local`. A command-line run respects the phone setting as well.

The summary includes a coarse model class (selected Samsung and Pixel model codes, otherwise Android), Android major version, CPU build configuration, test suite and order, predefined task IDs, token counts, timings, thermal status at request boundaries and check results. The receiver can see the network address during delivery. Prompts, replies, hashes of generated tokens, timestamps, serial numbers, sensor traces and files stay on the device or testing computer. Emulator, smoke, interrupted and failed runs stay local. Token mismatches are reported as failed checks.

The phone saves the full result before sending. The server issues a one-use ticket and confirms the summary digest. If confirmation fails, use **Повторить отправку** on the phone to retry one queued summary. The private queue holds up to 16 summaries. If it fills, new results remain local until room becomes available. Opening the app or changing the switch never sends past results automatically.

**USB fallback.** If the phone has no network, the connected Mac can relay the same queued summary to Volna over HTTPS. The Mac runner `android/agent_run.py` checks for its own pending result after the run. For a manual retry, use `bash android/device.sh relay` with the phone selected. Reopen the app to clear a matching confirmed entry. The runner respects the local-only switch and `--local`. The relay requires an authorized USB debug connection and reads only the benchmark app's delivery preferences. It never forwards the preferences file. It rechecks the schema and transmits only the original numeric summary. The server deduplicates repeats.

Run `bash android/test-share.sh` on the build Mac to test filtering and receipts against a simulated HTTPS connection without sending anything.

## Run on a physical device

The tested build environment is an Apple silicon Mac with Android Studio and its JBR, SDK platform 36, build tools 36.0.0, platform tools, Android NDK 29.0.14206865, CMake, Ninja and Python 3. Use a 64-bit ARM phone running Android 9 or newer with at least 2 GB available for installation. The two GGUF files and token shortlist together use about 1.28 GB on disk. Peak working memory depends on the runtime.

From the source checkout, fill the model cache once, then compile the application. The shared setup script uses the same asset checksums as iOS. It does not install anything on an Apple device.

```bash
bash ios/prepare.sh
bash android/build.sh
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
"$ANDROID_HOME/platform-tools/adb" devices -l
```

Connect the intended phone by USB. Enable USB debugging in Developer options and accept the [USB debugging prompt](https://developer.android.com/tools/adb#Enabling) on the unlocked phone for your own Mac. Set the serial to the identifier of the physical device listed as `device`.

```bash
export ANDROID_SERIAL="your-phone-serial"
bash android/device.sh install
bash android/device.sh weights
bash android/device.sh run paired
bash android/device.sh stage
```

Keep the app in the foreground. When the stage says `done`, save the report and supply its filename to the checker.

```bash
bash android/device.sh fetch
python3 -B android/report.py dist/Volna-Android/android-YYYYMMDD-HHMMSS.json
```

For a second full pass after cooling, use `bash android/device.sh run paired true true`. The first boolean reverses the order of tasks and paired modes. The second enables the thermal wait, including a 45-second rest before each measured prose response. Use `tools` or `text` in place of `paired` to isolate a workload. To test the UI quickly, use `run smoke`.

Once set up, you can turn off USB debugging and use **Полный тест** for the full comparison or **Агент** for four short commands with pauses. Both buttons enable thermal waiting. The phone shows system thermal pressure. The Mac script below adds temperature samples in degrees where the device exposes them.

If the heat guard stops a run, `python3 -B android/report.py --partial FILE.json` shows only the completed pairs with a thermal warning. Keep separate runs separate. A failed token comparison has no speedup figure.

The APK is a **development build** with a local signing key. The private key and all build files stay in the ignored `dist/Volna-Android` folder. Do not distribute that folder. This build uses `adb run-as` to copy model files directly into app storage and read back the report. It checks all three SHA-256 digests before loading. To replace the build while retaining its data, keep the local signing key and use `bash android/device.sh install --update`.

## CPU configurations

The default APK targets ARMv8-A. Only on devices where `/proc/cpuinfo` reports both `asimddp` and `asimdhp`, you can test the dot-product and half-precision variant with `VOLNA_ARM_ARCH=armv8.2-a+dotprod+fp16 bash android/build.sh`. Record the build alongside each report. Compare Original and Volna in the same binary before comparing binaries.

## Understanding the six tasks

- Original uses one target token per step and keeps both models loaded.
- Tree8 checks eight-position DFlash2 proposals on one Russian and one English passage. The text limit is 192 tokens.
- Wide80 verifies proposals of up to 80 positions on two repeated schemas per language. One batch asks for arrival times of five trucks at their assigned depots. The other checks four product, site and batch combinations. The test generates the commands without sending them anywhere.
- A pair must match input and output token IDs and stop reason. The program checks the ordered function names and arguments against independent reference digests. Reported rates exclude the first token. Request time includes prompt processing and proposal preparation after warm-up.
- Android 10 and later provide thermal status categories. Severe heat stops the run. Emulator timings are excluded. An Android 12 arm64 emulator completed all six pairs with all 964 output tokens matching and all 18 calls valid. That run tests integration only.

## Thermal check for an intermittent agent

To build with both SDOT and the guarded Q4_0 row layout on a compatible device, run the following commands from this checkout. Packing increases working memory on startup. Both modes in each pair use the same binary. Token checks still apply.

```bash
VOLNA_ARM_ARCH=armv8.2-a+dotprod+fp16 VOLNA_ANDROID_REPACK=1 bash android/build.sh
bash android/device.sh install --update
bash android/device.sh run paired true true
```

After the full benchmark finishes and the device cools, run `python3 -B android/agent_run.py`. It starts a separate four-turn test using one truck or inventory query per turn. It keeps the model loaded for 30 seconds after each response. No external tools run. The benchmark verifies the expected function name and arguments independently. This mode measures latency and heat without running a second decoding strategy after every response.

Use `python3 -B android/agent_run.py --text` to collect the same sensors while running a separate prose comparison. It adds the rest interval outside the request timer for both Original and Tree8.

The Mac samples the phone's reported skin sensor, battery temperature and Android thermal status at roughly two-second intervals using ADB. Unsupported sensors stay empty. These are distinct from CPU die temperature and power consumption. The app stays in the foreground. Idle time, external power, display state and prior load all affect the readings. The JSON and CSV files remain under `dist/Volna-Android`. The paired test and the intermittent test have separate result files.

For repeated runs the wait option delays model loading and can pause between tasks. Inference stops when Android reports severe heat. The benchmark checks for thermal pressure during generation as well as at the boundaries of each request. The CPU verifier can interrupt work between successive groups of tokens.
