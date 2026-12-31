# Four inventory checks in 5.37 seconds on a Samsung CPU

[Compare the devices](../README.md#platforms) · [Measurements](../android/measurements/README.md) · [Install Volna Lab](../android/README.md)

We gave a Samsung SM-G986B four combinations of product, warehouse and batch. The phone had to write a separate inventory request for each one. **Original took 10.47 seconds. Wide80 took 5.37.** Both produced the same 140 tokens with the same four sets of arguments. The phone generated the requests locally. It never contacted a warehouse.

The next test points to a different choice for the same phone. Writing an English passage took **13.30 seconds with Original** and **23.59 seconds with Tree8**. A local assistant on this Exynos 990 could pick its decoding mode based on what it needs to write.

## What the phone did

The app ran the same stock LFM3-1.7B QAD Q4_0 weights as our [Mac](../benchmarks/README.md) and [iPhone](../benchmarks/iphone/README.md) tests. The target model, DFlash2 draft model and token shortlist occupy about 1.28 GB on disk. We used Android 13, four CPU threads, ARM dot product and FP16 vector instructions. The loader repacked 200 Q4_0 matrices. Both sides used that same CPU build. This comparison cannot isolate the effect of repacking or predict performance on a mobile GPU or NPU.

Consider the first record in the [English inventory prompt](../public_cli/tools.py). The user provides `product T62 site ST40 batch GKJ83`. The schema supplies the field names. A compact way to display the first proposed action is

```json
{
  "name": "check_stock",
  "arguments": {"product": "T62", "site": "ST40", "batch": "GKJ83"}
}
```

The [Android code](../android/app/src/main/java/id/patternvo/volna/bench/Task.java) reads the ordered identifiers and builds a candidate in LFM3's tagged tool format. Wide80 lets the model check up to 80 positions together. A separate check after generation compares the actual function names, order and arguments with the expected calls.

For the English inventory batch, Original ran **139 decoding steps** after the first token. Wide80 finished in **two verification passes**. Each of those passes costs more than a one-token step. Prompt processing and proposal preparation also take time. In this case the decoding rate rose **2.50×**, while the full request finished **1.95×** faster.

## Where the time went

| Prompt | Language | Original → Volna, tok/s | Time to prepare, seconds | Time saved |
|:---|:---|---:|---:|---:|
| Four inventory checks | English | 15.7 → 39.1 | 10.47 → 5.37 | 5.10 s |
| Five truck arrival queries | English | 16.4 → 41.3 | 10.56 → 5.36 | 5.21 s |
| Four inventory checks | Russian | 15.8 → 47.3 | 10.47 → 4.55 | 5.91 s |
| Five truck arrival queries | Russian | 15.8 → 48.2 | 11.12 → 4.69 | 6.43 s |

All **580 output tokens** matched Original across [these four batches](../android/measurements/paired.json). All **18 calls** passed the argument check. The rates exclude the first token. The time saved comes from unrounded request timers and excludes any external service. Each prompt ran once per mode. These results apply to two known schemas with explicit identifiers in a predictable order. They leave open how often a model would choose the correct tool from a long menu or interpret an ambiguous request.

A separate [prose comparison](../android/measurements/text.json) gave the phone at least 45 seconds of rest before **each** measured response. Both modes produced identical 192-token replies in each language.

| Passage | Original | Tree8 | Original → Tree8, seconds | Steps after first token |
|:---|---:|---:|---:|---:|
| English | **15.6 tok/s** | 8.5 tok/s | 13.30 → 23.59 | 191 → 76 |
| Russian | **14.2 tok/s** | 7.2 tok/s | 14.83 → 27.86 | 191 → 78 |

In prose, DFlash2 proposes possible continuations. The target checks an eight-position tree. The step count fell, but the combined cost of drafting and verification outweighed the reduction in steps. Separating the two costs would require additional profiling. **On this CPU, use Original for prose and reserve Wide80 for supported tool formats.**

## What happens between requests?

![Samsung SKIN sensor. Four isolated commands end at 36.4 °C. A heavier paired run ends with a thermal stop at 42.1 °C.](../android/measurements/temperature.svg)

**Right panel, paired benchmark.** The phone ran Original and Wide80 back to back for each batch, with cooling between pairs. During the English prose pair Android reported severe thermal pressure. Volna stopped at a sampled surface reading of 42.1 °C and discarded the unfinished pair. The prose figures above come from the separate test with longer rests.

**Left panel, four isolated commands.** We kept the models loaded, issued one request at a time and waited 30 seconds after each response. Each command took **2.18–2.43 seconds**. From the first sample during a command until the final pause ended, the Android SKIN reading fell from 37.5 to 36.4 °C. The system reported light thermal pressure throughout. Only Wide80 ran in this test, so there is no baseline comparison.

The phone stayed on USB power with the display on and was cooling down from the heavier test. The two panels have different starting conditions, time scales and sampling intervals. The SKIN sensor reports surface temperature. Measurements of battery life, processor temperature and sustained background activity would need separate tests.

A [second intermittent run](../benchmarks/platforms/MOBILE_CONTROL.md) started on a cooler phone. Its four requests averaged 1.71 seconds. The phone finished without internet access and the Mac relayed its queued summary over USB. Neither run measures the time to execute an external action.

## Reproduce the comparison

1. Follow the [Android build guide](../android/README.md). Use the optional dot product and repacking build only on compatible devices. Record which build you used.
2. Run the paired benchmark. Keep the tool batches, the separate prose run and the four-command test in distinct reports. Leave the heat guard enabled. Current builds include a rest before each measured passage when thermal waiting is on.
3. Check the [archived timings and temperature samples](../android/measurements/README.md) from the repository root with `python3 -B android/measurements/verify.py`. Compare the English and Russian device summaries with `python3 -B benchmarks/platforms/verify.py`.
