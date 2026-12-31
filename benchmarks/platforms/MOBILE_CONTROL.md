# Follow-up measurements on two phones

[Device comparison](README.md) · [iPhone reference](../iphone/README.md) · [Samsung reference](../../android/measurements/README.md) · [Sanitized measurements](mobile-control.json)

These two runs checked inference and delivery of benchmark summaries. They used different workloads. The main comparison retains its original measurements. Both phones generated requests locally without executing the proposed calls.

## iPhone 15 Pro · four batches

On the A17 Pro GPU, Wide80 prepared each batch in **815–925 ms**. Original and Wide80 used the same stock LFM3-1.7B weights. All **580 output tokens** matched across four pairs and all **18 calls** passed the argument check. iOS reported nominal thermal conditions at the beginning and end of each measured response.

| Task | Language | Calls | Original → Wide80, tok/s | Decode | Request ms | Full request |
|:---|:---|---:|---:|---:|---:|---:|
| Truck arrival | RU | 5 | 36.5 → 297.2 | 8.14× | 4502 → 925 | 4.87× |
| Truck arrival | EN | 5 | 36.3 → 296.1 | 8.16× | 4468 → 859 | 5.20× |
| Inventory | RU | 4 | 36.1 → 320.3 | 8.87× | 4273 → 866 | 4.94× |
| Inventory | EN | 4 | 36.5 → 315.0 | 8.62× | 4184 → 815 | 5.13× |

Rates exclude the first token. Request time includes processing the prompt and generating the complete batch. Ratios use the durations before display rounding. This run covered tools only. The earlier six-pair run included prose and recorded a higher thermal state. The change in timing cannot be attributed to temperature or to a software improvement from these two runs alone.

## Samsung SM-G986B · four individual commands

The Exynos 990 CPU used four threads. Wide80 took **1.71 seconds per command** on average. The app kept the models loaded through a 30-second pause after each response. All four commands passed their argument checks. Only the optimized path ran, so this test supplies no speedup ratio.

| Task | Language | Tokens | Request ms |
|:---|:---|---:|---:|
| Truck arrival | RU | 30 | 1658 |
| Inventory | EN | 35 | 1747 |
| Inventory | RU | 35 | 1843 |
| Truck arrival | EN | 30 | 1598 |

Across 61 samples, the Android SKIN sensor ranged from 34.4–35.6 °C and the battery sensor from 34.3–34.7 °C. Android reported nominal thermal status throughout. USB power was connected. The samples include startup and pauses. This short test does not establish sustained throughput or battery life.

## Delivery check

The iPhone sent its summary directly over HTTPS. The Samsung had no internet connection, so the connected Mac relayed its summary over USB and the phone confirmed the receipt. The server accepted both summaries and both Telegram notifications were confirmed. Delivery happened outside the request timers.

The [checker](mobile_control.py) recalculates both tables from durations in microseconds. Run `python3 -B benchmarks/platforms/mobile_control.py` from the repository root. With the original local files, append `--compare IPHONE_JSON SAMSUNG_JSON SENSORS_CSV` to check the sanitized projection. Endpoint receipts and notification content are outside the dataset.
