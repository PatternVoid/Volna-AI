## LFM3-1.7B · Linux x86-64 CPU · Heretic weights

Intel(R) Xeon(R) Gold 5412U · 16 threads

| Group | Mode | Passes | Matches Original | Decode (tok/s) | Mean total (ms) |
|---|---|---:|---:|---:|---:|
| Text | Original | 2032 | 16/16 | 98.39 | 1404.1 |
| Text | Tree 8 + VNNI + HEAD4 + shortlist | 896 | 16/16 | 89.74 | 1516.1 |
| Code | Original | 2032 | 16/16 | 100.22 | 1387.6 |
| Code | Tree 8 + VNNI + HEAD4 + shortlist | 568 | 16/16 | 137.10 | 1028.8 |
| Tool calls | Original | 2404 | 16/16 | 98.73 | 1862.8 |
| Tool calls | Wide80 | 36 | 16/16 | 349.91 | 690.0 |
| Familiar tool calls | Original | 1216 | 8/8 | 95.74 | 1932.5 |
| Familiar tool calls | Wide80 | 16 | 8/8 | 365.37 | 644.2 |

Decode excludes the first token. Mean total includes prefill. Wide80 uses one accelerated worker configuration in this run. These timings reflect the worker settings. No draft proposals were used for tool calls.
