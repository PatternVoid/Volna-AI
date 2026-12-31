> **Historical run.** This experiment predates the [v1.0.1 CPU retest](README.md). It used a separate three-worker schedule.

## LFM3 · Linux x86-64 CPU

Intel(R) Xeon(R) Gold 5412U · 16 threads

| Group | Mode | Passes | Matches Original | Decode (tok/s) | Mean total (ms) |
|---|---|---:|---:|---:|---:|
| Text | Original | 2032 | 16/16 | 106.81 | 1299.3 |
| Text | Tree 8 + VNNI + HEAD4 + shortlist | 908 | 16/16 | 89.48 | 1519.2 |
| Text | Linear 4 + VNNI + HEAD4 + shortlist | 1136 | 16/16 | 98.16 | 1404.9 |
| Code | Original | 2032 | 16/16 | 107.41 | 1300.1 |
| Code | Tree 8 + VNNI + HEAD4 + shortlist | 588 | 16/16 | 129.09 | 1093.3 |
| Code | Linear 4 + VNNI + HEAD4 + shortlist | 856 | 16/16 | 118.44 | 1196.4 |
| Tool calls | Original | 2404 | 16/16 | 103.65 | 1796.2 |
| Tool calls | Wide80 | 72 | 32/32 | 357.72 | 720.3 |
| Familiar tool calls | Original | 1216 | 8/8 | 102.07 | 1846.5 |
| Familiar tool calls | Wide80 | 32 | 16/16 | 359.49 | 723.2 |

Decode excludes the first token. Mean total includes prefill. Wide80 pools tool runs across worker configurations. These timings reflect the worker settings. No draft proposals were used for tool calls.
