## LFM3 · Linux x86-64 CPU

Intel(R) Xeon(R) Gold 5412U · 16 threads

| Group | Mode | Passes | Matches Original | Decode (tok/s) | Mean total (ms) |
|---|---|---:|---:|---:|---:|
| Text | Original | 2032 | 16/16 | 107.80 | 1286.4 |
| Text | Tree 8 + VNNI + HEAD4 + shortlist | 908 | 16/16 | 90.63 | 1501.5 |
| Code | Original | 2032 | 16/16 | 108.05 | 1292.3 |
| Code | Tree 8 + VNNI + HEAD4 + shortlist | 588 | 16/16 | 132.26 | 1064.4 |
| Tool calls | Original | 2404 | 16/16 | 104.75 | 1775.0 |
| Tool calls | Wide80 | 36 | 16/16 | 357.65 | 674.8 |
| Familiar tool calls | Original | 1216 | 8/8 | 104.69 | 1812.9 |
| Familiar tool calls | Wide80 | 16 | 8/8 | 350.28 | 680.5 |

Decode excludes the first token. Mean total includes prefill. Wide80 uses one accelerated worker configuration in this run. These timings reflect the worker settings. No draft proposals were used for tool calls.
