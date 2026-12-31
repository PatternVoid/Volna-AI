## LFM3-1.7B · Linux x86-64 CPU · Stock weights

Intel(R) Xeon(R) Gold 5412U · 16 threads

| Group | Mode | Passes | Matches Original | Decode (tok/s) | Mean total (ms) |
|---|---|---:|---:|---:|---:|
| Text | Original | 2032 | 16/16 | 106.24 | 1307.1 |
| Text | Tree 8 + VNNI + HEAD4 + shortlist | 908 | 16/16 | 88.56 | 1531.0 |
| Code | Original | 2032 | 16/16 | 105.74 | 1326.2 |
| Code | Tree 8 + VNNI + HEAD4 + shortlist | 588 | 16/16 | 130.74 | 1078.7 |
| Tool calls | Original | 2404 | 16/16 | 104.17 | 1787.6 |
| Tool calls | Wide80 | 36 | 16/16 | 357.23 | 678.6 |
| Familiar tool calls | Original | 1216 | 8/8 | 100.82 | 1865.2 |
| Familiar tool calls | Wide80 | 16 | 8/8 | 350.64 | 677.7 |

Decode excludes the first token. Mean total includes prefill. Wide80 uses one accelerated worker configuration in this run. These timings reflect the worker settings. No draft proposals were used for tool calls.
