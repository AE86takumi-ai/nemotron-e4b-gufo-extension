# Nemotron 3.5 Bolt E4B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, performance profile, patched
ROCm 10.2 runtime, 2026-12-07. Gufo `9050789a` with the shared Gemma 4
extension versus llama.cpp `aa16847d` (build 966), both on
Unsloth `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` at revision
`b738967d6da3441a7d1c71fcec15e49e32e16ecd`. The extension is pinned to Gufo
v0.41.0; these numbers were measured on `9050789a`.

## Native kernel control

`gufo bench` versus `llama-bench -ngl 99 -fa on -ub 256 -b 2048`, three
repetitions. Positive gain favors Gufo.

| Workload | Gufo (tok/s) | llama.cpp (tok/s) | Gain |
| --- | ---: | ---: | ---: |
| pp2048 | 5854.24 ± 85.09 | 3575.41 ± 7.33 | +63.7% |
| pp12000 | 3403.47 ± 29.37 | 3133.57 ± 0.54 | +8.6% |
| tg128 | 52.19 ± 0.47 | 52.14 ± 0.02 | +0.1% |

## HTTP serving, one request

Both servers use greedy sampling, thinking off and fresh prompt evaluation.
Prompts are 2,022 and 11,920 tokens for both engines; each request generates
128 tokens. The table gives the mean and sample standard deviation of three
repetitions from each server's `timings` block.

| Depth | Gufo prefill (tok/s) | llama.cpp prefill (tok/s) | Gain | Gufo decode (tok/s) | llama.cpp decode (tok/s) | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 5207.9 ± 17.2 | 3220.0 ± 182.7 | +61.7% | 50.31 ± 0.03 | 50.00 ± 0.01 | +0.6% |
| 12K | 4649.3 ± 9.4 | 3106.5 ± 30.5 | +49.7% | 47.99 ± 0.01 | 45.24 ± 0.03 | +6.1% |

End-to-end wall time for one request is 2.94 s versus 3.20 s at 2K and 5.24 s
versus 6.69 s at 12K. Both servers are configured for four sessions in this test.

## HTTP serving, four concurrent requests

Four distinct 2,022- or 11,920-token prompts start together. Gufo batches the
decode rows in a segmented forward and prefills in 512-token passes at both
widths to preserve token parity. The Gufo serial control sends the same four
requests one after another with one session. llama.cpp uses four slots and
continuous batching. Output is the four requests' generated tokens divided
by the time from the first request starting to the last one ending.

| Depth | Gufo C4 wall (s) | Gufo serial wall (s) | llama.cpp C4 wall (s) | Gufo C4 output (tok/s) | Gufo serial output (tok/s) | llama.cpp C4 output (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 5.10 | 11.74 | 5.86 | 100.44 | 43.61 | 87.44 |
| 12K | 14.33 | 20.94 | 19.84 | 35.72 | 24.46 | 25.81 |

Aggregate output is up 130.3% and 46.1% versus Gufo serial, and 14.9% and 38.4%
versus llama.cpp at 2K and 12K. All 24 matched Gufo C4 and serial completions
agree. The corpus is the one in `tools/e4b_http_check.py`. Gufo uses
`-c 16384 -j 4 --think off` (or `-j 1` for the serial control). llama-server
uses `-c 65536 -np 4 -ngl 99 -fa on -ub 256 -b 2048 --cache-ram 0 --cache-reuse 0 --no-warmup`.

## Where the prefill time goes

The pass is projection-bound: Q5_K MMQ, Q6_K and Q8_0 GEMMs dominate, followed
by WMMA attention, norms/rope/activations and the BF16 PLE projection. A pass
that asks for only the last row's logits runs the 18 shared-tail layers only
for that row.
