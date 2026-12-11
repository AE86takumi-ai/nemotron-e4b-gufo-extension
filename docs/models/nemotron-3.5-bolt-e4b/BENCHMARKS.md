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

## DFlash speculative decoding (2026-12-10)

Gufo `b40a209` (the 0.4.1 development tree), binary SHA-256 prefix
`82392f9b11ce342e`, same model and Unsloth `dflash-Q8_0.gguf` drafter as above.
ACPI `performance`, GPU idle (0%, 8.5 W, 40°C) before the runs; the benchmark
was the only GPU work. HTTP, greedy, thinking off, `--prompt-lookup off`,
fresh prompts. C1 uses one session and three repetitions; C4 uses four
sessions and two repetitions. C4 aggregate output is four times the requested
128 tokens divided by the first-to-last wall time. No llama.cpp E4B DFlash
reference was qualified; this compares Gufo AR with Gufo DFlash.

### One request

| Workload | Prompt tokens | AR prefill (tok/s) | DFlash prefill (tok/s) | Gain | AR decode (tok/s) | DFlash decode (tok/s) | Gain | DFlash acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose 2K | 2,022 | 5,246.5 | 4,324.5 | -17.6% | 50.26 | 34.60 | -31.2% | 17.1% (207/1,209) |
| Prose 12K | 11,920 | 4,656.7 | 3,930.8 | -15.6% | 47.90 | 31.07 | -35.1% | 15.2% (194/1,279) |
| Repetition 2K | 1,585 | 4,924.9 | 4,111.0 | -16.5% | 50.32 | 172.99 | +243.8% | 99.1% (333/336) |
| Repetition 12K | 9,261 | 4,781.7 | 4,007.6 | -16.2% | 48.90 | 168.57 | +244.7% | 99.1% (333/336) |

DFlash is a repetitive-copy optimization at C1: 99.1% acceptance makes decode
about 3.4x faster, while the target-feature capture and context injection add
about 16% to prefill. Generic prose accepts only 15-17%, so the draft and
verification overhead makes it 31-35% slower than AR. The AR column is the
same build without speculation; the earlier 2026-12-07 table remains the
llama.cpp comparison.

### Four concurrent requests

| Workload | Prompt tokens | AR C4 aggregate (tok/s) | DFlash C4 aggregate (tok/s) | Gain | AR per-request decode (tok/s) | DFlash per-request decode (tok/s) | Gain | DFlash acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose 2K | 2,022 | 100.42 | 29.11 | -71.0% | 36.75 | 32.69 | -11.1% | 15.4% (521/3,377) |
| Prose 12K | 11,920 | 35.81 | 18.27 | -49.0% | 32.25 | 32.27 | +0.0% | 16.3% (537/3,301) |
| Repetition 2K | 1,585 | 105.87 | 113.60 | +7.3% | 36.79 | 172.84 | +369.8% | 99.1% (888/896) |
| Repetition 12K | 9,261 | 44.18 | 41.74 | -5.5% | 34.00 | 168.85 | +396.7% | 99.1% (888/896) |

The AR C4 path uses `batched-w2`/`batched-w3`/`batched-w4`; DFlash uses the
serial `serial-fallback` plan, so its four sessions do not share a decode
forward. The per-request decode column is the single-stream rate from each
response's `predicted_ms`; the aggregate includes prefill and serialization.
DFlash therefore only edges out AR on the 2K copy workload (+7.3%) and is
slightly slower at 12K copy (-5.5%); prose is 49-71% slower. A batched DFlash
block path is not implemented.

Reproduce with:

```sh
python3 tools/e4b_dflash_bench.py --gufo "$GUFO" \
  --model "$GUFO_GEMMA4_GGUF" --dflash "$GUFO_GEMMA4_DFLASH"
python3 tools/e4b_dflash_c4_bench.py --gufo "$GUFO" \
  --model "$GUFO_GEMMA4_GGUF" --dflash "$GUFO_GEMMA4_DFLASH"
```

## Where the prefill time goes

The pass is projection-bound: Q5_K MMQ, Q6_K and Q8_0 GEMMs dominate, followed
by WMMA attention, norms/rope/activations and the BF16 PLE projection. A pass
that asks for only the last row's logits runs the 18 shared-tail layers only
for that row.
