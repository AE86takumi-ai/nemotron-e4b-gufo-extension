# Nemotron 3.5 Bolt E4B

Dense `gemma4` E4B text model on gfx1151: 42 layers, 7 full-attention and 35
sliding-window (512) layers, 18 KV-shared tail layers, per-layer embeddings on
every layer and a final logit softcap of 30. Supported artifact:
`unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`, **UD-Q4_K_XL**.

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

## Load and run

```sh
hf download unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF \
  NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf mmproj-BF16.gguf \
  --local-dir models/nemotron-e4b
./build/release/gufo prompt \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  -p "Explain how a CPU cache works."
./build/release/gufo prompt \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --mmproj models/nemotron-e4b/mmproj-BF16.gguf --image picture.png \
  -p "Which colour fills the image? Answer with one word."
./build/release/gufo serve llm \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --mmproj models/nemotron-e4b/mmproj-BF16.gguf
```

The file is served by the shared `gemma4` engine: per-layer embeddings and
KV-shared tail layers run in the E4B-only executor. Text and images are
supported; image prompts need the matching `mmproj-BF16.gguf` (F16 and Q8_0
also work). Greedy prompt lookup and DFlash speculative decoding are supported;
cross-request prefix reuse is not. Each session keeps its own KV state, and
sliding layers use the shared ring.

Greedy DFlash uses the optional 381 MiB
`dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` drafter:

```sh
./build/release/gufo serve llm \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --speculative dflash2 \
  --dflash-model models/nemotron-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
```

DFlash is greedy-only and text-only; the target verifies every proposal. On a
copy workload C1 decode is about 3.4x faster with 99.1% acceptance, while
generic prose is slower. Concurrent requests use the serial DFlash plan, so C4
is only +7.3% on 2K copy and -5.5% on 12K copy; the autoregressive path batches
four sessions. See [DFLASH.md](DFLASH.md) and [benchmarks](BENCHMARKS.md) for
the block layout, constraints and numbers.

## What the model does

The 24 layers that own K/V run for every prompt row. The last 18 layers have no
cache of their own and cannot influence later rows. When a prefill pass needs
only the final row's logits, the executor runs only that row through the last
18 layers. Every layer adds a token-specific 256-value slice of the per-layer
embedding table, projected back to the residual before the layer output scale.

## Performance

On AMD Strix Halo `gfx1151`, single-request HTTP prefill is 61.7% and 49.7%
ahead of llama.cpp at 2K and 12K; decode is 0.6% and 6.1% ahead. With four
concurrent requests, Gufo produces 14.9% and 38.4% more output tokens per
second than llama.cpp and 130.3% and 46.1% more than Gufo serial.
See [benchmarks](BENCHMARKS.md) for the workload and native controls.

## Tests

Host goldens cover the tokenizer (238 ids), chat template (20 renders) and
tensor map. The shared executor matches the scalar CPU oracle with logit
cosine 1.00000 on a 20-token history, and batched decode over four sessions
matches four serial runs. The E4B vision encoder matches its scalar reference
stage by stage, and image sessions keep their spans through snapshots and
prefill chunk boundaries. Thinking-off first-token distributions match
llama.cpp on 5/5 prompts. The E4B DFlash drafter binds only the `dflash`
layout and its first block matches the target's greedy rows
(`nemotron-e4b.dflash_forward`); `tools/e4b_dflash_check.py` compares serving
with and without DFlash token for token. See [quality](QUALITY.md).

The module lives in [`e4b/`](../../../e4b/README.md). The shared engine is
based on
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
and Gufo's `feat/gemma4-support` branch, under the MIT license
([LICENSES/gufo.txt](../../../LICENSES/gufo.txt)); see [NOTICE](../../../NOTICE).
