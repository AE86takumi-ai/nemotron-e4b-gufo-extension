# Nemotron 3.5 Bolt E4B

Dense `gemma4` E4B text model on gfx1151: 42 layers, 7 full-attention and 35
sliding-window (512) layers, 18 KV-shared tail layers, per-layer embeddings on
every layer and a final logit softcap of 30. Supported artifact:
`unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`, **UD-Q4_K_XL**.

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

## Load and run

```sh
hf download unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF \
  NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --local-dir models/nemotron-e4b
./build/release/gufo prompt \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  -p "Explain how a CPU cache works."
./build/release/gufo serve llm \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
```

The file is served by the shared `gemma4` engine: per-layer embeddings and
KV-shared tail layers run beside the existing 31B/26B-A4B layers. Text
generation and batched decode are supported; vision, the
`gemma4-assistant` MTP drafter and cross-request prefix reuse are not. Each
session keeps its own KV state, and sliding layers use the shared ring.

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
matches four serial runs. Thinking-off first-token distributions match
llama.cpp on 5/5 prompts. See [quality](QUALITY.md).

The module lives in [`e4b/`](../../../e4b/README.md). The shared engine is
based on
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
and Gufo's `feat/gemma4-support` branch, under the MIT license
([LICENSES/gufo.txt](../../../LICENSES/gufo.txt)); see [NOTICE](../../../NOTICE).
