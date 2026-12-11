# DFlash for Nemotron 3.5 Bolt E4B

Status: implemented in the 0.4.x extension. Greedy serving and `gufo prompt`
use the E4B DFlash drafter; the target verifies every proposal, so the output
stays the target's greedy sequence. Concurrent greedy requests use the serial
DFlash plan; the 0.4.1 fix made that path use the drafter instead of falling
back to autoregressive decode.

## Artifact

NVIDIA publishes `NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` and Unsloth ships
`dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (381 MiB). Its GGUF says
`general.architecture=dflash`, 5 layers and 2560 hidden values. It has no
token embedding or output head: `fc.weight` is `[12800, 2560]` (five target
features fused), followed by `enc.output_norm` and `output_norm`, and each
`blk.N` has attention (32 query heads, 8 KV heads, head size 128), q/k norms
and a 5120-wide FFN. `dflash.target_layers` is `[6, 12, 18, 24, 36]`, the
one-based layer inputs whose outputs are the five global layers
`[5, 11, 17, 23, 35]`.

## Usage

```sh
./build/release/gufo serve llm \
  -m models/nemotron-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --speculative dflash2 \
  --dflash-model models/nemotron-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
```

The provider advertises `dflash2` with seven draft tokens (the drafter's block
size is eight). DFlash runs when the sampler can use the unmodified argmax
(temperature zero, no penalties), the session has no images and its draft
context is primed. Otherwise the request keeps the normal path or greedy
prompt lookup.

## How it works

1. The target executor taps the residual after layers 5, 11, 17, 23 and 35
   and copies the rows into a device feature buffer in `fc` order.
2. The drafter fuses the five features through `fc` and `enc.output_norm`,
   then projects K/V per layer into a 1024-position context ring. The block
   that predicts the next tokens is kept in a separate linear K/V buffer, so
   it never overwrites a live context row.
3. A draft block is `[anchor, <mask> x 7]` at the anchor's position; its seven
   mask rows propose the next tokens. Attention is non-causal within the block
   and over the context ring, with standard RoPE (theta 1e6, head width 128)
   and per-head q/k RMS norms.
4. The target evaluates `[anchor, proposals...]` and accepts the leading rows
   whose greedy choice matches the proposal. A partial acceptance rewinds the
   target and the draft context to the accepted prefix, then re-evaluates the
   last accepted token. The next step samples the correction token.
5. The draft context is primed from the target's own prefill features; the
   prompt's last row is its anchor feature, which the next block reads as
   context. Images disable DFlash because the drafter is text-only.

The E4B `dflash` layout is simpler than Qwen's DFlash2: it has no convolution
or selector tensors. The extension therefore binds and runs it directly rather
than reusing the Qwen DFlash2 backend. The target head is the tied E4B token
embedding, and the target's final logit softcap is applied to the draft logits.

## Constraints

- Greedy only. Sampled decoding keeps the normal path; lossless sampled
  proposals are not implemented.
- One session drafts at a time. Concurrent greedy requests use the serial
  DFlash plan; the autoregressive path batches up to eight sessions. A batched
  DFlash block path is not implemented, so C4 DFlash does not share a decode
  forward.
- The draft context is not part of the session snapshot. A restored session
  starts without it and needs a full prefill before DFlash can prime again;
  prefix reuse still works, it just decodes without DFlash for that request.
- Prompt lookup remains available and is the fallback when DFlash cannot run.

## Measured behavior

On an idle gfx1151 host (2026-12-10, Gufo `b40a209`), C1 copy decode is
+243.8% at 2K and +244.7% at 12K with 99.1% acceptance; C1 prose decode is
-31.2% and -35.1% with 15-17% acceptance, and prefill is about 16% slower in
every DFlash row. At C4 the AR path batches four sessions while DFlash uses
the serial plan: the aggregate is +7.3% on 2K copy, -5.5% on 12K copy and
49-71% slower on prose. The full tables, prompts and provenance are in
[BENCHMARKS.md](BENCHMARKS.md).

## Tests

- `nemotron-e4b.dflash_weights` binds the drafter metadata and tensor map and
  rejects causal, truncated or DFlash2-shaped files.
- `nemotron-e4b.dflash_forward` renders the E4B chat prompt, primes the draft
  context, drafts seven tokens and requires the target to accept all seven.
- `tools/e4b_dflash_check.py` starts the same server with and without
  `--speculative dflash2`, compares the greedy token sequences exactly, and
  requires the DFlash run to propose tokens.

No performance number is recorded here. Measure on an idle host; a busy GPU
(including ComfyUI jobs) invalidates timing comparisons.

## References

- llama.cpp's `--spec-type draft-dflash` is the external behavior reference.
- The z-lab DFlash drafter and its block-diffusion forward define the feature
  fusion, non-causal block attention and mask-token layout.
- Gufo's Qwen DFlash2 backend is the integration reference for target-feature
  capture, verification and rollback; its tensor map is not reused.
