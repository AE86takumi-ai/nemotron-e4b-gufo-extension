# Nemotron 3.5 Bolt E4B quality

## Retained

- The shared Gemma 4 tokenizer is byte-exact against llama.cpp on the Unsloth
  UD-Q4_K_XL vocabulary: 25 text cases, 238 ids
  (`nemotron-e4b.e4b_tokenizer_goldens`).
- The chat prompt encoder reproduces the pinned
  `tokenizer.chat_template` SHA-256 recorded in `e4b/chat_template.hpp`: 20
  reference renders covering thinking on/off, tool declarations and calls,
  response resolution and assistant continuation
  (`nemotron-e4b.e4b_chat_template`).
- The reference tensor map accepts the pinned artifact and rejects other
  `gemma4` shapes (`nemotron-e4b.e4b_weights`, `nemotron-e4b.e4b_artifact`).
- The shared executor matches the scalar CPU oracle on the same 20-token
  history: logit cosine 1.00000 and 5/5 top-5 overlap, with the sliding KV
  ring, PLE branch and shared-tail pruning active
  (`nemotron-e4b.shared_e4b_forward`).
- The serving batch primitive matches serial greedy tokens before and after a
  sliding-ring wrap, as lanes finish, and after a snapshot round-trip
  (`nemotron-e4b.batched_decode`).
- The E4B vision encoder matches the scalar reference stage by stage with the
  768-hidden E4B tower (`nemotron-e4b.vision_encoder`).
- Image sessions distinguish two fixture images and keep their spans through
  snapshots and prefill chunk boundaries (`nemotron-e4b.vision_session`).
- Greedy prompt lookup keeps the exact serial token sequence: on a repeated
  passage the on/off HTTP runs match token for token, and the on run proposed
  and accepted 52 copies (`tools/e4b_prompt_lookup_check.py`).
- The E4B DFlash drafter binds only the `dflash` layout (five target taps,
  no selector or convolution) and its first block matches the target's greedy
  rows: the chat-prompt test accepts 7/7 proposals
  (`nemotron-e4b.dflash_forward`). The on/off HTTP check matches 64 greedy
  tokens token for token with 56/56 proposals accepted
  (`tools/e4b_dflash_check.py`). The 0.4.1 serial-plan fix makes concurrent
  greedy requests use the drafter; C1/C4 measurements are in
  [BENCHMARKS.md](BENCHMARKS.md).
- Root attention, kernel and projection operator tests pass after the
  shared quant-row and tensor-map changes.
- Thinking-off first-token HTTP distributions match llama-server `8b8662c3`
  on 5/5 chat prompts: identical top-1, 5/5 top-5 overlap, and top-two margins
  within 0.28 nats.
- Teacher-forced logits against llama.cpp `aa16847d` agree on top-1 at all
  16 matched positions per depth (2,022 and 11,920 prompt tokens). Mean and
  maximum full-vocabulary KL (llama.cpp‖Gufo) are 0.00075/0.00347 nats at 2K
  and 0.00213/0.01209 nats at 12K. Both engines see the same prompt and
  continuation IDs; this comparison does not assume identical free-running
  text across engines.

The text quality control uses `/v1/chat/completions` with thinking off. A bare
`/v1/completions` prompt does not carry the chat template's BOS and is not a
quality control. Image quality is covered by the encoder and image-session
tests, not by a first-token comparison.

To check full HTTP token parity at both depths on the pinned artifact:

```sh
for depth in 2k 12k; do
  python3 tools/e4b_http_check.py --gufo "$GUFO" --model "$GUFO_GEMMA4_GGUF" \
    --depth "$depth"
done
```

This compares token pieces and their bytes against serial requests and
requires the server to report a physical batch width of four.

The DFlash check starts the same server twice and compares the greedy token
sequences, then requires the DFlash run to propose tokens:

```sh
python3 tools/e4b_dflash_check.py --gufo "$GUFO" \
  --model "$GUFO_GEMMA4_GGUF" --dflash "$GUFO_GEMMA4_DFLASH"
```
