# Nemotron 3.5 Bolt E4B and Gemma 4 for Gufo

A [Gufo](https://github.com/gufo-org/gufo) source extension for NVIDIA
Nemotron 3.5 Bolt E4B and Google's Gemma 4 on Linux x86-64 / Strix Halo
`gfx1151`:

- NVIDIA Nemotron 3.5 Bolt E4B (`UD-Q4_K_XL`; text only)
- Gemma 4 31B (Unsloth `UD-Q4_K_XL`, `UD-Q8_K_XL`)
- Gemma 4 31B QAT (Q4_0)
- Gemma 4 26B-A4B mixture of experts (`UD-Q4_K_XL`, `UD-Q6_K_XL`, `UD-Q8_K_XL`)

with `gemma4-assistant` MTP drafting, prompt lookup, the BF16 vision sidecar,
batched sessions, native tool calls and the shared serving cache. E4B runs
text autoregressive decoding; vision, MTP and cross-request prefix reuse are
not supported for it.

Maintainer: [@AE86takumi-ai](https://github.com/AE86takumi-ai).

This is a standalone community fork of
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
by Francesco Moca. The Gemma 4 engine, 31B/26B support, tests and benchmarks
are his work; this fork adds the `nemotron_e4b` identity and the E4B
qualification. The upstream repository is credited under the MIT license; see
[NOTICE](NOTICE).

Report bugs and regressions in the
[issues of this repository](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension/issues),
with the GGUF file name when a model does not load.

## Features

- `gufo serve llm`: every text endpoint, reasoning (`reasoning_content`,
  `reasoning_tokens` and reasoning budgets), native tool calls (buffered and
  streamed), image input, batched sessions, and RAM and disk prompt caching.
- `gufo prompt` and `gufo bench` through the extension's drivers.
- Provider options: `--image-tokens`, `--draft-calibration`, `--draft-trace` and
  `--prefill-weights`. MTP drafts up to 15 tokens with the calibrated policy;
  Gufo ignores `--draft-tokens`, `--min-draft-tokens` and `--draft-policy`
  since [#1124](https://github.com/gufo-org/gufo/pull/1124).

Benchmarks and quality reports are in the model cards:
[26B-A4B](docs/models/gemma-4-26b-a4b/README.md),
[31B](docs/models/gemma-4-31b/README.md),
[31B QAT](docs/models/gemma-4-31b-qat/README.md) and
[Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.md).

## Validation

Compared with the `feat/gemma` engine on November 6, 2026, over HTTP with the
cards' benchmark tool, in balanced order, on Strix Halo at the
accelerator-performance profile. Single-user greedy MTP, UD-Q4_K_XL, pp2048 and
tg128, mixed and repetitive text, depths 0 and 8,192:

| Model | Prefill | Decode |
| --- | ---: | ---: |
| 31B | -0.3% to -0.5% | -0.1% to +0.3% |
| 26B-A4B | -2.1% to +2.1%, noisy | -1.2% to +2.2% |

Sampled MTP at depth 0 against the cards: 26B-A4B prefill 4,010 (card 3,898),
decode 71.8 (card 73.8 ± 2.7); 31B prefill 565 (card 561), decode 25.5 (card
22.3). The target tests pass on 31B and 26B-A4B, the Pi coding-agent replay
passes 36 of 36 on 26B-A4B, and the tool, image, cache and long-context
functional suites pass on both, apart from `image-count` below.

Not repeated on this build: QAT, and the complete functional set.

On Gufo `f01a4570` (extension API 0.3.0, November 11, 2026), with 26B-A4B
Unsloth UD-Q4_K_M, the Q8_0 MTP drafter and the BF16 projector, ROCm 10.1:
the CPU tests, the GPU operator tests and `gemma4.target`, `continuation`,
`continuation_perturbed`, `vision_encoder` and `vision_session` pass, as do
the `sampling-defaults` and `tool-native-schemas` functional suites (MTP).
The 31B models, QAT and the remaining suites were not run on this revision.

On Gufo v0.35.0 (extension API 0.3.20, November 17, 2026), with 26B-A4B
Unsloth UD-Q4_K_XL, the MTP drafter and the BF16 projector, ROCm 10.1: all 19
`gemma4` ctest tests pass, CPU and model-backed. Of the 63 functional suites
in the `pr` tier (two sessions, 32,768 context), 61 pass; `image-detail`
(below) and `reasoning-budget` fail. The full-tier `prefill-scheduling`,
cache and metrics suites pass at a 65,536 context, apart from
`cache-pressure` (below).

E4B, on Gufo v0.41.0, ROCm 10.2: the template, tokenizer, tensor-map, artifact,
shared-forward and batched-decode tests pass. The shared executor matches the
scalar CPU oracle with logit cosine 1.00000 on a 20-token history. The
long-history logit check agrees with llama.cpp `aa16847d` on top-1 at 32/32
matched positions. The benchmark numbers below were measured on Gufo
`9050789a`; the flake pins v0.41.0. Four concurrent requests produce 14.9% and
38.4% more output per second than llama.cpp at 2K and 12K, with exact greedy
token parity against Gufo serial. The upstream engine was validated on the
v0.35.0 and v0.40.0 pins; this fork is pinned to v0.41.0. See the E4B card.

## Known limits

- The functional suites `image-detail` (it assumes Qwen's image token counts)
  and `image-count` on 26B-A4B (thinking passes that test's 256-token limit)
  fail for those test reasons.
- `reasoning-budget` assumes thinking is on by default and that the reasoning
  and answer fit in 600 tokens; Gemma defaults to thinking off and, with
  `--think on`, needs more. Budgets themselves are honored: 0, 1, 4, 16 and
  64 give exactly that many reasoning tokens, each a prefix of the uncapped
  reasoning.
- With a reasoning budget, the answer can contain a raw `<channel|>`. When
  the budget cuts the thought mid-sentence, Gemma keeps thinking in the
  answer, then closes the thought itself, and that marker reaches the user
  (6 of 48 budgeted replies on 26B-A4B, with and without MTP). The fix
  belongs in Gufo's sampler: after the forced close, never emit `<channel|>`
  or `<|channel>` again.
- With a reasoning budget, `reasoning_tokens` can report one more than the
  budget, though the model thought for exactly the budget. When Gemma writes
  its `thought` header with a double-newline token, the host counts that
  token as reasoning (3 of 6 prompts on 26B-A4B).
- `cache-pressure` fails on `pressure_ui_title`: the side request embeds a
  chat that ends in "Reply with only ALPHA", and Gemma follows it instead of
  the request's own instruction.
- E4B is text-only: it has no vision sidecar path, no MTP drafter and no
  cross-request prefix reuse. Batched decode shares one forward across 2–8
  sessions; each session keeps its own KV state.
- In-place same-slot restore and batches of 256 cache transfers on one stream
  lease (instead of 16 with a lease each) are not upstream. Gufo's shared
  transfer-stream leases (v0.35.0) share native streams between leases; they
  do not change the batch size.
- The Python tools in `tools/` are untested here. `draft_policy_bench.py` and
  `proposal_replay.py` select policies and draft counts with Gufo's draft
  flags, which Gufo now ignores.

## Build with Gufo

The extension needs extension API 0.3.20 or later. `flake.lock` pins Gufo
v0.41.0, the revision it was last built and tested with.

As a module, install the repository at a pinned commit:

```sh
gufo extension install \
  https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension@v0.3.0 --yes
```

Or compile it in:

```sh
git clone https://github.com/gufo-org/gufo
cd gufo
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/nemotron-e4b-gufo-extension
cmake --build --preset release --parallel 4
./build/release/gufo diagnose --section extensions
```

With Nix, `nix build` in this repository builds the Gufo revision pinned in
`flake.nix` with this extension. The manifest maps the `mtp` mode to
`--mtp-model`, so a server generated with Gufo's `mkGufoServe` and
`speculative = "mtp"` starts the drafter.

```sh
./build/release/gufo serve llm \
  -m gemma-4-31B-it-UD-Q4_K_XL.gguf \
  --speculative mtp --mtp-model mtp-gemma-4-31B-it-Q8_0.gguf
```

The vision sidecar `mmproj-BF16.gguf` is found beside the model, or given with
`--mmproj`.

## Releases

Each release is tagged `vX.Y.Z` with its notes from
[CHANGELOG.md](CHANGELOG.md) on the
[releases page](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension/releases).
Its `flake.lock` pins the Gufo revision it was validated with, so a flake can
pin a release, and Renovate can raise the tag:

```nix
inputs.nemotron_e4b.url = "github:AE86takumi-ai/nemotron-e4b-gufo-extension/v0.3.0";
# packages: nemotron_e4b.packages.x86_64-linux.default
```

Leave out `inputs.nemotron_e4b.inputs.gufo.follows`: overriding Gufo builds a
pair the release was not checked with.

A release is one `chore(nemotron-e4b): release X.Y.Z` commit on `main` that sets
`version` in `extension.json` and moves `Unreleased` in the changelog to
`## X.Y.Z (YYYY-MM-DD)`, naming the Gufo pin and the extension API it needs.
After it merges, `git tag -a vX.Y.Z -m X.Y.Z <commit> && git push origin
vX.Y.Z` publishes it: `.github/workflows/release.yml` checks the tag against
`extension.json` and posts the changelog section. Raise the minor version
when the Gufo pin or the extension API requirement changes, and the patch
version for fixes on the same pin.

## Tests

Test and probe executables link Gufo's public implementation targets
(`gufo_ext_core`, `gufo_ext_cache`, `gufo_ext_hip`). Model tests read
`GUFO_GEMMA4_MODEL`, `GUFO_GEMMA4_MTP_MODEL` and `GUFO_GEMMA4_MMPROJ` and are
skipped without them. The E4B tests in `e4b/tests/` and `tests/` use
`GUFO_GEMMA4_GGUF`; host tests need no model.

## License

The extension source is MIT licensed ([LICENSE](LICENSE)). The upstream
Gemma 4 extension
([franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension))
is MIT licensed and credited in [NOTICE](NOTICE). Code copied from
Gufo (`hip/ggml/`, `hip/half_gemm.*`, `mtp_sampling.hpp`, `prompt_lookup.hpp`,
`vision/resize.*`, `DraftVocab` in `draft_vocab.hpp`, and the `e4b/` renderer
and reference code) keeps Gufo's MIT license
([LICENSES/gufo.txt](LICENSES/gufo.txt)). Gemma 4 weights are downloaded
separately under their own license.
