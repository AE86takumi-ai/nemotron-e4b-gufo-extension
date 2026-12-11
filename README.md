# Nemotron 3.5 Bolt E4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) source extension for NVIDIA
Nemotron 3.5 Bolt E4B on Linux x86-64 / Strix Halo `gfx1151`:

- NVIDIA Nemotron 3.5 Bolt E4B (`UD-Q4_K_XL`; text and images)

The extension is a standalone community fork of
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
by Francesco Moca. The shared Gemma 4 engine, operator tests and serving
infrastructure are his work; this fork adds the `nemotron_e4b` identity and
the E4B qualification. The upstream repository is credited under the MIT
license; see [NOTICE](NOTICE).

Maintainer: [@AE86takumi-ai](https://github.com/AE86takumi-ai).

Report bugs and regressions in the
[issues of this repository](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension/issues),
with the GGUF file name when a model does not load.

## Features

- `gufo serve llm`: text generation, streaming, native tool calls, reasoning
  controls and batched sessions.
- `gufo prompt` and `gufo bench` through the extension's drivers.
- Batched decode shares one segmented forward across 2–8 sessions; each
  session keeps its own positions, KV state and sampler.
- Greedy serial serving uses prompt-lookup copies by default; `--prompt-lookup
  off` disables them. Batched requests keep the one-token-per-session path.
- The E4B path uses per-layer embeddings, KV-shared tail layers and a pruned
  shared tail for single-logit prefill passes.

E4B runs text and images: pass the matching `mmproj-BF16.gguf` (F16 and Q8_0
also work) with `--mmproj`, or place it beside the target. `--image-tokens`
selects 70–1120 soft tokens. Speculative decoding, prompt lookup and
cross-request prefix reuse are not implemented; the model's companion is a
DFlash drafter, not MTP.

## Build with Gufo

The extension needs extension API 0.3.20 or later. `flake.lock` pins Gufo
v0.41.0 (`06aea4c2`), the revision it was built and tested with.

As a module, install the repository at a pinned tag:

```sh
gufo extension install \
  https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension@v0.4.0 --yes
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
`flake.lock` with this extension.

## Validation

On Gufo v0.41.0, ROCm 10.2, the module installs and serves:

```sh
gufo prompt -m NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  -p "The capital of France is" --max-tokens 8 --temperature 0 --think off
# The capital of France is **Paris**.
```

With the sidecar, image prompts use the same path:

```sh
gufo prompt -m NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --mmproj mmproj-BF16.gguf --image picture.png \
  -p "Which colour fills the image? Answer with one word." \
  --max-tokens 8 --temperature 0 --think off
```

The focused suite passes 15/15 (13 text + 2 vision) on the same build: the
shared E4B forward against the scalar CPU oracle (logit cosine 1.00000 on a
20-token history), the tokenizer and Nemotron template goldens, the E4B
tensor map and artifact contract, batched-decode parity across a sliding-ring
wrap and snapshot restore, the shared GPU operator tests, and the E4B vision
encoder and image-session tests.

Native kernel and HTTP controls against llama.cpp `aa16847d` are in the
[E4B benchmarks](docs/models/nemotron-3.5-bolt-e4b/BENCHMARKS.md); the
teacher-forced logit comparison and provenance are in
[quality](docs/models/nemotron-3.5-bolt-e4b/QUALITY.md). The benchmark numbers
were measured on Gufo `9050789a`; the extension is pinned to v0.41.0.

## Known limits

- Vision needs the matching `mmproj-BF16.gguf` (F16 and Q8_0 also work); it is
  not loaded automatically unless the sidecar is beside the target.
- No MTP: there is no E4B `gemma4-assistant` drafter. NVIDIA publishes a DFlash
  drafter for E4B; the extension does not implement that speculative path.
- Prompt lookup is serial greedy only; batched requests do not use it.
- No cross-request prefix reuse for E4B.
- The extension advertises only `nemotron-3.5-bolt-e4b`; the 31B, 31B QAT and
  26B-A4B model cards, options and model-backed tests are not part of this
  release.
- The Python tools in `tools/` are untested here.

## Releases

Each release is tagged `vX.Y.Z` with its notes from
[CHANGELOG.md](CHANGELOG.md) on the
[releases page](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension/releases).
Its `flake.lock` pins the Gufo revision it was validated with, so a flake can
pin a release:

```nix
inputs.nemotron_e4b.url = "github:AE86takumi-ai/nemotron-e4b-gufo-extension/v0.4.0";
# packages: nemotron_e4b.packages.x86_64-linux.default
```

Leave out `inputs.nemotron_e4b.inputs.gufo.follows`: overriding Gufo builds a
pair the release was not checked with.

A release is one `chore(nemotron-e4b): release X.Y.Z` commit on `main` that
sets `version` in `extension.json` and moves `Unreleased` in the changelog to
`## X.Y.Z (YYYY-MM-DD)`, naming the Gufo pin and the extension API it needs.
After it merges, `git tag -a vX.Y.Z -m X.Y.Z <commit> && git push origin
vX.Y.Z` publishes it: `.github/workflows/release.yml` checks the tag against
`extension.json` and posts the changelog section. Raise the minor version when
the Gufo pin or the extension API requirement changes, and the patch version
for fixes on the same pin.

## Tests

Test executables link Gufo's public implementation targets
(`gufo_ext_core`, `gufo_ext_cache`, `gufo_ext_hip`). The E4B text checks read
`GUFO_GEMMA4_GGUF`; the vision checks read `GUFO_GEMMA4_MODEL` and
`GUFO_GEMMA4_MMPROJ`; the prompt-lookup HTTP check is
`tools/e4b_prompt_lookup_check.py`. Tests skip without their model; host tests
need none.

## License

The extension source is MIT licensed ([LICENSE](LICENSE)). The upstream Gemma 4
extension
([franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension))
is MIT licensed and credited in [NOTICE](NOTICE). Code copied from Gufo
(`hip/ggml/`, `hip/half_gemm.*`, `mtp_sampling.hpp`, `prompt_lookup.hpp`,
`vision/resize.*`, `DraftVocab` in `draft_vocab.hpp`, and the `e4b/` renderer
and reference code) keeps Gufo's MIT license
([LICENSES/gufo.txt](LICENSES/gufo.txt)). Model weights are downloaded
separately under their own license.
