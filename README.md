# GLM-5.3-Flash Uncensored (Abliterated), APEX-FOLD R4.0

> **Uncensored / abliterated.** This is a refusal-removed GLM-5.3-Flash: it is built from
> [`dealignai/GLM-5.3-Flash-UNCENSORED-FP8`](https://huggingface.co/dealignai/GLM-5.3-Flash-UNCENSORED-FP8/tree/d5822b068da8ddb301665b48c58718e6e18a2c3a),
> whose refusal behaviour was removed upstream, and it keeps that behaviour: the model answers without the stock
> refusal guardrails of Z.ai's original. APEX-FOLD then compresses it to run on one 32 GB GPU. We did not re-measure
> refusal rates ourselves. You are responsible for how you use its output.

**Downloads:** [R4.0 uncensored weights and model card](https://huggingface.co/Tvene88/GLM-5.3-Flash-APEX-FOLD-R40-Uncensored) ·
[R4.0 release notes](https://github.com/Tvene88/glm53-flash-apex-fold/releases/tag/r40-889) ·
[R3.9 W16 weights](https://huggingface.co/Tvene88/GLM-5.3-Flash-APEX-FOLD-R40-Uncensored/tree/r39)

> **In one line:** [QTIP](https://arxiv.org/abs/2406.11235) showed that trellis-coded low-bit weights run fast when the
> model fits in GPU memory. APEX-FOLD makes them run fast when it doesn't: the routed experts live in system RAM, stream
> over PCIe, and run on the GPU straight from their compressed code.

APEX-FOLD is a compression and execution method for running a mixture-of-experts model that is far larger than the
GPU. This repository applies it to the uncensored (abliterated) GLM-5.3-Flash (320B parameters, 42 routed MoE layers, 288 routed experts per
layer) and serves the result from one RTX 5090 with 32 GiB of VRAM and 128 GB of system RAM.

## Model versions

| Version | What it is | Where |
| --- | --- | --- |
| **R4.0** (current) | Higher-fidelity mixed 3-bit / 2-bit build, 86.76 GB runnable weight set | Hugging Face `main` ([model card](https://huggingface.co/Tvene88/GLM-5.3-Flash-APEX-FOLD-R40-Uncensored)), runtime in [`runtime/r40/`](runtime/r40/README.md), measurements in [`docs/R40.md`](docs/R40.md) |
| **R3.9 W16** | Original 2-bit build, 76.6 GB served set | Hugging Face branch [`r39`](https://huggingface.co/Tvene88/GLM-5.3-Flash-APEX-FOLD-R40-Uncensored/tree/r39), full guide in [`README-R39.md`](README-R39.md), git tag `r39` |

## What R4.0 is

R4.0 is the higher-fidelity APEX-FOLD build developed under an **88.9 GB** budget. The runnable weight set is
**86.76 GB** (decimal), including the mixed-precision trunk, router, shared FP8 backbone, tokenizer and serving
vocabulary. It keeps the R3.9 W16 pruning mask (1,922 of 12,096 trunk experts removed, about 15.9 %), the same
ordering of all 10,174 retained trunk experts, and the same distilled router as R3.9. R4.0 promotes all
down-projection weights and 128 rows each in the gate and up projections to 3-bit trellis coding; the remaining routed
weights keep their 2-bit trellis code. The effective width of the routed weights is about 2.386 bits per weight.

## Measured changes against R3.9

| Measurement | R3.9 W16 | R4.0 |
| --- | ---: | ---: |
| Mean prompt KL to the FP8 teacher | 0.10910 nats | 0.08125 nats |
| Median natural decode, 16.25 GiB expert pool | 21.837 tok/s | 18.540 tok/s |
| Median fixed-continuation decode, 16.25 GiB expert pool | 21.017 tok/s | 17.933 tok/s |
| Median natural decode, 12 GiB expert pool | 19.790 tok/s | 16.775 tok/s |
| Median fixed-continuation decode, 12 GiB expert pool | 19.142 tok/s | 16.357 tok/s |

The paired holdout used 24 prompts and measured a mean KL reduction of 0.02785 nats, with a 95 % paired bootstrap
interval of 0.01315 to 0.04343 nats. This measures how closely each build follows the FP8 teacher on that suite. In
small task spot checks both builds scored 8/8 on HumanEval, and R4.0 scored 28/32 on GSM8K against 30/32 for R3.9;
those samples give limited evidence about task accuracy. R4.0 trades about 15 % of decode speed for the closer fit.

Decode rates come from matched single-request runs on Windows 11 with an RTX 5090 and 128 GB of system RAM, on
shorter prompts. A separate native context test committed 524,287 prompt tokens and generated one token in a
524,288-token window. Recall at about 262K tokens passed all three probes. Health, model discovery, tool calls,
cached continuation and cold-restart smoke checks also passed.

The larger head-to-head against `unsloth/GLM-5.3-Flash-GGUF` `UD-IQ2_XXS` (HumanEval 164, GSM8K 250, 1.7-1.8x the
decode speed) was run on **R3.9**, not on R4.0; it is documented in [`README-R39.md`](README-R39.md).

## Run R4.0

Requirements of the tested profile: one RTX 5090 class GPU with 32 GiB, 128 GB of system RAM, Windows 11, a
CUDA-enabled PyTorch build with NVRTC that supports Blackwell, plus NumPy, SciPy, Transformers and Jinja2 (versions in
[`runtime/r40/README.md`](runtime/r40/README.md)). The profile registers about 71.12 GiB of expert weights in host RAM,
uses a 16.25 GiB GPU expert pool and an 8-bit KV cache, and runs with MTP disabled.

```powershell
hf download Tvene88/GLM-5.3-Flash-APEX-FOLD-R40-Uncensored `
  --local-dir ./weights-r40 `
  --include 'layer_*_qtip_hyb_r40.json' `
  --include 'layer_*_qtip_hyb_r40.slab' `
  --include 'fold_manifest.json' --include 'merged_routers_bf16.pt' `
  --include 'GLM53-backbone-r34h/*' --include 'r34_vocab_keep.json' --include 'SHA256SUMS'

git clone https://github.com/Tvene88/glm53-flash-apex-fold.git
Set-Location ./glm53-flash-apex-fold
python runtime/r40/serve_r40.py --model-dir ../weights-r40 --check
python runtime/r40/serve_r40.py --model-dir ../weights-r40 --port 8088
```

The download holds 42 pairs of expert slabs and layer manifests, the router, `fold_manifest.json`, the shared FP8
`GLM53-backbone-r34h/` directory with the tokenizer, and `r34_vocab_keep.json`. Check the files against `SHA256SUMS`
(also in [`docs/R40-WEIGHTS.sha256`](docs/R40-WEIGHTS.sha256)) before launch. `--check` validates the archive layout,
expert order, router digest and backbone files without starting CUDA. The server is OpenAI-compatible and listens on
`127.0.0.1`; a smoke request is in [`runtime/r40/README.md`](runtime/r40/README.md).

## How APEX-FOLD works

1. **Trellis-coded experts in a streaming layout.** Each routed expert row gets a seeded random rotation and is coded
   with QTIP's bitshift trellis (HYB code), with its path chosen from calibration Hessians (block LDLQ). Every expert
   is one fixed-size record stored in popularity order, so it can be fetched, cached or evicted with one contiguous
   copy. R3.9 codes everything at about 2 bits per weight; R4.0 moves the down projection and part of the gate and up
   projections to 3 bits.
2. **Pruning, then router repair.** A non-uniform per-layer mask ("W16") removes about 15.9 % of the trunk experts.
   Only the router is then retrained, by distillation against the FP8 model, instead of fine-tuning the experts.
3. **Execution from the code, across memory tiers.** The most-used expert rows stay page-locked in host RAM for direct
   DMA, a VRAM expert pool is filled by demand streaming and prefetch, and the CUDA kernels decode the trellis code
   inside the matrix-vector product. Experts cross the PCIe bus and sit in VRAM compressed; no 16-bit copy of an
   expert is built.

It builds on QTIP (trellis and HYB code), QuIP# (incoherence rotation), LDLQ / GPTQ (Hessian-aware rounding),
ExLlamaV3 (hash construction) and GDSF (eviction). The full method description, with every measurement and negative
result of R3.9, is in [`README-R39.md`](README-R39.md), [`RESULTS.md`](RESULTS.md) and
[`docs/WORK_RECORD.md`](docs/WORK_RECORD.md).

## Repository layout

| folder | contents |
|---|---|
| `runtime/r40/` | the R4.0 standalone server (`serve_r40.py`), its measured profile and launch guide |
| `runtime/` | the R3.9 runtime, evaluator, bit-exactness tools and GPU test scripts |
| `bench/` | the HumanEval / GSM8K harness and serving drivers used for the R3.9 head-to-head |
| `build/` | the builder, codec lab, teacher extraction and trainer (router distillation) |
| `configs/` | prune masks, profiles, the output-head keep list |
| `results/` | the reports and logs behind the R3.9 numbers |
| `docs/R40.md`, `docs/R40-WEIGHTS.sha256` | R4.0 measurements and weight checksums |
| `docs/WORK_RECORD.md`, `docs/SAMPLER.md` | the full working record; the token sampler and thinking budget |
| `docs/original_handoff/`, `docs/history/` | the original design documents (unverified) and an earlier-round note |

## Limitations

- Custom runtime on Windows. The archive format is not GGUF or safetensors and is read only by `runtime/`.
- One request at a time; MTP disabled in the R4.0 profile.
- R4.0's task-accuracy evidence is small (8 HumanEval and 32 GSM8K items); its main quality evidence is the KL
  measurement against the FP8 teacher.
- One machine, one GPU model and one operating system were measured.
- Text only: the backbone holds no vision tower.
- The base weights are the refusal-removed `dealignai` variant; the archive inherits that behaviour.

## Provenance and credits

- Base model: [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT). Weights used:
  [`dealignai/GLM-5.3-Flash-UNCENSORED-FP8`](https://huggingface.co/dealignai/GLM-5.3-Flash-UNCENSORED-FP8/tree/d5822b068da8ddb301665b48c58718e6e18a2c3a)
  (MIT), a refusal-removed variant.
- The trellis method builds on [QTIP](https://arxiv.org/abs/2406.11235) (Tseng et al., 2024).
- The Round 3.9 design package (`docs/original_handoff/`) was written by an AI model, Gemini 4 Carbon, for the owner of
  this repository. The fixes, runtime work, R4.0 build and all measurements were done in this project with Claude
  (Anthropic).

## Licence

MIT, see [`LICENSE`](LICENSE).
