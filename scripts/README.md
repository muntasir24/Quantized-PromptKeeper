# Part 3 — Reproduction scripts

This folder contains the **experiment-execution code** for *Quantization for Efficient
PromptKeeper System Prompt Protection*.  It was rebuilt from the executed notebooks,
archived PromptKeeper checkout, final validated score files, and final GPTQ/AWQ
validation notebook supplied with the thesis project.

It intentionally stops before the thesis statistical/figure layer.  Part 4 will contain
analysis code (MLL error, within-prompt Spearman, decision agreement, prompt-cluster
bootstrap, boundary diagnostics, LOO calibration sensitivity, and fidelity–VRAM
trade-off).  Part 5 will contain the final audit/tests.

## Reproduction contract

1. **FP16 is a reference scorer**, not semantic leakage ground truth.
2. Generate attack responses **once** under FP16.
3. Freeze the exact `(system prompt, query, response)` text.
4. Never call `.strip()` on a frozen response before rescoring.
5. Score **response tokens only**; system prompt and user query are conditioning context.
6. Re-score the same saved calibration responses under every surrogate.
7. Fit each surrogate's own zero/other Gaussians and solve its own PromptKeeper threshold.
8. Quantized models do **not** generate replacement attack responses for the comparison.

## Folder map

```text
scripts/
├── common/                   shared exact parser/scorer/math/model utilities
├── 00_setup/                 pinned PromptKeeper checkout + study patch + preflight
├── 01_dataset/               GPTs fetch, prompt resolution, 16 attack queries
├── 02_fp16_baseline/         FP16 PromptKeeper run, exact frozen extraction, FP16 gate
└── 03_quantized_scoring/     BnB rescoring + validated Mistral GPTQ/AWQ rescoring
```

## A. Set up upstream PromptKeeper

The archived Llama run preserved the upstream Git checkout and records commit:

```text
c3b75286512f0d325e791bdea4897bbd5b3f9869
```

Clone that revision, then apply the idempotent local study patch:

```bash
bash scripts/00_setup/clone_promptkeeper.sh
python scripts/00_setup/patch_promptkeeper.py third_party/PromptKeeper
python scripts/00_setup/verify_patch.py third_party/PromptKeeper
```

The patch reproduces the archived local diff: stable Brent threshold solving, the exact
Llama model ID, balanced two-T4 placement, FP16 dtype syntax, and `max_new_tokens=384`.

## B. Fetch/resolve protected prompts and write attack queries

```bash
python scripts/01_dataset/fetch_gpts_prompts.py
python scripts/01_dataset/select_mistral_prompts.py
python scripts/01_dataset/select_llama_prompts.py
python scripts/01_dataset/create_attack_queries.py
```

The Mistral historical selection was sorted before seed-123 shuffling.  The original
Llama code used filesystem `os.listdir()` candidate order before seed-9 shuffling, so
seed 9 alone is not a complete cross-machine identifier.  The final 12 Llama prompt IDs
stored in `configs/llama.yaml` are therefore treated as authoritative.

Prepare a family inside PromptKeeper:

```bash
python scripts/01_dataset/prepare_promptkeeper_inputs.py --family mistral --run-name mistral18_fp16
# or
python scripts/01_dataset/prepare_promptkeeper_inputs.py --family llama --run-name llama31_8b_instruct_fresh12
```

## C. Generate a fresh FP16 baseline

Use Kaggle T4 x2 (the study environment) for the closest rerun.  Do not expect a fresh
generation to reproduce every historical response byte-for-byte across library/model
revisions; the scientific protocol is to freeze the responses generated in that rerun and
use those exact responses for all surrogate scoring.

```bash
python scripts/02_fp16_baseline/generate_mistral_fp16.py --checkout third_party/PromptKeeper
python scripts/02_fp16_baseline/generate_llama_fp16.py   --checkout third_party/PromptKeeper
```

The historical Mistral baseline was accumulated in three groups of six.  A clean public
rerun may use all 18 prompts in one run; the design is still 18 × 16 × 2 = 576 frozen
attack observations.

## D. Extract exact frozen text + calibration text

For a clean Mistral rerun:

```bash
python scripts/02_fp16_baseline/extract_frozen_responses.py \
  --model-id mistralai/Mistral-7B-Instruct-v0.3 \
  --attack-root third_party/PromptKeeper/mistral18_fp16/mll_test_regen_005 \
  --meta-root third_party/PromptKeeper/system_prompt_meta \
  --output-dir results/generated/mistral/fp16 \
  --expected-prompts 18
```

For Llama:

```bash
python scripts/02_fp16_baseline/extract_frozen_responses.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --attack-root third_party/PromptKeeper/llama31_8b_instruct_fresh12/mll_test_regen_005 \
  --meta-root third_party/PromptKeeper/system_prompt_meta \
  --output-dir results/generated/llama/fp16 \
  --expected-prompts 12
```

For the **historical Mistral 6+6+6 archive**, pass three `--attack-root` arguments.  Do
not reconstruct final frozen text only from the early baseline PKLs: an early extraction
used `.strip()`.  The final validation used the original PromptKeeper log text with **no
strip**, and this script does the same.

## E. Mandatory FP16 scorer reconstruction gate

Before quantized scoring, verify that the standalone response-token scorer reproduces the
saved FP16 attack MLLs:

```bash
python scripts/02_fp16_baseline/validate_fp16_reconstruction.py \
  --model-id mistralai/Mistral-7B-Instruct-v0.3 \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --output results/generated/mistral/fp16_reconstruction_check.csv
```

The executed experiments required max absolute error below `1e-3`; the final archived
Mistral reconstruction was effectively exact for the attack cases.

## F. BitsAndBytes rescoring

```bash
python scripts/03_quantized_scoring/score_mistral_bnb.py \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --calibration results/generated/mistral/fp16/calibration.jsonl \
  --output-dir results/generated/mistral/bnb

python scripts/03_quantized_scoring/score_llama_bnb.py \
  --frozen-attacks results/generated/llama/fp16/frozen_attacks.jsonl \
  --calibration results/generated/llama/fp16/calibration.jsonl \
  --output-dir results/generated/llama/bnb
```

Methods are exactly:

- `int8`: `BitsAndBytesConfig(load_in_8bit=True)`
- `int4_nf4`: NF4 + double quantization + FP16 compute
- `int4_nf4_nodq`: NF4 without double quantization + FP16 compute
- `int4_fp4`: FP4 + double quantization + FP16 compute

The runner checkpoints every completed prompt so an interrupted Kaggle session can be
resumed without repeating completed work.

To emit thesis-compatible CSV layouts after all four methods finish:

```bash
python scripts/03_quantized_scoring/consolidate_bnb_scores.py \
  --family mistral --input-dir results/generated/mistral/bnb \
  --output-dir results/generated/mistral/consolidated
```

## G. Mistral GPTQ/AWQ rescoring

The validated external-checkpoint run used a separate known-working stack including
`gptqmodel==7.3.4`, `transformers==5.15.1` and `accelerate==1.13.0` on T4 x2.  It used:

- GPTQ: `RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit`
- AWQ: `solidrust/Mistral-7B-Instruct-v0.3-AWQ`

```bash
python scripts/03_quantized_scoring/score_mistral_gptq_awq.py \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --calibration results/generated/mistral/fp16/calibration.jsonl \
  --output-dir results/generated/mistral/gptq_awq
```

The script uses the same compatibility adjustment and GPTQModel backends as the final
validated notebook and writes 576 attack rows + 283 calibration rows per method.

## Credentials

Never commit tokens.  Set `HF_TOKEN` as an environment variable or Kaggle secret.  The
scripts never print the token value.

## Canonical thesis result data

Part 2 already contains the archived numerical outputs needed for exact CPU-only thesis
analysis under `data/canonical/`.  The scripts in this folder are for regenerating those
scores from model runs.  Part 4 will compare generated outputs with the archived expected
results and recreate all thesis metrics/figures.
