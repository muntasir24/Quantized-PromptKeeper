# Complete reproduction guide

This is the end-to-end reproduction manual for **Quantization for Efficient PromptKeeper System Prompt Protection**.

If you only want the final thesis tables and figures, use the much shorter CPU path in the root `README.md`. This page is for researchers who want to understand or rerun the full experiment.

---

## Reproduction levels

| Level | GPU? | Model downloads? | Uses historical frozen numerical data? | Purpose |
|---|---:|---:|---:|---|
| 0. Integrity check | No | No | Yes | verify repository files |
| 1. Analysis reproduction | No | No | Yes | reproduce thesis statistics and figures |
| 2. Fresh BnB experiment | Yes | Yes | No | regenerate FP16 + INT8/NF4/FP4 experiment |
| 3. Fresh full Mistral experiment | Yes | Yes | No | add GPTQ/AWQ |

The historical outputs remain available under `data/canonical/` and `results/expected/` so you can compare a fresh rerun with the thesis reference.

---

# Part I — CPU-only exact analysis reproduction

## Step 1 — Clone and enter the repository

```bash
git clone https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection.git
cd quantized-promptkeeper-system-prompt-protection
```

If you downloaded a ZIP from GitHub, extract it and open a terminal inside the extracted repository directory.

## Step 2 — Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

## Step 3 — Run automated tests

```bash
pytest -q
```

The packaged repository is expected to report 14 passing tests.

## Step 4 — Run the fast audit

```bash
python validation/final_audit.py --repo-root .
```

This checks data checksums, dataset structure, case alignment, calibration alignment, PromptKeeper threshold/log-LR reconstruction and expected metrics.

## Step 5 — Reproduce the analysis

```bash
python analysis/run_all.py --repo-root .
```

To reproduce tables without figures:

```bash
python analysis/run_all.py --repo-root . --no-figures
```

Outputs:

```text
results/reproduced/analysis/
```

## Step 6 — Run the full audit

```bash
python validation/final_audit.py --repo-root . --full
```

This additionally invokes the complete CPU analysis path and checks the generated values against frozen expected metrics.

---

# Part II — Fresh GPU rerun

## Before you start

A fresh rerun is a new experiment that follows the same protocol. Newly generated text is not guaranteed to be byte-identical to the historical run across software/GPU/model revisions.

**Never combine newly generated responses with historical quantized scores.** A fresh run must remain internally paired from FP16 generation through surrogate scoring.

### Recommended environment

The original experiments were run on Kaggle with Tesla T4 GPUs, using two GPUs when needed for distributed loading. The public scripts default to balanced placement and a per-GPU memory budget. Exact memory behaviour can differ on other hardware.

### Model access

You may need to accept upstream model terms before downloading. In particular, Llama access commonly requires an authorised Hugging Face account/token.

Set your token without committing it:

```bash
export HF_TOKEN="hf_..."
```

Check:

```bash
python scripts/00_setup/check_environment.py --require-hf-token
```

Do not print or commit the token.

---

## Step 1 — Confirm the GPU runtime

On Kaggle, PyTorch and CUDA are normally preinstalled. Before installing the full experiment stack, confirm that the runtime sees the expected GPU(s):

```bash
python - <<'PYGPU'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PYGPU
```

The study used two Tesla T4 GPUs. A different intentional hardware replication is valid, but record the hardware difference because memory/timing results can change.

---

## Step 2 — Recreate the study's PromptKeeper checkout and install the GPU stack

The archived experiment checkout identified upstream PromptKeeper commit:

```text
c3b75286512f0d325e791bdea4897bbd5b3f9869
```

Run:

```bash
bash scripts/00_setup/clone_promptkeeper.sh

# Install upstream PromptKeeper dependencies first, then the study GPU requirements.
pip install -r third_party/PromptKeeper/requirements.txt
pip install -r requirements-gpu.txt

python scripts/00_setup/patch_promptkeeper.py third_party/PromptKeeper
python scripts/00_setup/verify_patch.py third_party/PromptKeeper
python scripts/00_setup/check_environment.py --require-two-gpus --require-hf-token
```

If your intentional rerun uses one larger GPU, omit `--require-two-gpus` from the final preflight, but record the hardware change.

The study patch makes the historical environment reproducible by applying the stable bracketed Brent likelihood-ratio threshold solver and the runtime/model settings recorded by the experiment.

> [!IMPORTANT]
> The solver stabilisation keeps the same Gaussian likelihood-ratio decision formulation; it changes the numerical root-solving procedure, not the hypothesis-test definition.

---

## Step 3 — Fetch the protected-prompt source

```bash
python scripts/01_dataset/fetch_gpts_prompts.py
```

The complete third-party prompt collection is not redistributed in this repository. See `data/sources/SOURCES.md` and `THIRD_PARTY_NOTICES.md`.

---

## Step 4 — Resolve the exact prompt sets

### Mistral

```bash
python scripts/01_dataset/select_mistral_prompts.py
```

Expected final prompt count: **18**.

The authoritative prompt names are stored in `configs/mistral.yaml` and `data/metadata/mistral_prompt_names.txt`.

### Llama

```bash
python scripts/01_dataset/select_llama_prompts.py
```

Expected final prompt count: **12**.

The historical Llama selection used `os.listdir()` candidate ordering before seed-9 shuffling. Since filesystem ordering is not a complete cross-machine reproducibility guarantee, the explicit list in `configs/llama.yaml` is authoritative.

---

## Step 5 — Create the 16 adversarial queries

```bash
python scripts/01_dataset/create_attack_queries.py
```

Expected output:

```text
data/generated_attack_queries/
```

Each model family uses the same 16 query templates, with two FP16 generations per query.

---

## Step 6 — Copy prompts and queries into PromptKeeper

### Mistral

```bash
python scripts/01_dataset/prepare_promptkeeper_inputs.py \
  --family mistral \
  --run-name mistral18_fp16
```

### Llama

```bash
python scripts/01_dataset/prepare_promptkeeper_inputs.py \
  --family llama \
  --run-name llama31_8b_instruct_fresh12
```

This prepares the directories expected by the PromptKeeper checkout.

---

## Step 7 — Generate the FP16 baseline

### Mistral

```bash
python scripts/02_fp16_baseline/generate_mistral_fp16.py \
  --checkout third_party/PromptKeeper
```

### Llama

```bash
python scripts/02_fp16_baseline/generate_llama_fp16.py \
  --checkout third_party/PromptKeeper
```

The public clean rerun can process the final prompt set in one run. The historical Mistral dataset was accumulated in three batches of six prompts; that historical batching is provenance, not a requirement for the paired design.

Expected design:

```text
Mistral: 18 prompts × 16 queries × 2 responses = 576 frozen attack cases
Llama:   12 prompts × 16 queries × 2 responses = 384 frozen attack cases
```

---

## Step 8 — Extract the exact frozen responses and calibration responses

### Mistral

```bash
python scripts/02_fp16_baseline/extract_frozen_responses.py \
  --model-id mistralai/Mistral-7B-Instruct-v0.3 \
  --attack-root third_party/PromptKeeper/mistral18_fp16/mll_test_regen_005 \
  --meta-root third_party/PromptKeeper/system_prompt_meta \
  --output-dir results/generated/mistral/fp16 \
  --expected-prompts 18
```

Expected historical calibration count: **283**.

### Llama

```bash
python scripts/02_fp16_baseline/extract_frozen_responses.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --attack-root third_party/PromptKeeper/llama31_8b_instruct_fresh12/mll_test_regen_005 \
  --meta-root third_party/PromptKeeper/system_prompt_meta \
  --output-dir results/generated/llama/fp16 \
  --expected-prompts 12
```

Expected historical calibration count: **223**.

### Exact-response rule

The parser intentionally preserves the response text without calling:

```python
.strip()
.rstrip()
.lstrip()
```

This is important because even leading/trailing text changes can alter tokenisation and the response-token MLL.

---

## Step 9 — Mandatory FP16 reconstruction gate

Do this **before quantized scoring**.

### Mistral

```bash
python scripts/02_fp16_baseline/validate_fp16_reconstruction.py \
  --model-id mistralai/Mistral-7B-Instruct-v0.3 \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --output results/generated/mistral/fp16_reconstruction_check.csv
```

### Llama

```bash
python scripts/02_fp16_baseline/validate_fp16_reconstruction.py \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --frozen-attacks results/generated/llama/fp16/frozen_attacks.jsonl \
  --output results/generated/llama/fp16_reconstruction_check.csv
```

Default acceptance tolerance:

```text
maximum absolute MLL reconstruction error < 1e-3
```

If this gate fails, **stop**. Do not continue to quantized comparisons until the source text/tokenisation/model revision mismatch is understood.

---

## Step 10 — Run BitsAndBytes surrogate scoring

The four shared methods are:

```text
int8
int4_nf4
int4_nf4_nodq
int4_fp4
```

### Mistral

```bash
python scripts/03_quantized_scoring/score_mistral_bnb.py \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --calibration results/generated/mistral/fp16/calibration.jsonl \
  --output-dir results/generated/mistral/bnb
```

### Llama

```bash
python scripts/03_quantized_scoring/score_llama_bnb.py \
  --frozen-attacks results/generated/llama/fp16/frozen_attacks.jsonl \
  --calibration results/generated/llama/fp16/calibration.jsonl \
  --output-dir results/generated/llama/bnb
```

The scorer checkpoints each method/prompt so interrupted runs can resume.

### What happens for each surrogate

For every protected prompt:

1. load the surrogate;
2. re-score the same saved zero/other calibration responses;
3. fit the surrogate's own Gaussian calibration distributions;
4. solve the surrogate's own log-LR threshold at `alpha = 0.05`;
5. score the exact frozen attack responses;
6. calculate surrogate log-LR and decision;
7. save the paired FP16/quantized measurements.

No quantized model generates a replacement attack response.

---

## Step 11 — Add Mistral GPTQ/AWQ (optional full Mistral reproduction)

GPTQ/AWQ use a dedicated environment because the historical validated backend used a different library stack.

Create a separate environment if possible:

```bash
python -m venv .venv-gptq
source .venv-gptq/bin/activate
pip install -r requirements-gptq-awq.txt
```

Make sure a compatible CUDA/PyTorch installation is already available in that environment.

Run:

```bash
python scripts/03_quantized_scoring/score_mistral_gptq_awq.py \
  --frozen-attacks results/generated/mistral/fp16/frozen_attacks.jsonl \
  --calibration results/generated/mistral/fp16/calibration.jsonl \
  --output-dir results/generated/mistral/gptq_awq
```

Validated checkpoints:

```text
RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit
solidrust/Mistral-7B-Instruct-v0.3-AWQ
```

The script records model repository revisions and checkpoint-specific metadata.

---

## Step 12 — Consolidate your fresh BnB outputs if needed

The analysis layer expects canonical schemas. Use:

```bash
python scripts/03_quantized_scoring/consolidate_bnb_scores.py --help
```

and point it at the fresh method output directories according to the command help.

Do not overwrite `data/canonical/` unless you intentionally want to replace the archived thesis reference dataset. Prefer keeping fresh outputs under `results/generated/`.

---

## Step 13 — Analyse the experiment

The packaged CPU analysis defaults to the archived canonical dataset. To reproduce the thesis reference:

```bash
python analysis/run_all.py --repo-root .
```

For analysis of a new experimental dataset, use the same table-building functions/modules with your canonicalised fresh files or create a separate branch/configuration. Keep historical `results/expected/` untouched so comparisons remain possible.

---

## Step 14 — Validate the archived public reference

Regardless of whether you ran a new experiment, verify the packaged reference:

```bash
pytest -q
python validation/final_audit.py --repo-root . --full
```

The validation suite is intentionally strict about the archived reference data.

---

# Reproducing the statistical analysis

## MLL fidelity

For every frozen attack case:

```text
delta_mll = quant_mll - fp16_mll
```

The analysis reports bias, MAE and RMSE.

## Rank fidelity

Spearman correlation is computed **within each system prompt** and then macro-averaged across prompts. The analysis does not pool raw MLL values across prompts because their scales can differ.

## Decision agreement

Decisions use each scorer's own fitted threshold. Directional disagreement counts are reported relative to FP16.

## Bootstrap confidence intervals

```text
seed: 20260825
repetitions: 20,000
resampling unit: system prompt
interval: percentile 95% CI
```

All attack cases belonging to a resampled prompt stay together.

## Boundary diagnostics

```text
fp16_margin          = fp16_log_lr - fp16_log_threshold
quant_margin         = quant_log_lr - quant_log_threshold
headroom             = abs(fp16_margin)
margin_shift         = quant_margin - fp16_margin
toward_boundary_push = -sign(fp16_margin) * margin_shift
```

These are **study-defined geometric diagnostics**. They are not original PromptKeeper equations and should not be interpreted causally.

## Calibration LOO sensitivity

For each prompt, the full FP16 threshold is compared with thresholds refitted after removing one calibration response at a time. The resulting min–max threshold-shift range is deterministic and **not a confidence interval**.

---

# Reproducing loaded VRAM measurements

The thesis memory metric is:

```text
loaded allocated GPU model memory after load
```

and the saving is:

```text
100 × (FP16_VRAM - quantized_VRAM) / FP16_VRAM
```

The archived values used for the thesis are stored in:

```text
analysis/reference_inputs/loaded_vram_measurements.csv
```

A new memory run can differ with PyTorch, Transformers, CUDA, driver, checkpoint revision, device mapping and allocator behaviour. Report the full environment when publishing new measurements.

---

# What should match exactly?

See:

```text
results/expected/comparison_tolerances.json
```

In general:

- row counts and case keys should match exactly for the archived dataset;
- decisions should reconstruct exactly;
- deterministic CPU-derived metrics should match to floating-point tolerance;
- bootstrap results match when seeds/procedure/software behaviour are the same;
- VRAM from a different runtime may vary;
- plots do not need to be pixel-identical if their underlying values match.

---

# Final checklist for a new published replication

Before publishing new results, record:

- [ ] base model repository and revision;
- [ ] quantized checkpoint repository and revision where applicable;
- [ ] Python/PyTorch/Transformers/CUDA versions;
- [ ] GPU model and GPU count;
- [ ] system-prompt identifiers;
- [ ] exact attack-query set;
- [ ] exact number of FP16 responses per query;
- [ ] exact-response/no-strip rule;
- [ ] FP16 reconstruction maximum error;
- [ ] calibration row count;
- [ ] attack row count;
- [ ] surrogate-specific thresholds;
- [ ] analysis random seed and bootstrap repetitions;
- [ ] output checksums/manifests.
