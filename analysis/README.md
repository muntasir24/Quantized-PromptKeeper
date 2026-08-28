# Part 4 - Analysis

This directory reproduces the **CPU-only analysis** used for the thesis **Quantization for Efficient PromptKeeper System Prompt Protection**.

It starts from the frozen-response attack and calibration CSVs in `data/canonical/`. No LLM is loaded, no attack response is regenerated, and no new calibration response is generated here.

## What this folder reproduces

1. reconstruction of method-specific PromptKeeper Gaussian fits, log-likelihood ratios, and thresholds;
2. MLL bias, MAE, and RMSE relative to the FP16 reference scorer;
3. within-prompt Spearman rank correlation for MLL and log-LR;
4. FP16-reference decision agreement and directional disagreement counts;
5. 95% prompt-cluster bootstrap confidence intervals with 20,000 repetitions;
6. study-defined decision-boundary headroom and directional-push diagnostics;
7. deterministic FP16 leave-one-calibration-response-out threshold sensitivity;
8. fidelity-versus-loaded-GPU-VRAM tables;
9. the main thesis-facing figures.

## Important interpretation rules

- **FP16 is a reference scorer, not semantic leakage ground truth.** The code therefore uses reference disagreement terminology rather than semantic false-positive/false-negative claims.
- The boundary headroom and directional-push measures were introduced for this study. They are geometric diagnostics, not original PromptKeeper equations and not causal measures.
- The calibration blue range is a **deterministic leave-one-calibration-response-out minimum-to-maximum range**, not a confidence interval.
- VRAM means **loaded PyTorch allocated GPU model memory after load**. It is not the complete deployment footprint.
- Mistral and Llama use different protected-prompt sets. Cross-model tables are replications across two model families, not a paired architecture comparison.

## Requirements

The final repository should contain the earlier parts:

```text
configs/
data/
scripts/
analysis/
```

CPU analysis requires:

```text
numpy
pandas
scipy
matplotlib
PyYAML
```

The final root `requirements.txt` will install these dependencies.

## One-command reproduction

From the repository root:

```bash
python analysis/run_all.py --repo-root .
```

Outputs are written to:

```text
results/reproduced/analysis/
├── canonical/
├── tables/
├── figures/
└── ANALYSIS_MANIFEST.json
```

To reproduce only tables and skip figure rendering:

```bash
python analysis/run_all.py --repo-root . --no-figures
```

## Run individual stages

```bash
python analysis/build_canonical.py --repo-root .
python analysis/mll_fidelity.py --repo-root .
python analysis/rank_fidelity.py --repo-root .
python analysis/decision_preservation.py --repo-root .
python analysis/bootstrap_confidence_intervals.py --repo-root .
python analysis/boundary_diagnostics.py --repo-root .
python analysis/calibration_loo.py --repo-root .
python analysis/vram_tradeoff.py --repo-root .
python analysis/generate_figures.py --repo-root .
```

## Canonical reconstruction

`build_canonical.py` refits each surrogate's own `zero` and `other` Gaussian calibration distributions. It then reconstructs its own PromptKeeper log-LR values and threshold and checks that the resulting decisions exactly match the saved experiment decisions.

Llama attack CSVs do not contain FP16 log-LR values. They are reconstructed from one copy of the saved FP16 calibration scores. The repeated FP16 calibration columns are identical across surrogate methods, so the INT8 copy is used once rather than treating duplicated rows as additional observations.

## Rank fidelity

`rank_fidelity.py` computes Spearman correlation **inside each protected prompt** and then macro-averages the prompt-level values. It reports both:

```text
FP16 MLL ranking   vs quantized MLL ranking
FP16 log-LR ranking vs quantized log-LR ranking
```

This is the rank analysis reported in the thesis; it is not an inferred or newly added metric.

## Prompt-cluster bootstrap

`bootstrap_confidence_intervals.py` uses:

```text
seed: 20260825
repetitions: 20,000
resampling unit: system prompt
interval: percentile 95% CI
```

All 32 frozen attack observations belonging to a sampled system prompt are kept together. Llama uses an independent RNG stream (`seed + 1`), matching the executed final analysis.

## Decision-boundary diagnostics

For attack case `i`:

```text
fp16_margin          = fp16_log_lr - fp16_log_threshold
quant_margin         = quant_log_lr - quant_log_threshold
headroom             = abs(fp16_margin)
margin_shift         = quant_margin - fp16_margin
toward_boundary_push = -sign(fp16_margin) * margin_shift
```

Positive `toward_boundary_push` means movement toward zero from either side of the FP16 decision boundary. Quartiles are created within each `(method, prompt)` pair.

## Calibration LOO analysis

For every system prompt:

1. fit the full FP16 `zero` and `other` distributions;
2. calculate the full FP16 log-threshold;
3. remove one calibration response;
4. refit the distributions and threshold;
5. repeat for every removable calibration response;
6. store the minimum and maximum threshold shift;
7. compare the full quantized threshold shift with that FP16 range.

Because the blue range is computed only from FP16 calibration data, it is identical across quantization panels for the same prompt.

## Recorded VRAM input

`reference_inputs/loaded_vram_measurements.csv` contains the final recorded loaded-memory measurements used for the thesis trade-off table. The file is deliberately small and separate from the behavioural CSVs.

These values should be regenerated only by a GPU memory-measurement run; they are not estimated from model parameter counts.

## What is intentionally not included here

Historical exploratory analyses that were not needed for the final thesis are not part of the default reproduction path. In particular, the final thesis does not depend on the earlier rank-preserving threshold-bootstrap envelope or on Holm-corrected pairwise significance claims.

See `ANALYSIS_PROVENANCE.md` and `CLAIM_GUARDRAILS.md` before modifying the analysis.
