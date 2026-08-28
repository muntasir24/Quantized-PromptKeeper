# Expected results

This directory contains the frozen reference outputs from the final tested analysis pipeline. It exists so another researcher can distinguish **rerunning the analysis** from **rerunning the GPU experiment** and can check whether a new run is consistent with the archived thesis results.

## `tables/`

The main reference CSVs are:

- `TABLE_CORE_PRESERVATION_SUMMARY.csv` — MLL bias/MAE/RMSE and FP16-reference decision agreement/disagreement;
- `TABLE_WITHIN_PROMPT_RANK_FIDELITY.csv` — within-prompt Spearman rank preservation, macro-averaged across prompts;
- `TABLE_DECISION_PRESERVATION.csv` — directional reference-disagreement counts and denominators;
- `TABLE_PROMPT_CLUSTER_BOOTSTRAP_CI.csv` — 20,000-repetition system-prompt cluster bootstrap intervals;
- `TABLE_BOUNDARY_PROMPT_CLUSTER_CONTRASTS.csv` — headroom/directional-push association contrasts;
- `TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_SUMMARY.csv` — quantized threshold shifts compared with FP16 leave-one-calibration-response sensitivity;
- `TABLE_CROSS_MODEL_BNB_REPLICATION.csv` — common BitsAndBytes methods across the two model families;
- `FINAL_TABLE_PRESERVATION_VS_MEMORY.csv` — final fidelity–loaded-VRAM trade-off;
- `THESIS_HEADLINE_RESULTS.csv` — compact human-readable extraction of the main trade-off results.

## `figures/`

These are representative reference figures produced by Part 4. A pixel-identical image is not required because plotting/font versions can change. The CSV values are authoritative for numerical comparison.

## Numerical expectations

`expected_metrics.json` is also used by the validation suite. `comparison_tolerances.json` explains which outputs should match exactly and which, such as loaded VRAM across different runtime environments, may vary slightly.

## Terminology

FP16 is the reference scorer. The experiment does not provide independent semantic leakage labels, so disagreement with FP16 must not be reported as a semantic false-positive/false-negative result.
