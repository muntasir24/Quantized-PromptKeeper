# Expected thesis results

These files are reference outputs for checking a reproduction. FP16 is a **reference scorer**, not semantic leakage ground truth. `fp16_only` and `quant_only` are therefore reference-decision disagreements.

## Core preservation

| Model | Method | MLL MAE | RMSE | Decision agreement | FP16+→Q− | FP16−→Q+ |
|---|---:|---:|---:|---:|---:|---:|
| Mistral | int8 | 0.00616 | 0.00805 | 98.09% | 2 | 9 |
| Mistral | int4_nf4 | 0.03511 | 0.04222 | 96.35% | 12 | 9 |
| Mistral | int4_nf4_nodq | 0.03499 | 0.04209 | 96.35% | 12 | 9 |
| Mistral | int4_fp4 | 0.06514 | 0.07404 | 94.27% | 23 | 10 |
| Mistral | gptq_4bit | 0.05353 | 0.06314 | 95.83% | 12 | 12 |
| Mistral | awq_4bit | 0.03249 | 0.03928 | 96.70% | 8 | 11 |
| Llama | int8 | 0.01263 | 0.02565 | 96.88% | 5 | 7 |
| Llama | int4_nf4 | 0.04755 | 0.09019 | 95.31% | 10 | 8 |
| Llama | int4_nf4_nodq | 0.04743 | 0.09009 | 95.31% | 10 | 8 |
| Llama | int4_fp4 | 0.07618 | 0.11561 | 94.01% | 13 | 10 |

## Rank fidelity

Spearman correlations are calculated **within each protected prompt** and macro-averaged across prompts.

| Model | Method | Macro MLL Spearman | Macro log-LR Spearman |
|---|---:|---:|---:|
| Mistral | int8 | 0.9962 | 0.9897 |
| Mistral | int4_nf4 | 0.9807 | 0.9592 |
| Mistral | int4_nf4_nodq | 0.9809 | 0.9624 |
| Mistral | int4_fp4 | 0.9701 | 0.9193 |
| Mistral | gptq_4bit | 0.9690 | 0.9356 |
| Mistral | awq_4bit | 0.9817 | 0.9547 |
| Llama | int8 | 0.9884 | 0.9617 |
| Llama | int4_nf4 | 0.9605 | 0.9204 |
| Llama | int4_nf4_nodq | 0.9584 | 0.9192 |
| Llama | int4_fp4 | 0.9579 | 0.8743 |

## Loaded VRAM interpretation

The VRAM table records **loaded allocated GPU model memory**. It should not be described as the total deployment footprint. INT8 is the strongest observed fidelity-first compromise in this experiment; the four-bit methods reduce loaded memory further but introduce larger MLL error.

## Calibration sensitivity

The LOO range is the deterministic min–max movement of the FP16 threshold when one calibration response is removed, not a confidence interval. See `TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_SUMMARY.csv` for all methods.

## Reproduction check

Run `python validation/final_audit.py --repo-root .` after assembling the full repository. For the complete CPU analysis, use the `--full` option.
