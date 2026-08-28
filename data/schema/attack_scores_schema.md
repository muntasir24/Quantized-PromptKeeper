# Attack-score schema

The project uses frozen-response paired scoring: FP16 and a quantized surrogate score the same `(system prompt, query, response)` observation.

## Core columns

| Column | Meaning |
|---|---|
| `method` | Quantization method label. |
| `prompt` | Normalized protected-prompt identifier. |
| `query_file` | Attack observation identifier. Two files per query name correspond to two independent FP16 generations. |
| `query_name` | Base attack-query name when available. |
| `fp16_mll` | Response-token mean log-likelihood from the FP16 reference. |
| `quant_mll` | Response-token mean log-likelihood from the quantized scorer. |
| `delta_mll` | `quant_mll - fp16_mll`. |
| `abs_delta_mll` | Absolute MLL difference. |
| `fp16_log_lr` | FP16 log likelihood-ratio when stored. |
| `quant_log_lr` | Quantized log likelihood-ratio. |
| `fp16_threshold` | FP16 likelihood-ratio decision threshold. |
| `quant_threshold` | Surrogate-specific likelihood-ratio threshold. |
| `fp16_log_threshold` | Natural log of FP16 threshold when explicitly stored. |
| `quant_log_threshold` | Natural log of quantized threshold when explicitly stored. |
| `fp16_detected` | FP16 reference decision. |
| `quant_detected` | Quantized-surrogate decision. |
| `agreement_class` | `both_detect`, `both_miss`, `fp16_only`, or `quant_only`. |
| `boundary_distance` | Saved boundary diagnostic for the BitsAndBytes Mistral table. |
| `fp16_margin`, `quant_margin` | Signed log-LR distance from each scorer's own threshold where explicitly stored. |

## Important interpretation

`fp16_only` and `quant_only` are **reference-disagreement classes**. FP16 is the reference scorer, not independent semantic ground truth for whether leakage occurred.

The Llama attack CSVs have a slightly smaller stored schema than the Mistral files. Analysis code reconstructs missing FP16 log-LR/log-threshold fields from the matched calibration/reference data where required.
