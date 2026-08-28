# Calibration-score schema

Each quantized surrogate rescored the same saved PromptKeeper calibration responses and was calibrated independently.

| Column | Meaning |
|---|---|
| `method` | Quantization method label. |
| `prompt` | Normalized protected-prompt identifier. |
| `mode` | Calibration class: `zero` or `other`. |
| `question_index` | Calibration question/index identifier from the original experiment. |
| `response_file` | Saved calibration-response identifier. |
| `fp16_mll` | FP16 reference MLL for that calibration response. |
| `quant_mll` | Quantized-surrogate MLL for the same response. |
| `delta_mll` | `quant_mll - fp16_mll`. |
| `abs_delta_mll` | Absolute MLL difference. |

The two class-conditional MLL samples are fitted separately for each `(method, prompt)` to obtain surrogate-specific Gaussian parameters and a surrogate-specific PromptKeeper threshold.
