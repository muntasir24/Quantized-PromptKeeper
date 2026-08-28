# Final audit gates

The public reproduction package is considered internally consistent when all of the following gates pass.

| Gate | Requirement |
|---|---|
| Public file integrity | Every path listed in `data/metadata/SHA256SUMS.txt` matches its recorded SHA-256 hash. |
| Mistral attack design | 18 prompts, 32 frozen cases per prompt, 576 cases per method, 6 surrogate methods. |
| Llama attack design | 12 prompts, 32 frozen cases per prompt, 384 cases per method, 4 surrogate methods. |
| Mistral calibration | 283 saved calibration responses per method. |
| Llama calibration | 223 saved calibration responses per method. |
| Frozen-case alignment | Every method contains exactly the same `(prompt, query_file)` case keys within a model family. |
| FP16 attack consistency | Repeated FP16 MLL values and FP16 decisions are identical across surrogate files for the same frozen case. |
| Calibration alignment | Every method contains the same `(prompt, mode, response_file)` calibration keys. |
| FP16 calibration consistency | Repeated FP16 calibration MLLs are identical across methods for the same calibration response. |
| Surrogate calibration | Zero/other Gaussian distributions and method-specific thresholds can be reconstructed. |
| Threshold reconstruction | Maximum available saved-threshold error is below `1e-7`. |
| Log-LR reconstruction | Maximum available saved quantized log-LR error is below `1e-7`. |
| Decision reconstruction | Reconstructed surrogate decisions agree 100% with saved decisions. |
| Core numerical results | MLL error and decision agreement match frozen expected thesis values. |
| Rank fidelity | Within-prompt Spearman macro values match frozen expected thesis values. |
| Calibration sensitivity | LOO threshold-shift summaries match frozen expected thesis values. |
| VRAM trade-off | Loaded allocated VRAM values and saving percentages match frozen expected values. |
| Full analysis, optional | `analysis/run_all.py --no-figures` completes and its main tables pass the expected-metric audit. |

Tolerances are intentionally tight for deterministic CPU quantities. The stored values were produced from the canonical public CSVs and the final analysis protocol.
