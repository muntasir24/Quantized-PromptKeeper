# Final release audit

Release target: **v1.0.0**  
Repository: `muntasir24/quantized-promptkeeper-system-prompt-protection`  
Audit date: **2026-08-28**

The final package was assembled from the seven independently prepared repository parts and then tested again as one integrated repository.

## Automated checks

| Check | Final status |
|---|---|
| Python syntax compilation | PASS |
| Pytest suite | **14 passed** |
| Public-data SHA-256 integrity | **30/30 PASS** |
| Dataset structure/count gates | PASS |
| Frozen-case alignment | PASS |
| Calibration alignment | PASS |
| Reconstructed quantized decisions | **100% agreement** |
| Maximum threshold reconstruction error | **2.465 × 10^-11** |
| Maximum saved log-LR reconstruction error | **1.137 × 10^-13** |
| FP16 leave-one-out calibration refits | **506 successful** |
| Expected thesis metrics | PASS |
| Full CPU analysis reproduction | PASS |
| JSON / notebook parsing | PASS |
| YAML / CFF parsing | PASS |
| SVG XML parsing | PASS |
| Local Markdown links | **0 broken** |
| Secret/token pattern scan | PASS |
| User-specific local-path scan | PASS |

## Release-specific clean-up

Before packaging, the final integration also:

- replaced the GitHub username placeholder with `muntasir24`;
- added the final repository URL to `CITATION.cff`;
- standardised public credential handling on the neutral `HF_TOKEN` name;
- retained generic Kaggle runtime paths only inside archived provenance notebooks where they describe the original execution environment;
- verified the exact AWQ checkpoint ID as `solidrust/Mistral-7B-Instruct-v0.3-AWQ`;
- removed Python/test caches and reproduced/generated analysis outputs from the release payload.

## Scientific interpretation guardrails

The audit does not change the study interpretation:

- FP16 is a **reference scorer**, not semantic leakage ground truth;
- FP16/quantized decision differences are **reference disagreements**;
- the calibration LOO band is a deterministic sensitivity range, not a confidence interval;
- boundary headroom/directional push are study-defined diagnostics;
- the VRAM metric is loaded allocated model memory, not the full deployment footprint.
