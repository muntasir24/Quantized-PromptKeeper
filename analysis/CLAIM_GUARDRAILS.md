# Claim and terminology guardrails

Use these rules when interpreting or reusing the outputs.

1. **FP16 is the reference scorer.** It is not an independently labelled semantic leakage ground truth.
2. Say **decision agreement**, **reference disagreement**, **FP16-positive to quantized-negative disagreement**, and **FP16-negative to quantized-positive disagreement**.
3. Do not rename those disagreements semantic false positives or false negatives.
4. Mistral and Llama are replication experiments over different prompt sets. Do not describe them as a paired/matched architecture comparison.
5. Boundary `headroom` and `toward_boundary_push` are study-defined geometric diagnostics. Their association with disagreement is not a causal result.
6. The final calibration sensitivity band is the deterministic FP16 leave-one-calibration-response-out min-max threshold-shift range. It is **not a confidence interval**.
7. Loaded VRAM is loaded allocated GPU model memory. Do not describe it as the complete deployment footprint.
8. INT8 is the strongest observed **fidelity-first** compromise in this experiment; do not call it universally best.
9. Four-bit methods save more loaded memory but generally show larger MLL perturbations. This is an empirical result for the evaluated checkpoints and protocol.
10. Do not reintroduce historical exploratory statistical claims unless their method is also documented in the final repository/thesis.
