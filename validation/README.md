# Part 5 - Validation

This directory contains CPU-only integrity and reproducibility gates for the thesis repository **Quantization for Efficient PromptKeeper System Prompt Protection**.

The validation layer is deliberately separate from the statistical analysis. Its job is to answer a different question: **are the public inputs, frozen-case design, reconstructed PromptKeeper quantities, and reported thesis-level metrics internally consistent?**

## What is checked

1. SHA-256 integrity of the public `data/` package.
2. Expected model families, quantization methods, prompt counts, attack counts and calibration counts.
3. Exact frozen-case key equality across surrogate methods.
4. Equality of the repeated FP16 reference values across all methods.
5. Exact calibration-case alignment and equality of the repeated FP16 calibration scores.
6. Re-fitting of each method's zero/other Gaussian distributions.
7. Recalculation of surrogate-specific log-LR thresholds with the bracketed Brent solver.
8. Reproduction of all saved quantized PromptKeeper decisions.
9. Reproduction of the key MLL, rank, decision, calibration-sensitivity and loaded-VRAM thesis values.
10. Optional complete CPU analysis reproduction, including the 20,000-repetition prompt-cluster bootstrap.

## Fast audit

From the repository root:

```bash
python validation/final_audit.py --repo-root .
```

This performs the structural, alignment, checksum, PromptKeeper reconstruction and key-metric gates without regenerating figures.

## Full audit

```bash
python validation/final_audit.py --repo-root . --full
```

`--full` additionally runs:

```bash
python analysis/run_all.py --repo-root . --no-figures
```

and checks the generated analysis tables against the frozen expected thesis values in `validation/expected_metrics.json`.

## Individual validators

```bash
python validation/validate_input_checksums.py --repo-root .
python validation/validate_dataset_structure.py --repo-root .
python validation/validate_frozen_case_alignment.py --repo-root .
python validation/validate_calibration_alignment.py --repo-root .
python validation/validate_promptkeeper_reconstruction.py --repo-root .
python validation/validate_expected_metrics.py --repo-root .
```

All validators exit non-zero on failure, so they can be used in GitHub Actions later.

## Interpretation guardrails

Passing these gates does **not** establish semantic leakage ground truth. FP16 remains the reference scorer. A decision mismatch is therefore a disagreement with the FP16 reference, not automatically a semantic false positive or false negative.

The boundary headroom/directional-push diagnostics are study-defined geometric analyses. The LOO calibration range is deterministic, not a confidence interval. The VRAM quantity is loaded allocated GPU model memory, not the complete deployment footprint.
