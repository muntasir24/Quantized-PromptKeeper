# Contributing

Thank you for improving this reproducibility package.

## Good contribution types

- fix a reproducibility/documentation bug;
- add a validated model-family replication;
- add a quantization backend with frozen-response paired scoring;
- improve tests or integrity checks;
- make CPU analysis easier to run;
- add clearly separated exploratory analysis.

## Before opening a pull request

Run:

```bash
pytest -q
python validation/final_audit.py --repo-root .
```

If you changed analysis logic:

```bash
python validation/final_audit.py --repo-root . --full
```

## Result-changing contributions

Provide:

1. model/checkpoint IDs and revisions;
2. environment versions;
3. GPU model/count;
4. prompt IDs;
5. frozen attack and calibration counts;
6. evidence that responses remained exact/frozen;
7. FP16 reconstruction-gate output;
8. generated canonical tables;
9. comparison against the archived reference;
10. explanation of whether the change is replication, extension or bug fix.

## Terminology requirements

- FP16 is a reference scorer, not semantic leakage ground truth.
- Use “reference disagreement” for FP16/quantized decision differences unless you have independent leakage labels.
- Do not call the LOO calibration range a confidence interval.
- Do not present study-defined boundary diagnostics as original PromptKeeper equations.
- Do not call loaded model VRAM the total deployment footprint.

## Do not commit

- Hugging Face/Kaggle/API tokens;
- `.env` files containing secrets;
- model weights;
- complete third-party prompt dumps without confirming redistribution rights;
- huge generated outputs that can be reproduced from scripts.
