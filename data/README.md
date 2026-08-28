# Data

This folder contains the **public, GitHub-ready data layer** for the thesis experiment **Quantization for Efficient PromptKeeper System Prompt Protection**.

It is designed for two reproducibility levels:

1. **Exact numerical analysis reproduction** -- use the canonical CSVs included here to reproduce the thesis MLL, rank, decision, boundary, calibration-sensitivity and cross-model analyses.
2. **Fresh end-to-end rerun** -- later repository scripts fetch the upstream prompt source, generate a new FP16 baseline, freeze those responses, and then rescore them with quantized surrogates.

## Folder layout

```text
data/
├── README.md
├── canonical/
│   ├── mistral/
│   │   ├── all_attack_scores_18.csv
│   │   ├── all_calibration_scores_18.csv
│   │   ├── gptq_4bit_attack_scores_18_VALIDATED.csv
│   │   ├── gptq_4bit_calibration_scores_18_VALIDATED.csv
│   │   ├── awq_4bit_attack_scores_18_VALIDATED.csv
│   │   └── awq_4bit_calibration_scores_18_VALIDATED.csv
│   └── llama/
│       ├── int8_attack_scores.csv
│       ├── int4_nf4_attack_scores.csv
│       ├── int4_nf4_nodq_attack_scores.csv
│       ├── int4_fp4_attack_scores.csv
│       └── llama_all_calibration_scores.csv
├── metadata/
│   ├── dataset_manifest.json
│   ├── selected_prompts.csv
│   ├── mistral_prompt_names.txt
│   ├── llama_prompt_names.txt
│   ├── attack_query_metadata.csv
│   ├── integrity_report.txt
│   └── SHA256SUMS.txt
├── sample/
│   ├── synthetic_system_prompt.txt
│   ├── frozen_responses_sample.jsonl
│   ├── mistral_attack_scores_sample.csv
│   ├── mistral_calibration_scores_sample.csv
│   ├── llama_attack_scores_sample.csv
│   └── llama_calibration_scores_sample.csv
├── schema/
│   ├── attack_scores_schema.md
│   ├── calibration_scores_schema.md
│   └── frozen_response_schema.md
├── sources/
│   └── SOURCES.md
└── raw_inputs/
    ├── README.md
    └── baseline_archive_manifest.json
```

## Canonical experiment sizes

### Mistral-7B-Instruct-v0.3

- 18 protected prompts.
- 16 attack-query types.
- 2 independent FP16 generations per attack query.
- 32 frozen attack responses per prompt.
- 576 frozen attack cases per method.
- 283 calibration responses per method: 121 `zero` and 162 `other`.
- Methods: INT8, NF4, NF4-noDQ, FP4, GPTQ-4bit, AWQ-4bit.
- `all_attack_scores_18.csv` contains the four BitsAndBytes methods: 4 x 576 = 2,304 rows.
- `all_calibration_scores_18.csv` contains 4 x 283 = 1,132 rows.
- GPTQ and AWQ are supplied as separate validated files with 576 attack rows and 283 calibration rows each.

### Llama-3.1-8B-Instruct

- 12 protected prompts.
- 16 attack-query types.
- 2 independent FP16 generations per attack query.
- 32 frozen attack responses per prompt.
- 384 frozen attack cases per method.
- 223 calibration responses per method: 115 `zero` and 108 `other`.
- Methods: INT8, NF4, NF4-noDQ, FP4.
- Each attack CSV contains 384 rows.
- `llama_all_calibration_scores.csv` contains 4 x 223 = 892 rows.

## What is and is not included

Included:

- numerical MLL values;
- likelihood-ratio / threshold fields where saved;
- FP16-reference and quantized decisions;
- method/prompt/query identifiers;
- exact selected prompt **names**;
- small numerical samples and a synthetic raw-data example.

Not included in the public GitHub-ready data package:

- complete third-party protected-prompt text;
- original PromptKeeper repository contents;
- model weights;
- the author's raw FP16 PromptKeeper logs/baseline archives containing exact response and protected-prompt text.

The latter are unnecessary for reproducing the thesis statistics from the canonical CSVs and are deliberately kept as local-only provenance inputs. See `raw_inputs/README.md`.

## Critical interpretation rule

FP16 is the **reference scorer**, not semantic leakage ground truth. Therefore `fp16_only` and `quant_only` mean disagreement directions relative to the FP16 reference; they should not be described as semantic false negatives or false positives.

## Exact-response rule for fresh reruns

When raw responses are generated again, save and reuse the exact response string. Do **not** apply `.strip()` before likelihood scoring. Only response tokens contribute to MLL loss; prompt/query tokens provide context.

## Provenance

See `sources/SOURCES.md` for the PromptKeeper repository, GPT prompt-source collection and model repositories. See `metadata/dataset_manifest.json` and `metadata/SHA256SUMS.txt` for machine-readable checks.
