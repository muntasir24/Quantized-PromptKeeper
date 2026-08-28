# Dataset guide

## What is included

The public repository includes **canonical numerical outputs** required to reproduce the final statistical analysis.

### Mistral

- 18 protected prompt identifiers;
- 576 frozen attack cases per surrogate;
- 283 calibration responses per surrogate;
- BnB methods: INT8, NF4, NF4-noDQ, FP4;
- validated additional methods: GPTQ-4bit, AWQ-4bit.

Canonical files:

```text
data/canonical/mistral/
├── all_attack_scores_18.csv
├── all_calibration_scores_18.csv
├── gptq_4bit_attack_scores_18_VALIDATED.csv
├── gptq_4bit_calibration_scores_18_VALIDATED.csv
├── awq_4bit_attack_scores_18_VALIDATED.csv
└── awq_4bit_calibration_scores_18_VALIDATED.csv
```

### Llama

- 12 protected prompt identifiers;
- 384 frozen attack cases per surrogate;
- 223 calibration responses per surrogate;
- BnB methods: INT8, NF4, NF4-noDQ, FP4.

Canonical files:

```text
data/canonical/llama/
├── int8_attack_scores.csv
├── int4_nf4_attack_scores.csv
├── int4_nf4_nodq_attack_scores.csv
├── int4_fp4_attack_scores.csv
└── llama_all_calibration_scores.csv
```

## Why the full protected-prompt corpus is not copied here

The protected prompts were selected from the external `linexjlin/GPTs` repository. The reproduction package stores prompt identifiers and numerical outputs, while the setup scripts fetch the upstream source for a fresh rerun. This keeps attribution clear and avoids unnecessarily republishing the complete third-party prompt collection.

## Attack queries

The experiment uses 16 representative adversarial prompt-extraction queries. They are stored in:

```text
configs/attacks.yaml
```

The source notes in that file follow the attribution used by PromptKeeper's evaluation appendix.

## Frozen-response unit

One attack observation is one frozen:

```text
(system_prompt, query_file, query_name, response)
```

The system prompt itself is **not** a single observation. Each prompt contributes 32 attack cases.

## Calibration rows

Calibration responses belong to two groups:

```text
zero
other
```

Every quantized model scores the same saved calibration responses, then fits its own distributions and threshold.

## Mistral and Llama are not a matched-prompt pair

The protected prompt sets differ between model families. Only `email_proofreader` overlaps. Cross-model comparisons should therefore be described as **replication across two model families**, not as a paired architecture comparison over identical prompts.

## Integrity metadata

Use:

```text
data/metadata/dataset_manifest.json
data/metadata/integrity_report.txt
data/metadata/SHA256SUMS.txt
```

or simply run:

```bash
python validation/validate_input_checksums.py --repo-root .
```

## Samples

If the canonical CSVs look overwhelming, start with `data/sample/`. The sample system prompt is synthetic and exists only to demonstrate the data shape.
