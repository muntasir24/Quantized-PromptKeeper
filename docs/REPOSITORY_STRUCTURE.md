# Repository structure

The repository is deliberately split into **configuration**, **data**, **experiment execution**, **analysis**, **validation**, and **provenance**. This keeps expensive GPU work separate from cheap CPU analysis.

```text
.
├── configs/              exact experimental constants and prompt lists
├── data/                 canonical numerical data, metadata, samples and sources
├── scripts/              GPU/data-generation reproduction pipeline
├── analysis/             CPU-only final statistical analysis
├── validation/           integrity and result-reconstruction gates
├── tests/                fast automated tests
├── notebooks/            curated historical notebooks for provenance
├── results/              expected outputs + generated/reproduced work directories
├── docs/                 human-readable documentation
├── assets/               README graphics
└── .github/              continuous integration and contribution templates
```

## `configs/`

This is the experiment's **single source of truth for design constants**.

Important files:

- `experiment.yaml` — global PromptKeeper and frozen-response rules;
- `mistral.yaml` — exact model, 18 prompt IDs and surrogate list;
- `llama.yaml` — exact model, 12 prompt IDs and surrogate list;
- `quantization.yaml` — BnB/GPTQ/AWQ definitions;
- `attacks.yaml` — 16 adversarial queries;
- `analysis.yaml` — bootstrap and metric definitions;
- `paths.example.yaml` — local-path template.

Do not place secrets in configuration files.

## `data/`

### `data/canonical/`

The archived numerical experiment outputs used for exact thesis analysis reproduction. These files contain MLLs, thresholds, decisions and identifiers—not a redistribution of the full protected-prompt collection.

### `data/metadata/`

Prompt names, dataset manifests, integrity reports and SHA-256 checksums.

### `data/sample/`

Small files designed for a beginner to inspect without opening the full CSVs.

### `data/schema/`

Human-readable column definitions.

### `data/sources/`

Attribution and upstream links.

### `data/raw_inputs/`

Provenance describing raw author-side archives. The public repository intentionally avoids dumping complete third-party prompt text.

## `scripts/`

### `scripts/common/`

Reusable implementation of:

- exact PromptKeeper log parsing;
- chat prompt formatting;
- response-token-only MLL scoring;
- Gaussian fitting;
- log likelihood-ratio calculation;
- stable threshold solving;
- BitsAndBytes configuration;
- GPU memory cleanup/snapshots.

### `scripts/00_setup/`

Clones the pinned PromptKeeper revision, applies the study patch and verifies it.

### `scripts/01_dataset/`

Fetches the prompt source, resolves authoritative prompt sets, creates adversarial query files and prepares PromptKeeper inputs.

### `scripts/02_fp16_baseline/`

Runs FP16 PromptKeeper, extracts exact frozen response/calibration text and validates MLL reconstruction.

### `scripts/03_quantized_scoring/`

Runs checkpointed BnB rescoring and validated Mistral GPTQ/AWQ rescoring.

## `analysis/`

The final modular CPU analysis. `analysis/run_all.py` is the recommended entry point.

It produces:

- canonical reconstructed tables;
- MLL fidelity;
- within-prompt Spearman fidelity;
- decision preservation;
- 20k prompt-cluster bootstrap intervals;
- boundary diagnostics;
- calibration LOO sensitivity;
- fidelity–VRAM trade-off;
- final figures.

## `validation/`

Strict gates for the archived public dataset. `validation/final_audit.py` is the main entry point.

## `tests/`

Fast pytest tests suitable for local use and GitHub Actions.

## `notebooks/archived/`

Curated historical Kaggle notebooks. They are evidence of the original workflow, not the recommended modular execution path.

## `results/`

### `results/expected/`

Frozen reference outputs from the final tested analysis.

### `results/reproduced/`

Created by CPU analysis and ignored by Git.

### `results/generated/`

Recommended destination for fresh GPU experiment outputs and ignored by Git.

## `docs/`

Beginner and researcher documentation. Start with:

1. `BEGINNER_GUIDE.md`
2. `REPRODUCTION.md`
3. `METRICS.md`
4. `RESULTS_GUIDE.md`

## `.github/`

CI and issue templates. The workflow runs lightweight CPU checks only; it does not attempt to download large models or run GPU experiments.
