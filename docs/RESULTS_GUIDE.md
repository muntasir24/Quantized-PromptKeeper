# Results guide

## Expected vs reproduced vs generated

The repository uses three result concepts.

### `results/expected/`

Frozen reference outputs from the final thesis analysis. Do not overwrite them during ordinary reproduction.

### `results/reproduced/`

Outputs created when you rerun the CPU analysis over the archived canonical data.

### `results/generated/`

Recommended location for fresh GPU experiment outputs.

## First files to inspect

```text
results/expected/tables/THESIS_HEADLINE_RESULTS.csv
results/expected/tables/TABLE_CORE_PRESERVATION_SUMMARY.csv
results/expected/tables/TABLE_WITHIN_PROMPT_RANK_FIDELITY.csv
results/expected/tables/TABLE_DECISION_PRESERVATION.csv
results/expected/tables/FINAL_TABLE_PRESERVATION_VS_MEMORY.csv
```

## How to compare your CPU reproduction

Run:

```bash
python analysis/run_all.py --repo-root .
```

Then compare:

```text
results/reproduced/analysis/tables/
```

with:

```text
results/expected/tables/
```

The validation suite automates key comparisons:

```bash
python validation/final_audit.py --repo-root . --full
```

## What counts as a successful reproduction?

For the archived canonical dataset:

- case counts and identifiers must align;
- reconstructed decisions must match exactly;
- deterministic numerical tables should match within small floating-point tolerance;
- bootstrapped results should reproduce under the frozen seed/procedure;
- figure pixels can vary with plotting/font versions;
- VRAM measured on another runtime can vary.

See `comparison_tolerances.json` for machine-readable guidance.

## How to interpret the main result

INT8 has the lowest MLL error and highest observed decision agreement in both model families among the shared BnB configurations, while four-bit methods reduce loaded VRAM more strongly.

The appropriate conclusion is therefore a **fidelity–memory trade-off**, not that one method is universally best.

## Directional disagreements

Use counts and denominators, especially for Llama's smaller FP16-negative group. Do not relabel reference disagreements as semantic false-positive/false-negative outcomes.
