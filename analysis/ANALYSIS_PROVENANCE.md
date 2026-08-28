# Analysis provenance

The code in this directory is a cleaned, repository-oriented reconstruction of the author's executed thesis analysis notebooks. It is not a replacement experiment with newly invented metrics.

## Source lineage

The cleaned modules were reconstructed from the executed analysis workflow that contained:

- canonical Mistral and Llama frozen-response score consolidation;
- surrogate-specific Gaussian calibration and Brent threshold reconstruction;
- MLL preservation summaries;
- within-prompt Spearman MLL/log-LR ranking analysis;
- prompt-cluster bootstrap confidence intervals;
- decision-boundary margin/headroom/directional-push analysis;
- corrected FP16 leave-one-calibration-response-out threshold sensitivity;
- fidelity-memory synthesis.

The public repository version separates those notebook cells into focused scripts and replaces Kaggle absolute paths with repository-relative paths.

## Deliberate clean-ups

The following are presentation/engineering clean-ups, not statistical changes:

- no Kaggle-specific input paths;
- no notebook display calls;
- no pandas `df.mode` attribute access (always `df["mode"]`);
- neutral boundary labels such as `lower push` / `higher push toward boundary` instead of semantic `safe` / `dangerous` labels;
- the Llama boundary overview uses a 3+2 centred panel layout rather than a 2+2+1 layout with an empty quadrant;
- panel titles use `disagreements` rather than `flips` where appropriate;
- the final calibration figure uses the corrected deterministic FP16 LOO min-max range.

## Numerical threshold solver

The original PromptKeeper hypothesis test is retained. The study replaced the unstable initial root-solving route with a bracketed Brent solve in log-likelihood-ratio space. This is a numerical stabilisation of the same Gaussian likelihood-ratio threshold equation, not a new detector.

## Reproducibility status

The cleaned analysis was checked against the supplied canonical experimental CSVs. The reconstruction gates recover all saved quantized decisions and saved log-LR/threshold values to numerical precision where those values are present in the source files.
