# Notebook provenance

The public notebook archive is intentionally small. Exploratory notebooks that did not define the final thesis results are omitted.

The included notebooks cover the points that matter for auditability: FP16 data generation/extension, final Mistral dataset construction, Llama quantized rescoring, Mistral GPTQ/AWQ validation, robustness/Pareto analysis, and the final thesis analysis.

The repository's maintained Python modules are the authoritative reproduction interface. The notebooks are preserved so readers can inspect how the final workflow evolved and how the archived Kaggle runs were organised.

No notebook should be interpreted as changing the role of FP16: FP16 is the **reference scorer** used for numerical/decision comparison, not semantic ground truth for whether a response leaked a protected prompt.
