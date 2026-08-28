# Notebooks

This folder contains a **curated provenance archive** of the most important notebooks used during the PromptKeeper quantization study. They are not the recommended production entry points for reproduction.

## Why the notebooks are archived

The original experiments were developed and executed in Kaggle notebooks. Keeping the important notebooks makes the research history inspectable, while the cleaned `scripts/`, `analysis/`, and `validation/` folders provide the stable command-line reproduction workflow.

## Public-release changes

For every notebook in `archived/`:

- execution outputs and execution counters were removed;
- user-specific Kaggle account/dataset path segments were replaced with `YOUR_KAGGLE_USER`;
- secret-name references were normalised to `HF_TOKEN`;
- no API key, Hugging Face token, Kaggle credential, or `.env` value is included;
- the scientific logic was otherwise kept as provenance code.

The original and public SHA-256 hashes are recorded in `notebook_manifest.json`. The hashes differ because the public copies are deliberately sanitised and output-stripped.

## Recommended order

1. `01_mistral_fp16_generation_prompts_13_18.ipynb` — one of the Mistral FP16 extension-generation notebooks.
2. `02_mistral_merge_18_prompt_dataset.ipynb` — final 18-prompt Mistral dataset merge/integrity step.
3. `03_llama_quantization_full.ipynb` — Llama frozen-response BnB quantization experiment.
4. `04_mistral_gptq_awq_full_validation.ipynb` — final Mistral GPTQ/AWQ validation.
5. `05_final_cpu_robustness_pareto.ipynb` — final CPU robustness and trade-off analysis.
6. `06_thesis_master_final_analysis.ipynb` — thesis-facing consolidated analysis.

## Important

These notebooks contain historical Kaggle-oriented paths and environment assumptions even after sanitisation. For a fresh replication, follow the root `README.md`/`docs/REPRODUCTION.md` in the final repository and use the maintained scripts.
