# Configuration files

This directory centralises the experiment settings used by the reproducibility code for **Quantization for Efficient PromptKeeper System Prompt Protection**.

The values here reflect the final thesis experiment design:

- Mistral reference: `mistralai/Mistral-7B-Instruct-v0.3`
- Llama reference: `meta-llama/Llama-3.1-8B-Instruct`
- PromptKeeper significance level: `0.05`
- Frozen attack design: 16 attack queries, 2 FP16 generations per query, 32 frozen attack responses per system prompt
- Mistral: 18 prompts, 576 frozen attack cases per method, 283 calibration responses per method
- Llama: 12 prompts, 384 frozen attack cases per method, 223 calibration responses per method
- Final analysis bootstrap: system-prompt cluster bootstrap, 20,000 repetitions, seed `20260825`

`paths.example.yaml` contains placeholders only. Do not commit credentials or machine-specific secrets.
