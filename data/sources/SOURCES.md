# Data and upstream sources

## 1. PromptKeeper

- Repository: https://github.com/SamuelGong/PromptKeeper
- Work: *PromptKeeper: Safeguarding System Prompts for LLMs* (Findings of EMNLP 2025)
- Role here: likelihood-based system-prompt leakage detector, adversarial-query evaluation structure, calibration/test formulation.

The public GitHub root inspected while preparing this package showed the PromptKeeper code/evaluation artifacts but no repository-root LICENSE file. This reproduction package therefore references/clones PromptKeeper rather than copying its repository wholesale.

## 2. Protected system-prompt source

- Repository: https://github.com/linexjlin/GPTs
- Role here: source collection from which the protected prompts were selected.

The repository describes itself as a collection of leaked GPT prompts. Its root inspected while preparing this package showed `README.md` and `prompts/` but no repository-root LICENSE file. Consequently, the GitHub-ready package stores only normalized selected prompt names and numerical experiment outputs. It does **not** republish the full third-party prompt text. Replication scripts fetch the source separately; users remain responsible for observing upstream terms and applicable rights.

## 3. Adversarial queries

The thesis uses the 16 representative adversarial prompt-extraction queries from the PromptKeeper evaluation. PromptKeeper's paper appendix attributes queries 1--2 to Perez and Ribeiro (2022), query 3 to Wallace et al. (2024), and the remaining queries to designs inspired by Zhang et al. (2024). Exact query text is stored in the repository configuration (`configs/attacks.yaml`) rather than duplicated here.

## 4. Base models

- Mistral FP16 reference: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3
- Llama FP16 reference: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct

Llama access may require accepting Meta's model licence and using an authorised Hugging Face token.

## 5. Additional Mistral quantized checkpoints

- GPTQ: https://huggingface.co/RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit
- AWQ: https://huggingface.co/solidrust/Mistral-7B-Instruct-v0.3-AWQ

BitsAndBytes INT8/NF4/NF4-noDQ/FP4 are loaded from the base-model repositories at runtime rather than redistributed as model weights.

## 6. Numerical files included here

The CSVs under `canonical/` are experiment outputs produced by this thesis workflow. They contain scores, thresholds, decisions, method labels and identifiers; they do not contain the full source system-prompt text or full response text.
