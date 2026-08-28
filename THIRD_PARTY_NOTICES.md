# Third-party notices

The MIT licence in this repository applies to the original reproduction code/documentation authored for this package. It does **not** replace the licences, terms or rights of third-party repositories, models, datasets or papers.

## PromptKeeper

- Repository: `https://github.com/SamuelGong/PromptKeeper`
- Used as the research foundation and upstream implementation.
- This repository clones a pinned upstream revision at reproduction time instead of vendoring the complete project.

At packaging time, no root licence file was identified in the inspected PromptKeeper checkout. Users should inspect the current upstream repository and comply with its terms before reuse or redistribution.

## Protected-prompt source

- Repository: `https://github.com/linexjlin/GPTs`
- Used as the source collection from which protected prompt identifiers were selected.

The complete prompt text collection is not republished in this reproducibility package. Fetching is performed separately by the reproduction scripts. Users are responsible for upstream terms and applicable rights.

## Model repositories

- `mistralai/Mistral-7B-Instruct-v0.3`
- `meta-llama/Llama-3.1-8B-Instruct`
- `RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit`
- `solidrust/Mistral-7B-Instruct-v0.3-AWQ`

Model weights are not included. Each model/checkpoint remains subject to its own licence/terms. Llama access can be gated.

## Python libraries

The repository depends on open-source packages including PyTorch, Transformers, Accelerate, BitsAndBytes, SciPy, NumPy, pandas, Matplotlib, PyYAML and GPTQModel. Consult the packages' own licence files and project pages for their current terms.

## Academic attribution

The adversarial query set follows PromptKeeper's evaluation, whose appendix attributes individual query families to earlier prompt-injection/prompt-extraction work. See `data/sources/SOURCES.md` and the thesis bibliography for academic citations.
