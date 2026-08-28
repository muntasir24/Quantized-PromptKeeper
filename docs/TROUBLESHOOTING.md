# Troubleshooting

## `ModuleNotFoundError`

Make sure your virtual environment is active and install the correct requirement file.

CPU analysis:

```bash
pip install -r requirements.txt
```

FP16/BitsAndBytes GPU rerun:

```bash
pip install -r requirements-gpu.txt
```

GPTQ/AWQ:

```bash
pip install -r requirements-gptq-awq.txt
```

## `CUDA available: False`

The CPU analysis does not require CUDA. Only the GPU experiment needs it.

If you intended a GPU rerun, verify that your notebook/runtime has GPU acceleration enabled and that PyTorch was installed with a compatible CUDA build.

## Llama model returns `401` / `403` / gated repository error

1. Sign in to Hugging Face.
2. Accept the Llama model terms.
3. Create an authorised read token.
4. Export it as `HF_TOKEN` or configure it as a Kaggle secret.

Never commit the token.

## BitsAndBytes load fails

Common causes include incompatible CUDA/PyTorch/BitsAndBytes versions, insufficient GPU memory or an unsupported platform. Start by running:

```bash
python scripts/00_setup/check_environment.py
```

For the closest historical environment, prefer a Linux CUDA notebook/runtime such as Kaggle.

## FP16 reconstruction gate fails

Do **not** continue to quantized scoring.

Check:

- correct model ID/revision;
- exact chat template/tokenizer revision;
- response text was extracted from the correct PromptKeeper log;
- no `.strip()`/`.rstrip()`/`.lstrip()` was applied;
- same PromptKeeper input formatting;
- software/model revision mismatch.

The gate exists precisely to catch these problems.

## Threshold reconstruction fails

Check that each prompt has both `zero` and `other` calibration samples and that no method/prompt subset was accidentally dropped. The repository uses a bracketed Brent solve in log-LR space.

## My Llama selected prompts differ

The historical Llama candidate order depended on filesystem `os.listdir()` order before seed-9 shuffling. The authoritative final prompt list is the explicit list in:

```text
configs/llama.yaml
```

Use that list for reproducing the reported experiment.

## My fresh FP16 responses differ from the historical ones

A fresh rerun can differ across runtime/model/software revisions. That does not invalidate the protocol. Freeze your newly generated FP16 responses and use the exact same new responses for every surrogate in that rerun.

Do not mix historical and fresh cases.

## `pytest` cannot find repository files

Run it from the repository root:

```bash
pytest -q
```

The root should contain `configs/`, `data/`, `analysis/`, `validation/` and `tests/`.

## Analysis figures look different

Font and Matplotlib versions can change layout slightly. The numerical CSVs are authoritative. Check `results/expected/comparison_tolerances.json`.

## VRAM differs from the thesis

VRAM can change with GPU, driver, CUDA, PyTorch, Transformers, allocator state, model revision and device mapping. Ensure you are measuring the same quantity: **allocated model VRAM after load**, summed across used devices where applicable.

## GPTQ/AWQ import conflicts with the BnB environment

Use a separate virtual environment. The validated GPTQ/AWQ stack pins versions in `requirements-gptq-awq.txt` and can conflict with the simpler BnB environment.
