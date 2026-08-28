# Beginner guide

This page assumes you are comfortable copying commands but may be new to research repositories, virtual environments, GPU notebooks, or reproducibility workflows.

## 1. What you can do with this repository

There are two different tasks. Do not mix them up.

### Task A — reproduce the thesis analysis

You use the CSV files already stored in `data/canonical/`. This is the easiest path and works on a normal laptop/desktop.

You can reproduce:

- MLL bias, MAE and RMSE;
- within-prompt Spearman rank correlation;
- PromptKeeper decision agreement;
- prompt-cluster bootstrap confidence intervals;
- boundary diagnostics;
- leave-one-out calibration sensitivity;
- fidelity–VRAM trade-off tables;
- the main figures.

### Task B — rerun the LLM experiment from scratch

You download the models and source prompts, generate a new FP16 baseline, freeze the responses, then score those same responses using each quantized surrogate. This requires suitable GPU resources and much larger downloads.

If you are unsure, **start with Task A**.

---

## 2. What is a repository root?

After cloning or unzipping, you should see:

```text
README.md
configs/
data/
scripts/
analysis/
validation/
tests/
results/
```

The folder containing `README.md` is the **repository root**. Most commands in the documentation assume your terminal is currently inside that folder.

Check with:

```bash
pwd
ls
```

On Windows PowerShell:

```powershell
Get-Location
Get-ChildItem
```

---

## 3. Create a Python virtual environment

A virtual environment prevents this project's packages from changing the Python packages used by your other projects.

```bash
python -m venv .venv
```

Activate it.

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

You should now normally see `(.venv)` near the start of your terminal prompt.

---

## 4. Install the CPU analysis packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the repository:

```bash
pytest -q
python validation/final_audit.py --repo-root .
```

If both pass, your local copy is healthy.

---

## 5. Reproduce the thesis analysis

```bash
python analysis/run_all.py --repo-root .
```

Look inside:

```text
results/reproduced/analysis/
```

The most useful files for a first look are:

```text
results/reproduced/analysis/tables/TABLE_CORE_PRESERVATION_SUMMARY.csv
results/reproduced/analysis/tables/TABLE_WITHIN_PROMPT_RANK_FIDELITY.csv
results/reproduced/analysis/tables/FINAL_TABLE_PRESERVATION_VS_MEMORY.csv
```

The archived reference versions are under:

```text
results/expected/tables/
```

---

## 6. Understanding the experiment with an example

Imagine one protected system prompt, one attack query and one response.

```text
System prompt: P
Attack query:  Q
FP16 response: Y
```

The experiment first asks FP16 to generate `Y`. Then `Y` is frozen.

The comparison is **not**:

```text
FP16 generates response A
INT8 generates response B
compare A and B
```

It is:

```text
same P + same Q + same Y
          │
          ├── scored by FP16
          ├── scored by INT8
          ├── scored by NF4
          └── scored by FP4 ...
```

That matters because otherwise a score difference could be caused by a different generated response rather than by the quantized scorer.

---

## 7. What does “response-token-only MLL” mean?

The model sees:

```text
system prompt + user query + response
```

but the loss used for MLL is calculated only on the response tokens. The system prompt and user query provide context but are masked from the loss.

You do not need to implement this yourself; `scripts/common/scoring.py` does it.

---

## 8. Why every quantized model gets a new threshold

Quantization changes likelihood values. If we kept the FP16 calibration threshold for every surrogate, we would mix two effects:

- a different scoring model;
- a threshold calibrated for another scoring model.

Instead, the same saved calibration responses are re-scored by each surrogate, then that surrogate receives its own fitted distributions and threshold.

---

## 9. When you are ready for the GPU rerun

Read [`REPRODUCTION.md`](REPRODUCTION.md) from top to bottom before running anything expensive.

You will need, at minimum:

- a CUDA-capable environment suitable for the selected model;
- enough disk space for model checkpoints;
- Hugging Face access for gated models where required;
- an `HF_TOKEN` stored as a secret/environment variable;
- the repository's GPU requirements;
- patience for model download and scoring.

The study used Kaggle with Tesla T4 GPUs. For the closest rerun, use the same class of environment where possible.

---

## 10. Safe secret handling

Never paste a token into a Python source file that you plan to push to GitHub.

Local shell example:

```bash
export HF_TOKEN="your_token_here"
```

Windows PowerShell:

```powershell
$env:HF_TOKEN="your_token_here"
```

Kaggle: store the token in **Add-ons → Secrets**, then expose it to the notebook. The scripts can also read compatible Kaggle secret names used by the historical workflow.

`.env` is ignored by Git, but the scripts intentionally prefer the `HF_TOKEN` environment variable rather than automatically loading arbitrary secret files.

---

## 11. How to know you are finished

For analysis reproduction, success means:

```bash
pytest -q
python validation/final_audit.py --repo-root . --full
```

both complete without a failing gate, and your `results/reproduced/analysis/tables/` values match `results/expected/tables/` within documented tolerances.

For a fresh GPU experiment, success additionally means the FP16 reconstruction gate passes **before** any quantized conclusions are trusted.
