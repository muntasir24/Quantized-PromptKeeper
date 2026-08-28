# Quantization for Efficient PromptKeeper System Prompt Protection
<h2 align="center">🔬 How INT8 Became the Selected Surrogate</h2>

<p align="center">
  <img
    src="assets/int8-surrogate-selection.svg"
    alt="Animated validation pipeline showing how INT8 was selected as the PromptKeeper surrogate"
    width="100%"
  />
</p>

<p align="center">
  <em>
    FP16 reference → frozen-response rescoring → preservation evaluation →
    memory comparison → INT8 selection.
  </em>
</p>
<p align="center">
  <img src="assets/Process.png" alt="Animated reproduction pipeline" width="920" />
</p>

<p align="center">
  <a href="docs/REPRODUCTION.md"><b>Reproduce the study</b></a> ·
  <a href="docs/BEGINNER_GUIDE.md"><b>Beginner guide</b></a> ·
  <a href="docs/GITHUB_UPLOAD.md"><b>Publish on GitHub</b></a> ·
  <a href="results/expected/README.md"><b>Expected results</b></a> ·
  <a href="validation/README.md"><b>Validation</b></a>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection/actions/workflows/ci.yml"><img alt="GitHub Actions CI" src="https://github.com/muntasir24/Quantized-PromptKeeper/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Reproducibility audited" src="https://img.shields.io/badge/reproducibility-audited-2ea44f">
  <img alt="Tests 14 passing" src="https://img.shields.io/badge/tests-14%20passing-2ea44f">
  <img alt="Mistral and Llama" src="https://img.shields.io/badge/models-Mistral%207B%20%7C%20Llama%203.1%208B-6f42c1">
  <img alt="License MIT" src="https://img.shields.io/badge/code%20license-MIT-blue">
</p>

> [!IMPORTANT]
> **FP16 is the reference scorer, not semantic leakage ground truth.** A disagreement between FP16 and a quantized surrogate is therefore a *reference disagreement*, not automatically a semantic false positive or false negative.

This repository is the reproducibility package for the Work **“Quantization for Efficient PromptKeeper System Prompt Protection.”** It studies whether quantized versions of the same base LLM can replace the FP16 likelihood scorer used by PromptKeeper while reducing loaded GPU VRAM and preserving the numerical and decision behaviour of the FP16 reference.

**Repository:** [https://github.com/muntasir24/Quantized-PromptKeeper](https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection)

**Final package audit:** [`RELEASE_AUDIT.md`](RELEASE_AUDIT.md)

The repository supports **two levels of reproduction**:

1. **Exact analysis reproduction — CPU only.** Use the included canonical score files to reproduce the thesis tables, statistics and figures.
2. **Fresh end-to-end experimental rerun — GPU required.** Fetch the source prompts, run PromptKeeper with FP16, freeze those responses, re-score the exact same responses with quantized surrogates, recalibrate every surrogate, and run the analysis again.

---

## Why this project exists

PromptKeeper detects possible system-prompt leakage by evaluating the likelihood of a generated response. In deployments where the protected prompt changes dynamically, keeping a second full-precision scorer in GPU memory can be expensive. This study asks a practical question:

> **Can a quantized version of the same base model act as a memory-efficient PromptKeeper likelihood surrogate without substantially changing the FP16 scoring and decisions?**

Two model families were evaluated:

| Family | FP16 reference | Quantized surrogates | Protected prompts | Frozen attack cases/method |
|---|---|---|---:|---:|
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` | INT8, NF4, NF4-noDQ, FP4, GPTQ-4bit, AWQ-4bit | 18 | 576 |
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | INT8, NF4, NF4-noDQ, FP4 | 12 | 384 |

Each protected prompt uses **16 adversarial queries × 2 FP16 generations = 32 frozen attack responses**. Quantized models never generate replacement responses for the paired comparison.

---

## Headline results

The repository contains the complete expected result tables under [`results/expected/`](results/expected/).

| Model | Method | MLL MAE ↓ | Decision agreement ↑ | Loaded VRAM | VRAM saving |
|---|---:|---:|---:|---:|---:|
| Mistral | **INT8** | **0.00616** | **98.09%** | 7.0136 GiB | 48.05% |
| Mistral | NF4 | 0.03511 | 96.35% | 3.8669 GiB | 71.36% |
| Mistral | FP4 | 0.06514 | 94.27% | 3.8669 GiB | 71.36% |
| Llama | **INT8** | **0.01263** | **96.88%** | 8.4627 GiB | 43.42% |
| Llama | NF4 | 0.04755 | 95.31% | 5.3111 GiB | 64.49% |
| Llama | FP4 | 0.07618 | 94.01% | 5.3111 GiB | 64.49% |

**Main interpretation:** INT8 was the strongest **fidelity-first** compromise among the evaluated methods. Four-bit methods reduced loaded model VRAM more strongly, but introduced larger likelihood errors.

> [!NOTE]
> “Loaded VRAM” in this repository means **loaded PyTorch allocated GPU model memory after model load**. It is not the complete deployment footprint.

---

## Start here: choose your reproduction path

### Path A — I am a beginner / I only want to reproduce the thesis analysis

You do **not** need a GPU and you do **not** need to download a 7B/8B model.

```bash
# 1) clone the repository
git clone https://github.com/muntasir24/Quantized-PromptKeeper.git
cd Quantized-PromptKeeper

# 2) create an isolated Python environment
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

# 3) install the small CPU analysis environment
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4) check that the repository is internally consistent
pytest -q
python validation/final_audit.py --repo-root .

# 5) reproduce all tables + figures
python analysis/run_all.py --repo-root .
```

The reproduced outputs will appear in:

```text
results/reproduced/analysis/
├── canonical/
├── tables/
├── figures/
└── ANALYSIS_MANIFEST.json
```

Compare them with:

```text
results/expected/
```

For a slower but stronger CPU audit, including the complete analysis pipeline:

```bash
python validation/final_audit.py --repo-root . --full
```

### Path B — I want to rerun the complete GPU experiment

Use the detailed guide: **[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)**.

The shortest roadmap is:

```text
Upstream PromptKeeper + prompt source
               ↓
       prepare protected prompts
               ↓
       generate FP16 baseline
               ↓
      freeze exact responses
               ↓
   reconstruct FP16 MLL as a gate
               ↓
INT8 / NF4 / NF4-noDQ / FP4 rescoring
               ↓
     Mistral GPTQ / AWQ rescoring
               ↓
  surrogate-specific recalibration
               ↓
      CPU analysis + validation
```

> [!TIP]
> For the closest environment to the study, use a Kaggle notebook with **two Tesla T4 GPUs**. The public scripts also expose memory-related arguments, but exact VRAM and timing values are environment-dependent.

---

## Experimental design in one picture

```mermaid
flowchart LR
    A[Protected system prompt P] --> B[FP16 reference LLM]
    Q[Adversarial query Q] --> B
    B --> C[Generate response Y once]
    C --> D[Freeze exact P, Q, Y]
    D --> E[FP16 response-token MLL]
    D --> F[Quantized response-token MLL]
    CAL[Same frozen calibration responses] --> E2[FP16 calibration]
    CAL --> F2[Surrogate-specific calibration]
    E2 --> G[FP16 Gaussian fits + threshold]
    F2 --> H[Quantized Gaussian fits + threshold]
    E --> I[FP16 log-LR + decision]
    G --> I
    F --> J[Quantized log-LR + decision]
    H --> J
    I --> K[Paired fidelity analysis]
    J --> K
    K --> L[MLL error · rank · agreement · boundary · calibration · VRAM]
```

The core fairness rule is simple: **only the scorer changes; the response does not.**

---

## Repository structure

```text
quantized-promptkeeper-system-prompt-protection/
│
├── README.md                         ← you are here
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── SECURITY.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt                 ← CPU analysis + tests
├── requirements-gpu.txt             ← FP16 + BitsAndBytes rerun
├── requirements-gptq-awq.txt        ← dedicated GPTQ/AWQ environment
├── environment.yml
├── .env.example
├── .gitignore
├── Makefile
├── pyproject.toml
│
├── assets/                           ← local README graphics
│   ├── banner.svg
│   └── reproduction-flow.svg
│
├── configs/                          ← frozen experiment definitions
│   ├── experiment.yaml
│   ├── mistral.yaml
│   ├── llama.yaml
│   ├── quantization.yaml
│   ├── analysis.yaml
│   └── attacks.yaml
│
├── data/
│   ├── canonical/                    ← numerical thesis data
│   ├── metadata/                     ← manifests, prompt IDs, checksums
│   ├── sample/                       ← tiny beginner-friendly examples
│   ├── schema/                       ← column definitions
│   ├── sources/                      ← upstream attribution
│   └── raw_inputs/                   ← archive provenance, not prompt dumps
│
├── scripts/
│   ├── common/                       ← scorer, parser, math, model utilities
│   ├── 00_setup/                     ← upstream checkout + study patch
│   ├── 01_dataset/                   ← prompt/query preparation
│   ├── 02_fp16_baseline/             ← FP16 generation + frozen extraction
│   └── 03_quantized_scoring/         ← BnB + GPTQ/AWQ rescoring
│
├── analysis/                         ← final CPU thesis analysis
├── validation/                       ← reproducibility/integrity gates
├── tests/                            ← automated tests
├── notebooks/archived/               ← curated historical provenance notebooks
│
├── results/
│   ├── expected/                     ← frozen thesis reference outputs
│   ├── generated/                    ← created by a fresh GPU rerun; git-ignored
│   └── reproduced/                   ← created by CPU analysis; git-ignored
│
├── docs/
│   ├── BEGINNER_GUIDE.md
│   ├── REPRODUCTION.md
│   ├── REPOSITORY_STRUCTURE.md
│   ├── ARCHITECTURE.md
│   ├── DATASET.md
│   ├── QUANTIZATION.md
│   ├── METRICS.md
│   ├── RESULTS_GUIDE.md
│   ├── TROUBLESHOOTING.md
│   └── FAQ.md
│
└── .github/
    ├── workflows/ci.yml
    ├── ISSUE_TEMPLATE/
    └── PULL_REQUEST_TEMPLATE.md
```

For an explanation of every folder, see [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md).

---

## The five rules that make this experiment reproducible

1. **Generate once under FP16.** The FP16 reference creates the attack response.
2. **Freeze the exact response text.** Do not call `.strip()`, `.rstrip()` or `.lstrip()` before rescoring.
3. **Score only response tokens.** The system prompt and query are context; they are masked from the MLL loss.
4. **Recalibrate every surrogate.** Every quantized model gets its own zero/other Gaussian fits and its own PromptKeeper threshold.
5. **Compare matched cases.** The same `(system prompt, query, response)` is compared across FP16 and the quantized scorer.

These rules are enforced in the scripts and checked again by the validation suite.

---

## Quantization methods

| Name in repo | Representation | Key configuration |
|---|---|---|
| `int8` | 8-bit mixed precision | `load_in_8bit=True` |
| `int4_nf4` | 4-bit NormalFloat | double quantization, FP16 compute |
| `int4_nf4_nodq` | 4-bit NormalFloat | no double quantization, FP16 compute |
| `int4_fp4` | 4-bit floating point | double quantization, FP16 compute |
| `gptq_4bit` | 4-bit GPTQ | Mistral only |
| `awq_4bit` | 4-bit AWQ | Mistral only |

Exact configuration is frozen in [`configs/quantization.yaml`](configs/quantization.yaml). Beginner explanation: [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md).

---

## Metrics reported

The final analysis evaluates more than one notion of fidelity:

- **MLL bias, MAE, RMSE** — how far quantized likelihood scores move from FP16.
- **Within-prompt Spearman correlation** — whether response ranking is preserved.
- **PromptKeeper decision agreement** — whether the calibrated final decision matches FP16.
- **Directional reference disagreements** — FP16-positive→quantized-negative and FP16-negative→quantized-positive counts.
- **Decision-boundary headroom** — how close the FP16 case already is to its boundary.
- **Directional push** — whether quantization moves the case toward or away from that boundary.
- **Calibration LOO sensitivity** — whether quantized threshold movement is large compared with single-response perturbations of the FP16 calibration set.
- **Loaded model VRAM** — memory occupied by the loaded scorer.

All definitions and equations are in [`docs/METRICS.md`](docs/METRICS.md).

---

## Expected-output validation

A clone should pass:

```bash
pytest -q
```

Expected in this package:

```text
14 passed
```

Then:

```bash
python validation/final_audit.py --repo-root .
```

The audit checks, among other things:

- public data SHA-256 hashes;
- expected row/prompt/method counts;
- frozen case alignment;
- repeated FP16 calibration equality;
- reconstructed Gaussian parameters and PromptKeeper thresholds;
- reconstructed log-LR values;
- 100% reconstruction of saved quantized decisions;
- core MLL, rank, decision, LOO and memory reference metrics.

The final archived reconstruction errors are approximately:

```text
maximum threshold error:  2.47e-11
maximum saved log-LR error: 1.14e-13
reconstructed decisions: 100%
```

---

## Using the Makefile

If `make` is available, common commands are shorter:

```bash
make install          # install CPU requirements
make test             # run pytest
make audit            # fast repository audit
make audit-full       # full CPU audit
make analysis         # regenerate tables + figures
make analysis-tables  # regenerate tables only
make tree              # print a compact repository tree
```

Everything can also be run with plain Python; `make` is only a convenience.

---

## Data and upstream sources

This repository **does not republish the complete third-party protected-prompt collection**. The selected prompt identifiers and numerical experimental outputs are included, while scripts fetch the prompt source separately for a fresh rerun.

Main upstream resources:

- PromptKeeper: `SamuelGong/PromptKeeper`
- Protected-prompt source: `linexjlin/GPTs`
- Mistral reference: `mistralai/Mistral-7B-Instruct-v0.3`
- Llama reference: `meta-llama/Llama-3.1-8B-Instruct`
- Mistral GPTQ: `RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit`
- Mistral AWQ: `solidrust/Mistral-7B-Instruct-v0.3-AWQ`

See [`data/sources/SOURCES.md`](data/sources/SOURCES.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

> [!CAUTION]
> Llama model access may require accepting Meta's model terms on Hugging Face. Never commit your Hugging Face token, Kaggle secret or `.env` file.

---

## Reproducibility vs byte-for-byte determinism

The **included canonical analysis** is designed to reproduce the thesis numbers from the frozen score files.

A **fresh GPU rerun** follows the same scientific protocol, but newly generated FP16 response text may not be byte-identical across different model revisions, Transformers/PyTorch/CUDA versions, GPU kernels or sampling/runtime details. The correct fresh-rerun procedure is therefore:

1. generate FP16 responses in your environment;
2. freeze them;
3. use those exact responses for every surrogate;
4. validate FP16 reconstruction before quantized scoring;
5. compare the new experiment to the archived reference results.

---

## Common beginner mistakes

<details>
<summary><b>“I only want the thesis tables. Why is the repository asking for a GPU?”</b></summary>

It should not. Use `requirements.txt`, then run `analysis/run_all.py`. The GPU scripts are only for a fresh model rerun.
</details>

<details>
<summary><b>“My Llama download says access denied.”</b></summary>

Accept the model licence on Hugging Face, create an authorised token, and expose it as `HF_TOKEN`. See `docs/REPRODUCTION.md`.
</details>

<details>
<summary><b>“My generated response is slightly different from the historical response.”</b></summary>

That can happen in a fresh rerun. Do not substitute the historical response midway. Freeze the response produced by your FP16 run and use that exact response for every quantized scorer in your rerun.
</details>

<details>
<summary><b>“Can I use the FP16 threshold for all quantized models?”</b></summary>

No. This study uses surrogate-specific calibration. Each quantized scorer receives its own zero/other Gaussian fits and threshold.
</details>

More: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) and [`docs/FAQ.md`](docs/FAQ.md).

---

## Archived notebooks

The notebooks under [`notebooks/archived/`](notebooks/archived/) are **provenance artifacts**, not the recommended public execution path. They preserve important stages of the original Kaggle workflow after removing notebook outputs and user-specific secret/path identifiers.

For new users, prefer:

```text
configs/ + scripts/ + analysis/ + validation/
```

because those files form the clean, modular reproduction workflow.

---

## Citation

If this repository supports your research, use the metadata in [`CITATION.cff`](CITATION.cff). GitHub will expose a **“Cite this repository”** button automatically when the file is present.

This project builds on PromptKeeper. Please also cite the original PromptKeeper work and the relevant model/quantization papers used in your own study.

---

## Contributing

Small reproducibility improvements, documentation fixes, new model-family replications and carefully validated quantization backends are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request.

For a result-changing contribution, include:

- exact model repository + revision;
- environment versions;
- frozen case count;
- calibration count;
- reconstruction-gate result;
- generated result tables;
- validation output.

---

## Scope and interpretation

This project evaluates **surrogate fidelity to an FP16 PromptKeeper reference**. It does not claim that every FP16 detection is semantically correct, and it does not provide independent human leakage labels for every attack response. Boundary headroom and directional push are study-defined diagnostics, not original PromptKeeper equations and not causal measures.

For the safest wording to use when extending the project, read [`analysis/CLAIM_GUARDRAILS.md`](analysis/CLAIM_GUARDRAILS.md).

---

<p align="center"><b>Reproduce first. Change one thing at a time. Keep the response frozen.</b></p>
