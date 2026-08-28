# Publish this repository on GitHub

This guide is written for the repository owner **`muntasir24`** and uses the final repository name:

```text
quantized-promptkeeper-system-prompt-protection
```

Final repository URL:

```text
https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection
```

## Recommended method: Git from your computer

### 1. Create an empty GitHub repository

Open GitHub and create a new repository named:

```text
quantized-promptkeeper-system-prompt-protection
```

Recommended settings:

- Visibility: **Public** if you want the reproducibility package to be openly available.
- Do **not** add a README from GitHub.
- Do **not** add a `.gitignore` from GitHub.
- Do **not** add a licence from GitHub.

Those files are already included in this package.

### 2. Extract the final ZIP

Extract:

```text
quantized-promptkeeper-system-prompt-protection.zip
```

Open a terminal inside the extracted `quantized-promptkeeper-system-prompt-protection` folder.

### 3. Verify the package before the first commit

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
python validation/final_audit.py --repo-root .
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Create the Git history and push

```bash
git init
git add .
git commit -m "Initial reproducible research release"
git branch -M main
git remote add origin https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection.git
git push -u origin main
```

If Git asks you to configure your identity first:

```bash
git config --global user.name "Your Name"
git config --global user.email "YOUR_GITHUB_EMAIL"
```

Use the name/email you want associated with your commits.

## 5. Check GitHub Actions

After the push, open:

```text
https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection/actions
```

The included CPU reproducibility workflow should automatically:

1. install the CPU requirements;
2. run the pytest suite;
3. run the fast reproducibility audit;
4. reproduce the CPU analysis tables.

A green workflow is a useful public signal that the repository is internally reproducible.

## 6. Add useful repository metadata

On the GitHub repository page, edit **About** and consider:

**Description**

```text
Reproducibility package for evaluating quantized LLMs as memory-efficient PromptKeeper likelihood surrogates.
```

**Topics**

```text
promptkeeper
system-prompt-security
llm-security
llm-quantization
mistral
llama
bitsandbytes
gptq
awq
reproducible-research
```

## 7. Create the first release

After checking the repository, create a version tag:

```bash
git tag -a v1.0.0 -m "Initial reproducibility release"
git push origin v1.0.0
```

Then use **GitHub → Releases → Draft a new release**, select `v1.0.0`, and describe it as the initial reproducibility package.

## 8. Optional research-archive step

If you later archive the GitHub release with a research repository such as Zenodo and receive a DOI, add that DOI to `CITATION.cff` and the README **only after the DOI exists**. Do not invent or pre-fill a DOI.

## What not to upload

The repository `.gitignore` already excludes the common risky/generated files. Still, manually verify that you are not adding:

- Hugging Face tokens;
- Kaggle secrets;
- `.env` files containing credentials;
- downloaded model weights;
- raw private archives;
- `third_party/` checkouts;
- `results/generated/` and `results/reproduced/` outputs;
- `.venv/`, `__pycache__/`, or `.pytest_cache/`.

Before pushing, this command is useful:

```bash
git status
```

Read the staged-file list before the first commit.

## If `origin` already exists

If you accidentally added the wrong remote:

```bash
git remote -v
git remote set-url origin https://github.com/muntasir24/quantized-promptkeeper-system-prompt-protection.git
```

Then push again:

```bash
git push -u origin main
```

## Recommended first public checks

Once the repository is live, verify:

- the animated SVG renders in the README;
- the CI badge becomes green after Actions completes;
- `CITATION.cff` enables GitHub's **Cite this repository** option;
- links in the README work;
- `results/expected/` is visible;
- no secret or private raw dataset has been committed.
