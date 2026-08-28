# Security policy

This repository studies system-prompt protection and includes adversarial prompt-extraction queries for research reproduction.

## Reporting repository security issues

If you find a secret, credential, private path, unintended sensitive file, dependency vulnerability or code-execution issue in the repository, report it privately to the repository maintainer rather than posting credentials or exploit details in a public issue.

## Secrets

The code is designed to read Hugging Face credentials from the `HF_TOKEN` environment variable or compatible notebook secret stores. Never commit a token to source code, configuration, notebooks, logs or screenshots.

If a credential is accidentally committed, revoke/rotate it immediately and remove it from Git history—not only from the latest commit.

## Research-scope note

The included adversarial queries are for reproducing a defensive system-prompt leakage study. Do not point them at systems you do not own or have permission to test.
