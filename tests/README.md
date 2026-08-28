# Tests

These tests are CPU-only and are intended for local development or continuous integration.

From the repository root:

```bash
pytest -q
```

The normal test suite does **not** load Mistral or Llama and does not require CUDA. It verifies the public data contract, case alignment, PromptKeeper mathematics, reconstruction gates, primary thesis metrics, and documentation guardrails.

For the complete deterministic reproduction check, also run:

```bash
python validation/final_audit.py --repo-root . --full
```

The 20,000-repetition bootstrap is kept out of the ordinary unit-test path so that `pytest` remains practical.
