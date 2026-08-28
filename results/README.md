# Results

`expected/` contains the archived thesis reference outputs. Fresh runs should normally write to `results/reproduced/` (created by the analysis pipeline) rather than overwriting these expected files.

Recommended comparison workflow:

```bash
python analysis/run_all.py --repo-root .
python validation/final_audit.py --repo-root .
```

The final audit compares reconstructed quantities against the reference contract while preserving the distinction between deterministic CPU analysis and environment-sensitive GPU memory measurements.
