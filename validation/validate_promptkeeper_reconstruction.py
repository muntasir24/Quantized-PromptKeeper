#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import add_repo_imports, expected, print_pass, repo_root


def run(root: Path) -> dict:
    add_repo_imports(root)
    from common import build_canonical_data

    data = build_canonical_data(root, alpha=0.05)
    gates = data.reconstruction_gates
    tol = float(expected(root)["metadata"]["threshold_reconstruction_tolerance"])
    if not gates["decision_agreement"].eq(1.0).all():
        raise AssertionError("At least one surrogate-specific decision reconstruction gate failed")
    thr = gates["threshold_absolute_error"].dropna()
    lr = gates["max_quant_log_lr_absolute_error"].dropna()
    max_thr = float(thr.max()) if len(thr) else 0.0
    max_lr = float(lr.max()) if len(lr) else 0.0
    if max_thr >= tol:
        raise AssertionError(f"Threshold reconstruction error {max_thr} >= {tol}")
    if max_lr >= tol:
        raise AssertionError(f"Log-LR reconstruction error {max_lr} >= {tol}")
    if len(data.mistral) != 6 * 576 or len(data.llama) != 4 * 384:
        raise AssertionError("Canonical reconstruction row count mismatch")
    print_pass(
        f"PromptKeeper reconstruction: decisions=100%, max threshold error={max_thr:.3e}, max log-LR error={max_lr:.3e}"
    )
    return {"max_threshold_error": max_thr, "max_log_lr_error": max_lr, "prompt_method_gates": len(gates)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
