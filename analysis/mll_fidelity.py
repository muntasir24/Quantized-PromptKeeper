#!/usr/bin/env python3
"""Compute MLL preservation statistics relative to the FP16 reference scorer."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    LLAMA_MODEL,
    MISTRAL_MODEL,
    ensure_output_dirs,
    load_or_build_canonical,
    repo_root_from,
)


def preservation_summary(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    for method, s in df.groupby("method", sort=False):
        fp16_pos_n = int(s["fp16_detected"].sum())
        fp16_neg_n = int((~s["fp16_detected"]).sum())
        fp16_only = int((s["agreement_class"] == "fp16_only").sum())
        quant_only = int((s["agreement_class"] == "quant_only").sum())
        rows.append(
            {
                "model": model_name,
                "method": method,
                "n": len(s),
                "mll_bias": float(s["delta_mll"].mean()),
                "mll_mae": float(s["abs_delta_mll"].mean()),
                "mll_rmse": float(np.sqrt(np.mean(np.square(s["delta_mll"].to_numpy(float))))),
                "decision_agreement": float((~s["any_flip"]).mean()),
                "overall_disagreement": float(s["any_flip"].mean()),
                "fp16_positive_to_quant_negative": (
                    fp16_only / fp16_pos_n if fp16_pos_n else np.nan
                ),
                "fp16_negative_to_quant_positive": (
                    quant_only / fp16_neg_n if fp16_neg_n else np.nan
                ),
                "both_detect": int((s["agreement_class"] == "both_detect").sum()),
                "both_miss": int((s["agreement_class"] == "both_miss").sum()),
                "fp16_only": fp16_only,
                "quant_only": quant_only,
                "fp16_positive_n": fp16_pos_n,
                "fp16_negative_n": fp16_neg_n,
            }
        )
    return pd.DataFrame(rows)


def run(repo_root: Path, output_root: Path) -> pd.DataFrame:
    m, l = load_or_build_canonical(repo_root, output_root)
    result = pd.concat(
        [preservation_summary(m, MISTRAL_MODEL), preservation_summary(l, LLAMA_MODEL)],
        ignore_index=True,
    )
    dirs = ensure_output_dirs(output_root)
    result.to_csv(dirs["tables"] / "TABLE_CORE_PRESERVATION_SUMMARY.csv", index=False)

    print("PASS - MLL fidelity and reference-decision preservation summary")
    print(result[["model", "method", "mll_mae", "mll_rmse", "decision_agreement"]].to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    root = repo_root_from(args.repo_root)
    output = args.output_root or (root / "results" / "reproduced" / "analysis")
    run(root, output)


if __name__ == "__main__":
    main()
