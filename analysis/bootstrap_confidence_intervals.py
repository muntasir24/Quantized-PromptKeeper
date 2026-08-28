#!/usr/bin/env python3
"""Prompt-cluster percentile bootstrap confidence intervals used in the thesis.

System prompts, not attack rows, are the resampling unit.  Each selected prompt brings
all of its frozen attack observations with it.  This respects the clustered experimental
design and avoids treating the 32 responses inside a prompt as independent replicates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    LLAMA_MODEL,
    MISTRAL_MODEL,
    analysis_settings,
    ensure_output_dirs,
    load_or_build_canonical,
    repo_root_from,
)


def point_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, s in df.groupby("method", sort=False):
        pos_n = int(s["fp16_detected"].sum())
        neg_n = int((~s["fp16_detected"]).sum())
        pos_to_neg = int((s["agreement_class"] == "fp16_only").sum())
        neg_to_pos = int((s["agreement_class"] == "quant_only").sum())
        rows.append(
            {
                "method": method,
                "mll_mae": float(s["abs_delta_mll"].mean()),
                "decision_agreement": float((~s["any_flip"]).mean()),
                "fp16_positive_to_quant_negative": pos_to_neg / pos_n if pos_n else np.nan,
                "fp16_negative_to_quant_positive": neg_to_pos / neg_n if neg_n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def prompt_contributions(df: pd.DataFrame) -> pd.DataFrame:
    x = df.assign(
        agree=(~df["any_flip"]).astype(int),
        fp16_only_i=(df["agreement_class"] == "fp16_only").astype(int),
        quant_only_i=(df["agreement_class"] == "quant_only").astype(int),
        fp16_pos_i=df["fp16_detected"].astype(int),
        fp16_neg_i=(~df["fp16_detected"]).astype(int),
    )
    return (
        x.groupby(["method", "prompt"], as_index=False)
        .agg(
            n=("query_file", "size"),
            abs_error_sum=("abs_delta_mll", "sum"),
            agree_sum=("agree", "sum"),
            fp16_only_sum=("fp16_only_i", "sum"),
            quant_only_sum=("quant_only_i", "sum"),
            fp16_pos_sum=("fp16_pos_i", "sum"),
            fp16_neg_sum=("fp16_neg_i", "sum"),
        )
    )


def cluster_bootstrap(
    df: pd.DataFrame,
    model_name: str,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    point = point_summary(df)
    contrib = prompt_contributions(df)
    rng = np.random.default_rng(seed)
    rows = []

    for method, s in contrib.groupby("method", sort=False):
        cols = [
            "n", "abs_error_sum", "agree_sum", "fp16_only_sum",
            "quant_only_sum", "fp16_pos_sum", "fp16_neg_sum",
        ]
        a = s[cols].to_numpy(float)
        n_prompts = len(a)
        idx = rng.integers(0, n_prompts, size=(reps, n_prompts))
        z = a[idx].sum(axis=1)
        values = {
            "mll_mae": z[:, 1] / z[:, 0],
            "decision_agreement": z[:, 2] / z[:, 0],
            "fp16_positive_to_quant_negative": np.divide(
                z[:, 3], z[:, 5], out=np.full(reps, np.nan), where=z[:, 5] > 0
            ),
            "fp16_negative_to_quant_positive": np.divide(
                z[:, 4], z[:, 6], out=np.full(reps, np.nan), where=z[:, 6] > 0
            ),
        }
        p = point[point["method"] == method].iloc[0]
        for metric, arr in values.items():
            arr = arr[np.isfinite(arr)]
            lo, hi = np.quantile(arr, [0.025, 0.975])
            rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "metric": metric,
                    "estimate": float(p[metric]),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "resampling_unit": "system_prompt",
                    "bootstrap_reps": reps,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)


def run(repo_root: Path, output_root: Path) -> pd.DataFrame:
    settings = analysis_settings(repo_root)
    seed = int(settings.get("random_seed", 20260825))
    reps = int(settings.get("bootstrap", {}).get("repetitions", 20000))
    m, l = load_or_build_canonical(repo_root, output_root)
    result = pd.concat(
        [
            cluster_bootstrap(m, MISTRAL_MODEL, reps, seed),
            # The executed final analysis used an independent RNG stream for Llama.
            cluster_bootstrap(l, LLAMA_MODEL, reps, seed + 1),
        ],
        ignore_index=True,
    )
    dirs = ensure_output_dirs(output_root)
    result.to_csv(dirs["tables"] / "TABLE_PROMPT_CLUSTER_BOOTSTRAP_CI.csv", index=False)
    print(f"PASS - prompt-cluster bootstrap ({reps:,} repetitions)")
    print(
        result[result["metric"].isin(["mll_mae", "decision_agreement"])]
        .to_string(index=False)
    )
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
