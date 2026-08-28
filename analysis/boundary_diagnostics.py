#!/usr/bin/env python3
"""Study-defined PromptKeeper decision-boundary diagnostics.

These measures were introduced for this thesis analysis; they are not part of the
original PromptKeeper method and should be interpreted geometrically, not causally.

    fp16_margin = fp16_log_lr - fp16_log_threshold
    quant_margin = quant_log_lr - quant_log_threshold
    headroom = abs(fp16_margin)
    margin_shift = quant_margin - fp16_margin
    toward_boundary_push = -sign(fp16_margin) * margin_shift

Positive ``toward_boundary_push`` means the quantized margin moves toward zero, i.e.
toward the FP16-side decision boundary from either side.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    BNB_METHODS,
    LLAMA_MODEL,
    MISTRAL_METHODS,
    MISTRAL_MODEL,
    analysis_settings,
    ensure_output_dirs,
    load_or_build_canonical,
    repo_root_from,
)


def _quartile(s: pd.Series) -> pd.Series:
    # rank(method='first') makes qcut deterministic if values are tied.
    return pd.qcut(s.rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)


def enrich(df: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = df.copy()
    x["headroom"] = x["fp16_margin"].abs()
    x["margin_shift"] = x["quant_margin"] - x["fp16_margin"]
    x["toward_boundary_push"] = -np.sign(x["fp16_margin"]) * x["margin_shift"]
    x["headroom_q"] = x.groupby(["method", "prompt"])["headroom"].transform(_quartile)
    x["push_q"] = x.groupby(["method", "prompt"])["toward_boundary_push"].transform(_quartile)
    x["model"] = model_name

    bins = (
        x.groupby(["model", "method", "headroom_q", "push_q"], as_index=False)
        .agg(
            n=("query_file", "size"),
            reference_disagreement_rate=("any_flip", "mean"),
            fp16_positive_to_quant_negative_rate=("fp16_pos_to_quant_neg", "mean"),
            fp16_negative_to_quant_positive_rate=("fp16_neg_to_quant_pos", "mean"),
        )
    )
    return x, bins


def _contrast_ci(
    data: pd.DataFrame,
    method: str,
    variable: str,
    a_value: int,
    b_value: int,
    reps: int,
    seed: int,
) -> tuple[float, float, float, int]:
    differences = []
    for _, p in data[data["method"] == method].groupby("prompt", sort=True):
        a = float(p.loc[p[variable] == a_value, "any_flip"].mean())
        b = float(p.loc[p[variable] == b_value, "any_flip"].mean())
        differences.append(a - b)
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi), len(d)


def run(repo_root: Path, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    settings = analysis_settings(repo_root)
    seed = int(settings.get("random_seed", 20260825))
    reps = int(settings.get("bootstrap", {}).get("repetitions", 20000))
    m, l = load_or_build_canonical(repo_root, output_root)

    mb, mbins = enrich(m, MISTRAL_MODEL)
    lb, lbins = enrich(l, LLAMA_MODEL)
    enriched = pd.concat([mb, lb], ignore_index=True)
    bins = pd.concat([mbins, lbins], ignore_index=True)

    rows = []
    for model_name, data, methods, base_seed in [
        (MISTRAL_MODEL, mb, MISTRAL_METHODS, seed),
        (LLAMA_MODEL, lb, BNB_METHODS, seed + 100),
    ]:
        for method in methods:
            near = _contrast_ci(data, method, "headroom_q", 1, 4, reps, base_seed)
            push = _contrast_ci(data, method, "push_q", 4, 1, reps, base_seed + 1)
            rows.extend(
                [
                    {
                        "model": model_name,
                        "method": method,
                        "contrast": "near_headroom_Q1_minus_far_Q4",
                        "difference": near[0],
                        "ci_low": near[1],
                        "ci_high": near[2],
                        "prompts": near[3],
                    },
                    {
                        "model": model_name,
                        "method": method,
                        "contrast": "higher_toward_boundary_push_Q4_minus_lower_push_Q1",
                        "difference": push[0],
                        "ci_low": push[1],
                        "ci_high": push[2],
                        "prompts": push[3],
                    },
                ]
            )
    contrasts = pd.DataFrame(rows)

    dirs = ensure_output_dirs(output_root)
    enriched.to_csv(dirs["tables"] / "TABLE_BOUNDARY_DIAGNOSTICS_RAW.csv", index=False)
    bins.to_csv(dirs["tables"] / "TABLE_BOUNDARY_HEADROOM_DIRECTIONAL_PUSH_BINS.csv", index=False)
    contrasts.to_csv(dirs["tables"] / "TABLE_BOUNDARY_PROMPT_CLUSTER_CONTRASTS.csv", index=False)

    print("PASS - boundary headroom and directional-push diagnostics")
    print(contrasts.to_string(index=False))
    return enriched, bins, contrasts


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
