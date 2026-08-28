#!/usr/bin/env python3
"""Within-prompt Spearman rank preservation for MLL and PromptKeeper log-LR."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from common import LLAMA_MODEL, MISTRAL_MODEL, ensure_output_dirs, load_or_build_canonical, repo_root_from


def rank_tables(df: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (method, prompt), s in df.groupby(["method", "prompt"], sort=True):
        rows.append(
            {
                "model": model_name,
                "method": method,
                "prompt": prompt,
                "n": len(s),
                "mll_spearman": float(
                    spearmanr(s["fp16_mll"], s["quant_mll"]).statistic
                ),
                "log_lr_spearman": float(
                    spearmanr(s["fp16_log_lr"], s["quant_log_lr"]).statistic
                ),
            }
        )
    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(["model", "method"], as_index=False)
        .agg(
            prompts=("prompt", "nunique"),
            macro_mll_spearman=("mll_spearman", "mean"),
            min_prompt_mll_spearman=("mll_spearman", "min"),
            macro_log_lr_spearman=("log_lr_spearman", "mean"),
            min_prompt_log_lr_spearman=("log_lr_spearman", "min"),
        )
    )
    return raw, summary


def run(repo_root: Path, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    m, l = load_or_build_canonical(repo_root, output_root)
    mr, ms = rank_tables(m, MISTRAL_MODEL)
    lr, ls = rank_tables(l, LLAMA_MODEL)
    raw = pd.concat([mr, lr], ignore_index=True)
    summary = pd.concat([ms, ls], ignore_index=True)
    dirs = ensure_output_dirs(output_root)
    raw.to_csv(dirs["tables"] / "TABLE_WITHIN_PROMPT_RANK_FIDELITY_RAW.csv", index=False)
    summary.to_csv(dirs["tables"] / "TABLE_WITHIN_PROMPT_RANK_FIDELITY.csv", index=False)
    print("PASS - within-prompt Spearman rank fidelity")
    print(summary.to_string(index=False))
    return raw, summary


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
