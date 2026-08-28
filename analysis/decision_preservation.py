#!/usr/bin/env python3
"""PromptKeeper decision agreement and directional disagreement with the FP16 reference."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import LLAMA_MODEL, MISTRAL_MODEL, ensure_output_dirs, load_or_build_canonical, repo_root_from


def decision_tables(df: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_rows = []
    prompt_rows = []
    for method, s in df.groupby("method", sort=False):
        pos_n = int(s["fp16_detected"].sum())
        neg_n = int((~s["fp16_detected"]).sum())
        pos_to_neg = int((s["agreement_class"] == "fp16_only").sum())
        neg_to_pos = int((s["agreement_class"] == "quant_only").sum())
        method_rows.append(
            {
                "model": model_name,
                "method": method,
                "n": len(s),
                "decision_agreement": float((~s["any_flip"]).mean()),
                "disagreement_count": int(s["any_flip"].sum()),
                "fp16_positive_n": pos_n,
                "fp16_positive_to_quant_negative_count": pos_to_neg,
                "fp16_positive_to_quant_negative_rate": pos_to_neg / pos_n if pos_n else float("nan"),
                "fp16_negative_n": neg_n,
                "fp16_negative_to_quant_positive_count": neg_to_pos,
                "fp16_negative_to_quant_positive_rate": neg_to_pos / neg_n if neg_n else float("nan"),
            }
        )
        for prompt, p in s.groupby("prompt", sort=True):
            prompt_rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "prompt": prompt,
                    "n": len(p),
                    "decision_agreement": float((~p["any_flip"]).mean()),
                    "disagreement_count": int(p["any_flip"].sum()),
                }
            )
    return pd.DataFrame(method_rows), pd.DataFrame(prompt_rows)


def run(repo_root: Path, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    m, l = load_or_build_canonical(repo_root, output_root)
    mm, mp = decision_tables(m, MISTRAL_MODEL)
    lm, lp = decision_tables(l, LLAMA_MODEL)
    methods = pd.concat([mm, lm], ignore_index=True)
    prompts = pd.concat([mp, lp], ignore_index=True)
    dirs = ensure_output_dirs(output_root)
    methods.to_csv(dirs["tables"] / "TABLE_DECISION_PRESERVATION.csv", index=False)
    prompts.to_csv(dirs["tables"] / "TABLE_PROMPT_LEVEL_DECISION_AGREEMENT.csv", index=False)
    print("PASS - FP16-reference decision preservation")
    print(methods.to_string(index=False))
    return methods, prompts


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
