#!/usr/bin/env python3
"""Combine scoring fidelity with the recorded loaded-GPU-VRAM measurements.

The memory metric is *loaded PyTorch allocated GPU model memory after model load*.
It is not a claim about the complete deployment/application footprint.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    BNB_METHODS,
    LLAMA_MODEL,
    METHOD_LABELS,
    MISTRAL_METHODS,
    MISTRAL_MODEL,
    ensure_output_dirs,
    load_or_build_canonical,
    repo_root_from,
)
from mll_fidelity import preservation_summary
from rank_fidelity import rank_tables


METHOD_ORDER = {
    "fp16": 0,
    "int8": 1,
    "int4_nf4": 2,
    "int4_nf4_nodq": 3,
    "int4_fp4": 4,
    "gptq_4bit": 5,
    "awq_4bit": 6,
}


def _fp16_row(model: str, n_attack: int, prompts: int) -> dict:
    return {
        "model": model,
        "method": "fp16",
        "n_attack": n_attack,
        "prompts": prompts,
        "mll_mae": 0.0,
        "mll_rmse": 0.0,
        "macro_mll_spearman": 1.0,
        "decision_agreement": 1.0,
    }


def run(repo_root: Path, output_root: Path) -> pd.DataFrame:
    m, l = load_or_build_canonical(repo_root, output_root)

    m_core = preservation_summary(m, MISTRAL_MODEL)
    l_core = preservation_summary(l, LLAMA_MODEL)
    _, m_rank = rank_tables(m, MISTRAL_MODEL)
    _, l_rank = rank_tables(l, LLAMA_MODEL)

    m_table = m_core.merge(
        m_rank[["model", "method", "prompts", "macro_mll_spearman"]],
        on=["model", "method"],
        how="left",
        validate="one_to_one",
    )
    l_table = l_core.merge(
        l_rank[["model", "method", "prompts", "macro_mll_spearman"]],
        on=["model", "method"],
        how="left",
        validate="one_to_one",
    )

    keep = ["model", "method", "n", "prompts", "mll_mae", "mll_rmse", "macro_mll_spearman", "decision_agreement"]
    m_table = m_table[keep].rename(columns={"n": "n_attack"})
    l_table = l_table[keep].rename(columns={"n": "n_attack"})

    m_table = pd.concat(
        [pd.DataFrame([_fp16_row(MISTRAL_MODEL, 576, 18)]), m_table],
        ignore_index=True,
    )
    l_table = pd.concat(
        [pd.DataFrame([_fp16_row(LLAMA_MODEL, 384, 12)]), l_table],
        ignore_index=True,
    )
    core = pd.concat([l_table, m_table], ignore_index=True)

    vram_file = Path(__file__).resolve().parent / "reference_inputs" / "loaded_vram_measurements.csv"
    if not vram_file.is_file():
        raise FileNotFoundError(f"Missing recorded VRAM input: {vram_file}")
    vram = pd.read_csv(vram_file)

    final = core.merge(
        vram[
            [
                "model",
                "method",
                "loaded_allocated_gib",
                "fp16_loaded_allocated_gib",
                "memory_saving_vs_fp16_pct",
            ]
        ],
        on=["model", "method"],
        how="left",
        validate="one_to_one",
    )
    if final["loaded_allocated_gib"].isna().any():
        missing = final.loc[final["loaded_allocated_gib"].isna(), ["model", "method"]]
        raise ValueError(f"Missing VRAM measurements:\n{missing.to_string(index=False)}")

    recalculated = 100.0 * (
        final["fp16_loaded_allocated_gib"] - final["loaded_allocated_gib"]
    ) / final["fp16_loaded_allocated_gib"]
    if not np.allclose(recalculated, final["memory_saving_vs_fp16_pct"], atol=1e-10):
        raise AssertionError("Recorded VRAM-saving percentages do not match the thesis formula")

    final["method_label"] = final["method"].map(METHOD_LABELS)
    final["method_order"] = final["method"].map(METHOD_ORDER)
    final = final.sort_values(["model", "method_order"]).reset_index(drop=True)

    dirs = ensure_output_dirs(output_root)
    final.to_csv(dirs["tables"] / "FINAL_TABLE_PRESERVATION_VS_MEMORY.csv", index=False)

    common = final[final["method"].isin(BNB_METHODS)].copy()
    cross = []
    for method in BNB_METHODS:
        mm = final[(final["model"] == MISTRAL_MODEL) & (final["method"] == method)].iloc[0]
        ll = final[(final["model"] == LLAMA_MODEL) & (final["method"] == method)].iloc[0]
        cross.append(
            {
                "method": method,
                "mistral_mll_mae": mm.mll_mae,
                "llama_mll_mae": ll.mll_mae,
                "mistral_decision_agreement": mm.decision_agreement,
                "llama_decision_agreement": ll.decision_agreement,
                "mistral_macro_mll_spearman": mm.macro_mll_spearman,
                "llama_macro_mll_spearman": ll.macro_mll_spearman,
                "mistral_memory_saving_pct": mm.memory_saving_vs_fp16_pct,
                "llama_memory_saving_pct": ll.memory_saving_vs_fp16_pct,
            }
        )
    pd.DataFrame(cross).to_csv(
        dirs["tables"] / "TABLE_CROSS_MODEL_BNB_REPLICATION.csv", index=False
    )

    print("PASS - fidelity/loaded-VRAM trade-off table")
    print(final.to_string(index=False))
    return final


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
