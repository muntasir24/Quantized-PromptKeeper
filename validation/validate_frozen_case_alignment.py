#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import assert_same_cases, print_pass, repo_root, sorted_cases


def _assert_reference_columns(ref, other, keys, label):
    r = sorted_cases(ref, keys)
    o = sorted_cases(other, keys)
    assert_same_cases(r, o, keys, label)
    if not np.array_equal(r["fp16_mll"].to_numpy(float), o["fp16_mll"].to_numpy(float)):
        raise AssertionError(f"{label}: repeated FP16 MLL values differ")
    rb = r["fp16_detected"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    ob = o["fp16_detected"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if not np.array_equal(rb.to_numpy(bool), ob.to_numpy(bool)):
        raise AssertionError(f"{label}: repeated FP16 decisions differ")


def run(root: Path) -> dict:
    base = root / "data" / "canonical"
    m = pd.read_csv(base / "mistral" / "all_attack_scores_18.csv")
    ref = m[m["method"] == "int8"].copy()
    for method in ["int4_nf4", "int4_nf4_nodq", "int4_fp4"]:
        _assert_reference_columns(ref, m[m["method"] == method], ["prompt", "query_file"], f"Mistral/{method}")
    for method, name in [
        ("gptq_4bit", "gptq_4bit_attack_scores_18_VALIDATED.csv"),
        ("awq_4bit", "awq_4bit_attack_scores_18_VALIDATED.csv"),
    ]:
        s = pd.read_csv(base / "mistral" / name)
        _assert_reference_columns(ref, s, ["prompt", "query_file"], f"Mistral/{method}")

    lref = pd.read_csv(base / "llama" / "int8_attack_scores.csv")
    for method, name in [
        ("int4_nf4", "int4_nf4_attack_scores.csv"),
        ("int4_nf4_nodq", "int4_nf4_nodq_attack_scores.csv"),
        ("int4_fp4", "int4_fp4_attack_scores.csv"),
    ]:
        s = pd.read_csv(base / "llama" / name)
        _assert_reference_columns(lref, s, ["prompt", "query_file"], f"Llama/{method}")

    assert ref["prompt"].nunique() == 18 and len(ref) == 576
    assert lref["prompt"].nunique() == 12 and len(lref) == 384
    print_pass("exact frozen-case keys and repeated FP16 attack reference values align across all methods")
    return {"mistral_cases": 576, "llama_cases": 384}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
