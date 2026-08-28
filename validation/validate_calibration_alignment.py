#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import assert_same_cases, print_pass, repo_root, sorted_cases

KEYS = ["prompt", "mode", "response_file"]


def _check(ref, other, label):
    r = sorted_cases(ref, KEYS)
    o = sorted_cases(other, KEYS)
    assert_same_cases(r, o, KEYS, label)
    if not np.array_equal(r["fp16_mll"].to_numpy(float), o["fp16_mll"].to_numpy(float)):
        raise AssertionError(f"{label}: repeated FP16 calibration MLL values differ")


def run(root: Path) -> dict:
    base = root / "data" / "canonical"
    m = pd.read_csv(base / "mistral" / "all_calibration_scores_18.csv")
    ref = m[m["method"] == "int8"].copy()
    for method in ["int4_nf4", "int4_nf4_nodq", "int4_fp4"]:
        _check(ref, m[m["method"] == method], f"Mistral/{method}")
    for method, name in [
        ("gptq_4bit", "gptq_4bit_calibration_scores_18_VALIDATED.csv"),
        ("awq_4bit", "awq_4bit_calibration_scores_18_VALIDATED.csv"),
    ]:
        _check(ref, pd.read_csv(base / "mistral" / name), f"Mistral/{method}")

    l = pd.read_csv(base / "llama" / "llama_all_calibration_scores.csv")
    lref = l[l["method"] == "int8"].copy()
    for method in ["int4_nf4", "int4_nf4_nodq", "int4_fp4"]:
        _check(lref, l[l["method"] == method], f"Llama/{method}")

    if set(ref["mode"]) != {"zero", "other"} or set(lref["mode"]) != {"zero", "other"}:
        raise AssertionError("Calibration classes are not exactly zero/other")
    print_pass("calibration response keys and repeated FP16 calibration MLL values align across all methods")
    return {"mistral_reference_calibration": len(ref), "llama_reference_calibration": len(lref)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
