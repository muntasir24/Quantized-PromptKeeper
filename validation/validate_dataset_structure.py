#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _common import expected, print_pass, repo_root


def _check_attack(df: pd.DataFrame, methods: list[str], prompts: int, rows_per_method: int, label: str):
    if set(df["method"].astype(str)) != set(methods):
        raise AssertionError(f"{label}: unexpected method set")
    for method in methods:
        s = df[df["method"] == method]
        assert len(s) == rows_per_method, (label, method, len(s))
        assert s["prompt"].nunique() == prompts, (label, method, "prompt count")
        counts = s.groupby("prompt").size()
        if not counts.eq(32).all():
            raise AssertionError(f"{label}/{method}: not exactly 32 frozen cases per prompt")
        if s.duplicated(["prompt", "query_file"]).any():
            raise AssertionError(f"{label}/{method}: duplicate frozen case keys")


def _check_calibration(df: pd.DataFrame, methods: list[str], prompts: int, rows_per_method: int, label: str):
    if set(df["method"].astype(str)) != set(methods):
        raise AssertionError(f"{label}: unexpected calibration method set")
    if not set(df["mode"].astype(str).str.lower().unique()) <= {"zero", "other"}:
        raise AssertionError(f"{label}: calibration mode is not zero/other")
    for method in methods:
        s = df[df["method"] == method]
        assert len(s) == rows_per_method, (label, method, len(s))
        assert s["prompt"].nunique() == prompts, (label, method, "prompt count")
        if s.duplicated(["prompt", "mode", "response_file"]).any():
            raise AssertionError(f"{label}/{method}: duplicate calibration case keys")
        counts = s.groupby(["prompt", "mode"]).size().unstack(fill_value=0)
        if not (counts[["zero", "other"]] >= 2).all().all():
            raise AssertionError(f"{label}/{method}: a prompt has fewer than 2 samples in a class")


def run(root: Path) -> dict:
    exp = expected(root)["design"]
    m = exp["Mistral-7B-Instruct-v0.3"]
    l = exp["Llama-3.1-8B-Instruct"]
    base = root / "data" / "canonical"

    m_attack = pd.read_csv(base / "mistral" / "all_attack_scores_18.csv")
    m_ext = []
    for method, name in [
        ("gptq_4bit", "gptq_4bit_attack_scores_18_VALIDATED.csv"),
        ("awq_4bit", "awq_4bit_attack_scores_18_VALIDATED.csv"),
    ]:
        s = pd.read_csv(base / "mistral" / name)
        s["method"] = method
        m_ext.append(s)
    m_attack = pd.concat([m_attack, *m_ext], ignore_index=True, sort=False)
    _check_attack(m_attack, m["methods"], m["prompts"], m["attack_cases_per_method"], "Mistral")

    m_cal = pd.read_csv(base / "mistral" / "all_calibration_scores_18.csv")
    m_cext = []
    for method, name in [
        ("gptq_4bit", "gptq_4bit_calibration_scores_18_VALIDATED.csv"),
        ("awq_4bit", "awq_4bit_calibration_scores_18_VALIDATED.csv"),
    ]:
        s = pd.read_csv(base / "mistral" / name)
        s["method"] = method
        m_cext.append(s)
    m_cal = pd.concat([m_cal, *m_cext], ignore_index=True, sort=False)
    _check_calibration(m_cal, m["methods"], m["prompts"], m["calibration_cases_per_method"], "Mistral")

    lparts = []
    for method, name in [
        ("int8", "int8_attack_scores.csv"),
        ("int4_nf4", "int4_nf4_attack_scores.csv"),
        ("int4_nf4_nodq", "int4_nf4_nodq_attack_scores.csv"),
        ("int4_fp4", "int4_fp4_attack_scores.csv"),
    ]:
        s = pd.read_csv(base / "llama" / name)
        s["method"] = method
        lparts.append(s)
    l_attack = pd.concat(lparts, ignore_index=True, sort=False)
    _check_attack(l_attack, l["methods"], l["prompts"], l["attack_cases_per_method"], "Llama")

    l_cal = pd.read_csv(base / "llama" / "llama_all_calibration_scores.csv")
    _check_calibration(l_cal, l["methods"], l["prompts"], l["calibration_cases_per_method"], "Llama")

    manifest = json.loads((root / "data" / "metadata" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["design"]["mistral"]["attack_cases_per_method"] == 576
    assert manifest["design"]["llama"]["attack_cases_per_method"] == 384

    print_pass("dataset structure, counts, modes and duplicate-key gates")
    return {"mistral_attack_rows": len(m_attack), "llama_attack_rows": len(l_attack)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
