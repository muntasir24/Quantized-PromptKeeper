#!/usr/bin/env python3
"""Deterministic leave-one-calibration-response-out (LOO) threshold sensitivity.

The blue sensitivity range used in the final thesis is *not* a bootstrap confidence
interval.  For each protected prompt, this script removes one FP16 calibration response
at a time, refits the two Gaussian distributions and the PromptKeeper threshold, and
records the minimum/maximum log-threshold shift relative to the full FP16 calibration.
The same FP16 LOO range is then compared with every quantized method for that prompt.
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
    ensure_output_dirs,
    fit_four,
    load_or_build_canonical,
    load_study_data,
    log_lr_values,
    repo_root_from,
    threshold_log,
)


def fp16_loo_table(
    calibration: pd.DataFrame,
    reference_attack: pd.DataFrame,
    model_name: str,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Calibration contains the same FP16 scores repeated once for each surrogate.
    # Keep one copy (INT8) so repeated rows are not treated as extra observations.
    ref_cal = calibration[calibration["method"] == "int8"].copy()
    rows = []
    full_rows = []

    for prompt, c in ref_cal.groupby("prompt", sort=True):
        c = c.reset_index(drop=True)
        zero = c.loc[c["mode"] == "zero", "fp16_mll"].to_numpy(float)
        other = c.loc[c["mode"] == "other", "fp16_mll"].to_numpy(float)
        full_params = fit_four(zero, other)
        full_thr = threshold_log(full_params, alpha)

        attack = reference_attack[reference_attack["prompt"] == prompt].copy()
        lr = log_lr_values(attack["fp16_mll"], full_params)
        reconstructed = lr >= full_thr
        saved = attack["fp16_detected"].to_numpy(bool)
        gate = float(np.mean(reconstructed == saved))
        if gate != 1.0:
            raise AssertionError(f"{model_name}/{prompt}: FP16 full-fit reconstruction failed")

        full_rows.append(
            {
                "model": model_name,
                "prompt": prompt,
                "zero_n": len(zero),
                "other_n": len(other),
                "fp16_full_log_threshold": full_thr,
                "fp16_decision_reconstruction": gate,
            }
        )

        for omit_idx in range(len(c)):
            loo = c.drop(index=omit_idx)
            z = loo.loc[loo["mode"] == "zero", "fp16_mll"].to_numpy(float)
            o = loo.loc[loo["mode"] == "other", "fp16_mll"].to_numpy(float)
            # A Gaussian class needs at least two observations after deletion.
            if len(z) < 2 or len(o) < 2:
                continue
            loo_params = fit_four(z, o)
            loo_thr = threshold_log(loo_params, alpha)
            rows.append(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "omitted_index": omit_idx,
                    "omitted_mode": c.loc[omit_idx, "mode"],
                    "fp16_full_log_threshold": full_thr,
                    "fp16_loo_log_threshold": loo_thr,
                    "fp16_loo_threshold_shift": loo_thr - full_thr,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(full_rows)


def quantized_thresholds(
    calibration: pd.DataFrame,
    full_fp16: pd.DataFrame,
    model_name: str,
    methods: list[str],
    alpha: float = 0.05,
) -> pd.DataFrame:
    fp_thr = full_fp16.set_index("prompt")["fp16_full_log_threshold"].to_dict()
    rows = []
    for method in methods:
        for prompt, c in calibration[calibration["method"] == method].groupby("prompt", sort=True):
            params = fit_four(
                c.loc[c["mode"] == "zero", "quant_mll"],
                c.loc[c["mode"] == "other", "quant_mll"],
            )
            q_thr = threshold_log(params, alpha)
            f_thr = float(fp_thr[prompt])
            rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "prompt": prompt,
                    "fp16_log_threshold": f_thr,
                    "quant_log_threshold": q_thr,
                    "quant_threshold_shift": q_thr - f_thr,
                }
            )
    return pd.DataFrame(rows)


def run(repo_root: Path, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = load_study_data(repo_root)
    m, l = load_or_build_canonical(repo_root, output_root)

    m_ref = m[m["method"] == "int8"].copy()
    l_ref = l[l["method"] == "int8"].copy()

    m_loo, m_full = fp16_loo_table(raw.mistral_calibration, m_ref, MISTRAL_MODEL)
    l_loo, l_full = fp16_loo_table(raw.llama_calibration, l_ref, LLAMA_MODEL)
    loo_all = pd.concat([m_loo, l_loo], ignore_index=True)

    envelope = (
        loo_all.groupby(["model", "prompt"], as_index=False)
        .agg(
            loo_refits=("fp16_loo_threshold_shift", "size"),
            loo_shift_min=("fp16_loo_threshold_shift", "min"),
            loo_shift_max=("fp16_loo_threshold_shift", "max"),
            loo_shift_median=("fp16_loo_threshold_shift", "median"),
            max_abs_loo_shift=(
                "fp16_loo_threshold_shift",
                lambda x: float(np.max(np.abs(np.asarray(x, dtype=float)))),
            ),
        )
    )

    m_shift = quantized_thresholds(
        raw.mistral_calibration, m_full, MISTRAL_MODEL, MISTRAL_METHODS
    )
    l_shift = quantized_thresholds(
        raw.llama_calibration, l_full, LLAMA_MODEL, BNB_METHODS
    )
    shift = pd.concat([m_shift, l_shift], ignore_index=True)
    shift = shift.merge(envelope, on=["model", "prompt"], how="left", validate="many_to_one")
    shift["inside_fp16_loo_sensitivity_range"] = (
        (shift["quant_threshold_shift"] >= shift["loo_shift_min"])
        & (shift["quant_threshold_shift"] <= shift["loo_shift_max"])
    )
    shift["outside_fp16_loo_sensitivity_range"] = ~shift[
        "inside_fp16_loo_sensitivity_range"
    ]

    summary = (
        shift.groupby(["model", "method"], as_index=False)
        .agg(
            prompts=("prompt", "nunique"),
            mean_abs_quant_threshold_shift=(
                "quant_threshold_shift", lambda x: float(np.mean(np.abs(x)))
            ),
            median_abs_quant_threshold_shift=(
                "quant_threshold_shift", lambda x: float(np.median(np.abs(x)))
            ),
            prompts_inside_loo_range=("inside_fp16_loo_sensitivity_range", "sum"),
            prompts_outside_loo_range=("outside_fp16_loo_sensitivity_range", "sum"),
        )
    )
    summary["proportion_inside_loo_range"] = (
        summary["prompts_inside_loo_range"] / summary["prompts"]
    )

    dirs = ensure_output_dirs(output_root)
    loo_all.to_csv(dirs["tables"] / "TABLE_FP16_LOO_THRESHOLD_REFITS_RAW.csv", index=False)
    envelope.to_csv(
        dirs["tables"] / "TABLE_FP16_LOO_THRESHOLD_SENSITIVITY_RANGE.csv", index=False
    )
    shift.to_csv(
        dirs["tables"] / "TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_RAW.csv", index=False
    )
    summary.to_csv(
        dirs["tables"] / "TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_SUMMARY.csv",
        index=False,
    )
    pd.concat([m_full, l_full], ignore_index=True).to_csv(
        dirs["tables"] / "TABLE_FP16_FULL_FIT_RECONSTRUCTION_GATES.csv", index=False
    )

    print("PASS - deterministic FP16 calibration LOO threshold sensitivity")
    print(summary.to_string(index=False))
    print(f"Successful FP16 LOO refits: {len(loo_all):,}")
    return loo_all, envelope, shift, summary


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
