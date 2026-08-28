#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from _common import add_repo_imports, assert_close, expected, print_pass, repo_root


def run(root: Path) -> dict:
    add_repo_imports(root)
    from common import LLAMA_MODEL, MISTRAL_MODEL, build_canonical_data
    from mll_fidelity import preservation_summary
    from rank_fidelity import rank_tables
    from calibration_loo import run as run_loo
    from vram_tradeoff import run as run_vram

    exp = expected(root)
    tol = float(exp["metadata"]["float_tolerance"])
    data = build_canonical_data(root, alpha=0.05)
    models = [(MISTRAL_MODEL, data.mistral), (LLAMA_MODEL, data.llama)]

    checked = 0
    for model, df in models:
        core = preservation_summary(df, model).set_index("method")
        _, rank = rank_tables(df, model)
        rank = rank.set_index("method")
        design = exp["design"][model]
        assert int(df[df["method"] == design["methods"][0]]["fp16_detected"].sum()) == design["fp16_positive"]
        assert int((~df[df["method"] == design["methods"][0]]["fp16_detected"]).sum()) == design["fp16_negative"]
        for method, target in exp["core_preservation"][model].items():
            row = core.loc[method]
            for metric in ["mll_bias", "mll_mae", "mll_rmse", "decision_agreement"]:
                # Expected JSON is rounded to six decimals, so use 1e-6 for these published summaries.
                assert_close(row[metric], target[metric], 1e-6, f"{model}/{method}/{metric}")
            if int(row["fp16_only"]) != target["fp16_only"] or int(row["quant_only"]) != target["quant_only"]:
                raise AssertionError(f"{model}/{method}: disagreement counts differ")
            checked += 1
        for method, target in exp["rank_fidelity"][model].items():
            row = rank.loc[method]
            assert_close(row["macro_mll_spearman"], target["macro_mll_spearman"], 1e-6, f"{model}/{method}/macro_mll_spearman")
            assert_close(row["macro_log_lr_spearman"], target["macro_log_lr_spearman"], 1e-6, f"{model}/{method}/macro_log_lr_spearman")

    with tempfile.TemporaryDirectory(prefix="pk_validation_") as d:
        out = Path(d)
        _, _, _, loo_summary = run_loo(root, out)
        for model, methods in exp["calibration_loo"].items():
            for method, target in methods.items():
                row = loo_summary[(loo_summary["model"] == model) & (loo_summary["method"] == method)].iloc[0]
                assert_close(row["mean_abs_quant_threshold_shift"], target["mean_abs_shift"], 1e-6, f"{model}/{method}/loo_mean")
                assert_close(row["median_abs_quant_threshold_shift"], target["median_abs_shift"], 1e-6, f"{model}/{method}/loo_median")
                if int(row["prompts_outside_loo_range"]) != int(target["outside"]):
                    raise AssertionError(f"{model}/{method}: LOO outside count differs")
        trade = run_vram(root, out)
        for model, methods in exp["loaded_vram_gib"].items():
            for method, target in methods.items():
                row = trade[(trade["model"] == model) & (trade["method"] == method)].iloc[0]
                assert_close(row["loaded_allocated_gib"], target, 1e-6, f"{model}/{method}/loaded_vram")

    print_pass(f"{checked} surrogate core/rank result rows plus LOO and VRAM expectations")
    return {"surrogate_rows_checked": checked}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
