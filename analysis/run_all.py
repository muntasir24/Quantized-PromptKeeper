#!/usr/bin/env python3
"""Run the complete CPU-only thesis analysis from the canonical public data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bootstrap_confidence_intervals import run as run_bootstrap
from boundary_diagnostics import run as run_boundary
from build_canonical import run as run_canonical
from calibration_loo import run as run_loo
from decision_preservation import run as run_decisions
from generate_figures import run as run_figures
from mll_fidelity import run as run_mll
from rank_fidelity import run as run_rank
from vram_tradeoff import run as run_vram
from common import analysis_settings, ensure_output_dirs, repo_root_from


def run(repo_root: Path, output_root: Path, make_figures: bool = True) -> None:
    dirs = ensure_output_dirs(output_root)
    print("=" * 88)
    print("PROMPTKEEPER QUANTIZATION - CPU ANALYSIS REPRODUCTION")
    print("=" * 88)
    print("Repository:", repo_root)
    print("Output:    ", output_root)
    print()

    run_canonical(repo_root, output_root)
    run_mll(repo_root, output_root)
    run_rank(repo_root, output_root)
    run_decisions(repo_root, output_root)
    run_bootstrap(repo_root, output_root)
    run_boundary(repo_root, output_root)
    run_loo(repo_root, output_root)
    run_vram(repo_root, output_root)
    if make_figures:
        run_figures(repo_root, output_root)

    settings = analysis_settings(repo_root)
    manifest = {
        "analysis": "Quantized PromptKeeper thesis reproduction",
        "cpu_only": True,
        "fp16_role": "reference scorer, not semantic leakage ground truth",
        "bootstrap_seed": int(settings.get("random_seed", 20260825)),
        "bootstrap_repetitions": int(
            settings.get("bootstrap", {}).get("repetitions", 20000)
        ),
        "bootstrap_unit": "system_prompt",
        "calibration_sensitivity": (
            "deterministic leave-one-calibration-response-out min-max FP16 threshold range"
        ),
        "boundary_diagnostics": (
            "study-defined geometric association measures; not original PromptKeeper metrics"
        ),
        "decision_terminology": (
            "FP16-positive to quantized-negative and FP16-negative to quantized-positive disagreement"
        ),
        "loaded_memory_scope": (
            "loaded PyTorch allocated GPU model memory; not total deployment footprint"
        ),
        "outputs": sorted(
            str(p.relative_to(output_root))
            for p in output_root.rglob("*")
            if p.is_file()
        ),
    }
    (output_root / "ANALYSIS_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    required = [
        dirs["tables"] / "TABLE_CORE_PRESERVATION_SUMMARY.csv",
        dirs["tables"] / "TABLE_WITHIN_PROMPT_RANK_FIDELITY.csv",
        dirs["tables"] / "TABLE_DECISION_PRESERVATION.csv",
        dirs["tables"] / "TABLE_PROMPT_CLUSTER_BOOTSTRAP_CI.csv",
        dirs["tables"] / "TABLE_BOUNDARY_PROMPT_CLUSTER_CONTRASTS.csv",
        dirs["tables"] / "TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_SUMMARY.csv",
        dirs["tables"] / "FINAL_TABLE_PRESERVATION_VS_MEMORY.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError("Missing required analysis output(s):\n" + "\n".join(missing))

    print()
    print("=" * 88)
    print("PASS - COMPLETE CPU ANALYSIS REPRODUCTION")
    print("=" * 88)
    print("Tables:", dirs["tables"])
    if make_figures:
        print("Figures:", dirs["figures"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    root = repo_root_from(args.repo_root)
    output = args.output_root or (root / "results" / "reproduced" / "analysis")
    run(root, output, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
