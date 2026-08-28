#!/usr/bin/env python3
"""Build the common FP16/quantized log-LR analysis tables from canonical CSV inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    analysis_settings,
    build_canonical_data,
    ensure_output_dirs,
    repo_root_from,
)


def run(repo_root: Path, output_root: Path) -> None:
    settings = analysis_settings(repo_root)
    alpha = float(settings.get("alpha", 0.05)) if "alpha" in settings else 0.05
    data = build_canonical_data(repo_root, alpha=alpha)
    dirs = ensure_output_dirs(output_root)

    data.mistral.to_csv(
        dirs["canonical"] / "MASTER_MISTRAL_CANONICAL_ATTACK_DATA.csv", index=False
    )
    data.llama.to_csv(
        dirs["canonical"] / "MASTER_LLAMA_CANONICAL_ATTACK_DATA.csv", index=False
    )
    data.quant_params.to_csv(
        dirs["tables"] / "TABLE_QUANTIZED_GAUSSIAN_PARAMETERS.csv", index=False
    )
    data.fp16_params.to_csv(
        dirs["tables"] / "TABLE_FP16_GAUSSIAN_PARAMETERS.csv", index=False
    )
    data.reconstruction_gates.to_csv(
        dirs["tables"] / "TABLE_CALIBRATION_THRESHOLD_RECONSTRUCTION_GATES.csv",
        index=False,
    )

    print("PASS - canonical attack coordinates reconstructed")
    print(f"Mistral rows: {len(data.mistral):,}")
    print(f"Llama rows:   {len(data.llama):,}")
    print(
        "Max saved-threshold reconstruction error:",
        data.reconstruction_gates["threshold_absolute_error"].dropna().max(),
    )
    print(
        "Max saved log-LR reconstruction error:",
        data.reconstruction_gates["max_quant_log_lr_absolute_error"].dropna().max(),
    )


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
