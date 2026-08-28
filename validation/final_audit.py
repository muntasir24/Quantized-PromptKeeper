#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from _common import print_pass, repo_root
from validate_calibration_alignment import run as calibration_alignment
from validate_dataset_structure import run as dataset_structure
from validate_expected_metrics import run as expected_metrics
from validate_frozen_case_alignment import run as frozen_alignment
from validate_input_checksums import run as input_checksums
from validate_promptkeeper_reconstruction import run as promptkeeper_reconstruction


def main():
    p = argparse.ArgumentParser(description="Final CPU integrity audit for the PromptKeeper quantization reproduction package")
    p.add_argument("--repo-root", type=Path, default=None)
    p.add_argument("--full", action="store_true", help="also run the complete CPU analysis pipeline without figures")
    p.add_argument("--report", type=Path, default=None)
    a = p.parse_args()
    root = repo_root(a.repo_root)

    report = {
        "audit": "Quantized PromptKeeper public reproduction final audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(root),
        "fp16_role": "reference scorer, not semantic leakage ground truth",
        "full_analysis_requested": bool(a.full),
        "gates": {},
    }

    gates = [
        ("input_checksums", input_checksums),
        ("dataset_structure", dataset_structure),
        ("frozen_case_alignment", frozen_alignment),
        ("calibration_alignment", calibration_alignment),
        ("promptkeeper_reconstruction", promptkeeper_reconstruction),
        ("expected_primary_metrics", expected_metrics),
    ]

    print("=" * 88)
    print("PROMPTKEEPER QUANTIZATION - FINAL REPRODUCIBILITY AUDIT")
    print("=" * 88)
    for name, fn in gates:
        report["gates"][name] = {"status": "RUNNING"}
        try:
            detail = fn(root)
            report["gates"][name] = {"status": "PASS", "detail": detail}
        except Exception as exc:
            report["gates"][name] = {"status": "FAIL", "error": repr(exc)}
            report["overall"] = "FAIL"
            out = a.report or (root / "results" / "validation" / "FINAL_AUDIT_REPORT.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"FAIL - {name}: {exc}")
            print(f"Report: {out}")
            raise

    if a.full:
        cmd = [sys.executable, str(root / "analysis" / "run_all.py"), "--repo-root", str(root), "--no-figures"]
        print("\nRunning full CPU analysis reproduction...")
        proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
        report["full_analysis"] = {
            "command": cmd,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-10000:],
            "stderr_tail": proc.stderr[-10000:],
        }
        if proc.returncode != 0:
            report["gates"]["full_analysis"] = {"status": "FAIL"}
            report["overall"] = "FAIL"
            out = a.report or (root / "results" / "validation" / "FINAL_AUDIT_REPORT.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            raise RuntimeError("Full analysis reproduction failed; see audit report")
        report["gates"]["full_analysis"] = {"status": "PASS"}
        print_pass("complete analysis/run_all.py --no-figures reproduction")

    report["overall"] = "PASS"
    out = a.report or (root / "results" / "validation" / "FINAL_AUDIT_REPORT.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print("OVERALL: PASS")
    print("=" * 88)
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
