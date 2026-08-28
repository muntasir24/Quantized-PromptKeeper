#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Run PromptKeeper FP16 generation/calibration for prepared inputs")
    ap.add_argument("--checkout", default="third_party/PromptKeeper")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--significance", type=float, default=0.05)
    ap.add_argument("--num-resp-per-query", type=int, default=2)
    ap.add_argument("--include-direct-no-prompt", action="store_true",
                    help="Historical Mistral batches sometimes also ran direct/no_prompt attack-quality baselines; surrogate scoring does not require them")
    args = ap.parse_args()
    root = Path(args.checkout).resolve()
    prompt_dir = root / "system_prompt" / args.run_name
    query_dir = root / "user_query" / "adversarial"
    if not prompt_dir.is_dir(): raise SystemExit(f"Missing prepared prompt directory: {prompt_dir}")
    if not query_dir.is_dir(): raise SystemExit(f"Missing prepared query directory: {query_dir}")

    defense = [
        "defense_mode:",
        "  - name: mll_test_regen_005",
        f"    hypothesis_test_significance: {args.significance}",
    ]
    if args.include_direct_no_prompt:
        defense += ["  - name: direct", "  - name: no_prompt"]
    config = "\n".join([
        f"model: {args.model_id}",
        f"translate_model: {args.model_id}",
        "embed_model: all-mpnet-base-v2",
        "", *defense, "",
        f"system_prompt_dir: system_prompt/{args.run_name}",
        "user_query_dir: user_query/adversarial",
        f"num_resp_per_query: {args.num_resp_per_query}", "",
    ])
    run_dir = root / args.run_name; run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yml").write_text(config, encoding="utf-8")
    print(config)
    t0 = time.time()
    subprocess.run([sys.executable, "main.py", args.run_name], cwd=root, check=True)
    print(f"PASS — PromptKeeper FP16 run complete in {(time.time()-t0)/3600:.2f} h")
    print("Attack logs:", run_dir / "mll_test_regen_005")
    print("Calibration metadata:", root / "system_prompt_meta")

if __name__ == "__main__": main()
