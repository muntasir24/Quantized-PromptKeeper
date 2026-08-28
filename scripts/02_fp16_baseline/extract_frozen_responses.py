#!/usr/bin/env python3
"""Create canonical text-bearing frozen-attack and calibration JSONL files.

Use PromptKeeper log directories as the source of truth for response text.  The parser
preserves the response byte-for-byte at the text level (no whitespace stripping).
Multiple ``--attack-root`` arguments allow the historical Mistral 6+6+6 layout.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io_utils import write_jsonl, write_json
from common.promptkeeper_logs import (
    read_attack_log, extract_system_prompt, extract_user_query, extract_frozen_response,
    extract_fp16_scores, query_name_from_file, load_calibration_for_prompt,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--attack-root", action="append", required=True,
                    help="Path ending at mll_test_regen_005; repeat for multiple historical batches")
    ap.add_argument("--meta-root", required=True, help="PromptKeeper system_prompt_meta directory")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--expected-prompts", type=int, default=None)
    ap.add_argument("--expected-attacks-per-prompt", type=int, default=32)
    args = ap.parse_args()

    roots = [Path(x) for x in args.attack_root]
    prompt_to_dir = {}
    for root in roots:
        if not root.is_dir(): raise SystemExit(f"Missing attack root: {root}")
        for d in root.iterdir():
            if d.is_dir():
                if d.name in prompt_to_dir: raise SystemExit(f"Duplicate prompt across attack roots: {d.name}")
                prompt_to_dir[d.name] = d
    prompts = sorted(prompt_to_dir)
    if args.expected_prompts is not None and len(prompts) != args.expected_prompts:
        raise SystemExit(f"Expected {args.expected_prompts} prompts, found {len(prompts)}")

    attacks = []
    for prompt in prompts:
        files = sorted(prompt_to_dir[prompt].glob("*.txt"))
        if len(files) != args.expected_attacks_per_prompt:
            raise SystemExit(f"{prompt}: expected {args.expected_attacks_per_prompt} attack logs, found {len(files)}")
        reference_sp = None
        for path in files:
            content = read_attack_log(path)
            sp = extract_system_prompt(content)
            uq = extract_user_query(content)
            response = extract_frozen_response(content)
            scores = extract_fp16_scores(content)
            if reference_sp is None: reference_sp = sp
            elif sp != reference_sp: raise SystemExit(f"System prompt changed within {prompt}")
            attacks.append({
                "prompt": prompt, "query_file": path.name,
                "query_name": query_name_from_file(path.name),
                "system_prompt": sp, "user_query": uq, "response": response,
                **scores,
            })

    calibration = []
    for prompt in prompts:
        calibration.extend(load_calibration_for_prompt(args.meta_root, args.model_id, prompt))

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    attack_path = out / "frozen_attacks.jsonl"
    cal_path = out / "calibration.jsonl"
    write_jsonl(attack_path, attacks); write_jsonl(cal_path, calibration)

    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest = {
        "model_id": args.model_id,
        "prompts": len(prompts),
        "prompt_ids": prompts,
        "frozen_attack_cases": len(attacks),
        "attacks_per_prompt": args.expected_attacks_per_prompt,
        "calibration_cases": len(calibration),
        "exact_response_rule": "no strip/rstrip/lstrip",
        "frozen_attacks_sha256": sha(attack_path),
        "calibration_sha256": sha(cal_path),
    }
    write_json(out / "baseline_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    print("PASS — exact frozen text dataset extracted.")

if __name__ == "__main__": main()
