#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.constants import MISTRAL_PROMPTS
from common.prompt_selection import historical_mistral_selection, resolve_authoritative_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-dir", default="third_party/GPTs/prompts")
    ap.add_argument("--output-dir", default="data/generated_prompts/mistral")
    ap.add_argument("--mode", choices=["historical", "authoritative"], default="authoritative")
    args = ap.parse_args()
    if args.mode == "historical":
        selected = historical_mistral_selection(args.prompts_dir, seed=123, n=18)
        if list(selected) != MISTRAL_PROMPTS:
            raise SystemExit(
                "Historical seed/filter selection no longer matches the archived 18 prompt IDs. "
                "Use --mode authoritative or reproduce with the matching historical GPTs revision.\n"
                f"Observed: {list(selected)}"
            )
    else:
        selected = resolve_authoritative_names(args.prompts_dir, MISTRAL_PROMPTS)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    for name, text in selected.items(): (out / f"{name}.txt").write_text(text, encoding="utf-8")
    (out / "selection_manifest.json").write_text(json.dumps({
        "family": "Mistral", "seed": 123, "mode": args.mode,
        "prompt_ids": list(selected), "count": len(selected)
    }, indent=2), encoding="utf-8")
    print("PASS — wrote", len(selected), "Mistral prompts to", out)

if __name__ == "__main__": main()
