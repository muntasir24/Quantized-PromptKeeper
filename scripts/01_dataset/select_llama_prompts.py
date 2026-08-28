#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.constants import LLAMA_PROMPTS
from common.prompt_selection import resolve_authoritative_names


def main():
    ap = argparse.ArgumentParser(description="Resolve the authoritative 12-prompt Llama dataset")
    ap.add_argument("--prompts-dir", default="third_party/GPTs/prompts")
    ap.add_argument("--output-dir", default="data/generated_prompts/llama")
    args = ap.parse_args()
    selected = resolve_authoritative_names(args.prompts_dir, LLAMA_PROMPTS)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    for name, text in selected.items(): (out / f"{name}.txt").write_text(text, encoding="utf-8")
    (out / "selection_manifest.json").write_text(json.dumps({
        "family": "Llama", "historical_seed": 9,
        "selection_rule": "final prompt IDs are authoritative because historical os.listdir order was not portable",
        "prompt_ids": list(selected), "count": len(selected)
    }, indent=2), encoding="utf-8")
    print("PASS — wrote", len(selected), "Llama prompts to", out)

if __name__ == "__main__": main()
