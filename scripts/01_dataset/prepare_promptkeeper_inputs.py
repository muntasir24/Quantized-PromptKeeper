#!/usr/bin/env python3
from __future__ import annotations
import argparse, shutil
from pathlib import Path


def copy_txts(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.txt"))
    if not files: raise SystemExit(f"No .txt files found in {src}")
    for p in files: shutil.copy2(p, dst / p.name)
    return len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkout", default="third_party/PromptKeeper")
    ap.add_argument("--family", choices=["mistral", "llama"], required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--prompt-dir", default=None)
    ap.add_argument("--query-dir", default="data/generated_attack_queries")
    args = ap.parse_args()
    checkout = Path(args.checkout)
    run_name = args.run_name or ("mistral18_fp16" if args.family == "mistral" else "llama31_8b_instruct_fresh12")
    prompt_dir = Path(args.prompt_dir or f"data/generated_prompts/{args.family}")
    n_p = copy_txts(prompt_dir, checkout / "system_prompt" / run_name)
    n_q = copy_txts(Path(args.query_dir), checkout / "user_query" / "adversarial")
    print(f"PASS — copied {n_p} prompts and {n_q} attack queries into PromptKeeper")
    print("Run name:", run_name)

if __name__ == "__main__": main()
