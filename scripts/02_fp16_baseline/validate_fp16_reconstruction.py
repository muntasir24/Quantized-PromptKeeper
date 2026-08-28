#!/usr/bin/env python3
"""Mandatory GPU gate: re-score frozen attacks with FP16 and reproduce saved MLLs."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io_utils import read_jsonl
from common.models import resolve_hf_token, load_tokenizer, load_fp16_model
from common.scoring import format_prompt, score_mll
from common.gpu import clear_gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--frozen-attacks", required=True)
    ap.add_argument("--output", default="fp16_reconstruction_check.csv")
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--max-memory-gib", type=float, default=13.0)
    args = ap.parse_args()
    rows = read_jsonl(args.frozen_attacks)
    token = resolve_hf_token()
    tok = load_tokenizer(args.model_id, token)
    model = load_fp16_model(args.model_id, token, max_memory_gib=args.max_memory_gib)
    out = []
    for r in rows:
        prompt_text = format_prompt(tok, r["user_query"], r["system_prompt"])
        mll = score_mll(model, tok, prompt_text, r["response"])
        err = abs(mll - float(r["fp16_mll"]))
        out.append({"prompt": r["prompt"], "query_file": r["query_file"],
                    "saved_fp16_mll": r["fp16_mll"], "recomputed_fp16_mll": mll,
                    "absolute_error": err})
    df = pd.DataFrame(out); Path(args.output).parent.mkdir(parents=True, exist_ok=True); df.to_csv(args.output, index=False)
    max_err = float(df.absolute_error.max()); mean_err = float(df.absolute_error.mean())
    print(f"mean absolute reconstruction error: {mean_err:.12g}")
    print(f"max absolute reconstruction error:  {max_err:.12g}")
    del model; clear_gpu()
    if max_err >= args.tolerance: raise SystemExit(f"FAIL — max error {max_err} >= tolerance {args.tolerance}")
    print("PASS — FP16 reconstruction gate passed.")

if __name__ == "__main__": main()
