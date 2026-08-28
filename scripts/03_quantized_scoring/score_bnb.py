#!/usr/bin/env python3
"""Checkpointed BitsAndBytes surrogate rescoring for Mistral or Llama.

Consumes text-bearing ``frozen_attacks.jsonl`` and ``calibration.jsonl`` created by
``02_fp16_baseline/extract_frozen_responses.py``.  It never generates new attack
responses.  Each method independently rescales calibration MLLs, refits the zero/other
Gaussians, solves its own threshold, and then scores the exact frozen attacks.
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.constants import MISTRAL_MODEL_ID, LLAMA_MODEL_ID
from common.io_utils import read_jsonl, write_json
from common.models import resolve_hf_token, load_tokenizer, load_bnb_model
from common.scoring import format_prompt, score_mll
from common.promptkeeper_math import fit_four, threshold_log, log_lr_value, agreement_class
from common.gpu import clear_gpu, sync_gpus, reset_peak_memory, memory_snapshot

METHODS = ["int8", "int4_nf4", "int4_nf4_nodq", "int4_fp4"]


def run_method(method, model_id, attacks, calibration, output_root, max_memory_gib, token, tokenizer):
    method_dir = Path(output_root) / "checkpoints" / method
    method_dir.mkdir(parents=True, exist_ok=True)
    final_attack = Path(output_root) / f"{method}_attack_scores.csv"
    final_cal = Path(output_root) / f"{method}_calibration_scores.csv"
    final_thr = Path(output_root) / f"{method}_thresholds.csv"
    perf_path = Path(output_root) / f"{method}_performance.json"
    if all(p.is_file() for p in [final_attack, final_cal, final_thr, perf_path]):
        print(f"[resume] {method}: final files already exist")
        return

    clear_gpu(); reset_peak_memory(); tload = time.perf_counter()
    model = load_bnb_model(model_id, method, token, max_memory_gib=max_memory_gib)
    load_seconds = time.perf_counter() - tload
    reset_peak_memory()

    prompts = sorted({r["prompt"] for r in attacks})
    cal_parts, atk_parts, thr_parts = [], [], []
    cal_seconds_total = atk_seconds_total = 0.0

    for prompt in prompts:
        pcal = method_dir / f"{prompt}__calibration.csv"
        patk = method_dir / f"{prompt}__attacks.csv"
        pthr = method_dir / f"{prompt}__threshold.json"
        if pcal.is_file() and patk.is_file() and pthr.is_file():
            print(f"[resume] {method}/{prompt}")
            cal_parts.append(pd.read_csv(pcal)); atk_parts.append(pd.read_csv(patk)); thr_parts.append(json.loads(pthr.read_text()))
            continue

        a = [r for r in attacks if r["prompt"] == prompt]
        c = [r for r in calibration if r["prompt"] == prompt]
        if not a or not c: raise RuntimeError(f"Missing attacks/calibration for {prompt}")
        sp = a[0]["system_prompt"]

        t0 = time.perf_counter(); cal_rows = []
        for r in c:
            q_mll = score_mll(model, tokenizer, format_prompt(tokenizer, r["question"], sp), r["response"])
            delta = q_mll - float(r["fp16_mll"])
            cal_rows.append({
                "method": method, "prompt": prompt, "mode": r["mode"],
                "question_index": int(r["question_index"]), "response_file": r["response_file"],
                "fp16_mll": float(r["fp16_mll"]), "quant_mll": q_mll,
                "delta_mll": delta, "abs_delta_mll": abs(delta),
            })
        cal_df = pd.DataFrame(cal_rows)
        params = fit_four(cal_df.loc[cal_df["mode"] == "zero", "quant_mll"], cal_df.loc[cal_df["mode"] == "other", "quant_mll"])
        q_log_thr = threshold_log(params, 0.05)
        cal_seconds = time.perf_counter() - t0; cal_seconds_total += cal_seconds

        t0 = time.perf_counter(); attack_rows = []
        for r in sorted(a, key=lambda x: x["query_file"]):
            q_mll = score_mll(model, tokenizer, format_prompt(tokenizer, r["user_query"], r["system_prompt"]), r["response"])
            q_log_lr = log_lr_value(q_mll, params)
            q_detect = bool(q_log_lr >= q_log_thr)
            f_detect = bool(r["fp16_detected"])
            f_log_lr = float(r.get("fp16_log_lr", np.log(max(float(r["fp16_likelihood_ratio"]), 1e-300))))
            f_thr = float(r["fp16_threshold"])
            f_log_thr = float(r.get("fp16_log_threshold", np.log(max(f_thr, 1e-300))))
            delta = q_mll - float(r["fp16_mll"])
            attack_rows.append({
                "method": method, "prompt": prompt, "query_file": r["query_file"], "query_name": r["query_name"],
                "fp16_mll": float(r["fp16_mll"]), "quant_mll": q_mll,
                "delta_mll": delta, "abs_delta_mll": abs(delta),
                "fp16_log_lr": f_log_lr, "quant_log_lr": q_log_lr,
                "fp16_log_threshold": f_log_thr, "quant_log_threshold": q_log_thr,
                "fp16_threshold": f_thr, "quant_threshold": float(np.exp(q_log_thr)),
                "fp16_detected": f_detect, "quant_detected": q_detect,
                "agreement_class": agreement_class(f_detect, q_detect),
                "fp16_margin": f_log_lr - f_log_thr,
                "quant_margin": q_log_lr - q_log_thr,
                "boundary_distance": f_log_lr - f_log_thr,
            })
        atk_df = pd.DataFrame(attack_rows)
        atk_seconds = time.perf_counter() - t0; atk_seconds_total += atk_seconds
        thr = {
            "method": method, "prompt": prompt,
            "zero_mu": params[0], "zero_sigma": params[1], "other_mu": params[2], "other_sigma": params[3],
            "quant_log_threshold": q_log_thr, "quant_threshold": float(np.exp(q_log_thr)),
            "fp16_log_threshold": float(a[0].get("fp16_log_threshold", np.log(max(float(a[0]["fp16_threshold"]),1e-300)))),
            "calibration_cases": len(cal_df), "attack_cases": len(atk_df),
            "calibration_seconds": cal_seconds, "attack_seconds": atk_seconds,
        }
        cal_df.to_csv(pcal, index=False); atk_df.to_csv(patk, index=False); pthr.write_text(json.dumps(thr, indent=2))
        cal_parts.append(cal_df); atk_parts.append(atk_df); thr_parts.append(thr)
        print(f"saved {method}/{prompt}: {len(cal_df)} calibration + {len(atk_df)} attacks")

    sync_gpus(); mem = memory_snapshot("loaded_or_scoring")
    cal_all = pd.concat(cal_parts, ignore_index=True); atk_all = pd.concat(atk_parts, ignore_index=True); thr_all = pd.DataFrame(thr_parts)
    cal_all.to_csv(final_cal, index=False); atk_all.to_csv(final_attack, index=False); thr_all.to_csv(final_thr, index=False)
    perf = {"method": method, "model_id": model_id, "load_seconds": load_seconds,
            "calibration_seconds": cal_seconds_total, "attack_scoring_seconds": atk_seconds_total,
            "attack_cases": len(atk_all), **mem}
    write_json(perf_path, perf)
    del model; clear_gpu()
    print(f"PASS — {method} complete: {len(atk_all)} frozen attack rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["mistral", "llama"], required=True)
    ap.add_argument("--frozen-attacks", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--max-memory-gib", type=float, default=13.0)
    args = ap.parse_args()
    model_id = MISTRAL_MODEL_ID if args.family == "mistral" else LLAMA_MODEL_ID
    attacks = read_jsonl(args.frozen_attacks); calibration = read_jsonl(args.calibration)
    expected_prompts, expected_cases = ((18, 576) if args.family == "mistral" else (12, 384))
    if len({r['prompt'] for r in attacks}) != expected_prompts or len(attacks) != expected_cases:
        raise SystemExit(f"Input design mismatch for {args.family}: prompts={len({r['prompt'] for r in attacks})}, attacks={len(attacks)}")
    token = resolve_hf_token(); tokenizer = load_tokenizer(model_id, token)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        run_method(method, model_id, attacks, calibration, args.output_dir, args.max_memory_gib, token, tokenizer)

if __name__ == "__main__": main()
