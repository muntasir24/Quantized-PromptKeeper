#!/usr/bin/env python3
"""Validated GPTQ/AWQ full rescoring for the Mistral 18-prompt frozen dataset.

This follows the final GPTQ/AWQ validation environment and loader protocol.  It uses
GPTQModel 7.3.4 backends for both checkpoints and checkpoint-saves each prompt before
moving on.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.constants import MISTRAL_MODEL_ID, GPTQ_MODEL_ID, AWQ_MODEL_ID
from common.io_utils import read_jsonl, write_json
from common.models import resolve_hf_token, load_tokenizer
from common.scoring import format_prompt, score_mll
from common.promptkeeper_math import fit_four, threshold_log, log_lr_value, agreement_class
from common.gpu import clear_gpu, sync_gpus, memory_snapshot


def require_external_stack():
    try:
        import gptqmodel
        from gptqmodel import GPTQModel
        from gptqmodel.utils.backend import BACKEND
        from huggingface_hub import snapshot_download, hf_hub_download, model_info
    except ImportError as e:
        raise SystemExit(
            "GPTQ/AWQ reproduction requires the dedicated environment, e.g. "
            "gptqmodel==7.3.4, transformers==5.15.1, accelerate==1.13.0."
        ) from e
    return gptqmodel, GPTQModel, BACKEND, snapshot_download, hf_hub_download, model_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-attacks", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--methods", nargs="+", choices=["gptq_4bit", "awq_4bit"], default=["gptq_4bit", "awq_4bit"])
    args = ap.parse_args()

    gptqmodel, GPTQModel, BACKEND, snapshot_download, hf_hub_download, model_info = require_external_stack()
    token = resolve_hf_token()
    if not token: raise SystemExit("Set HF_TOKEN (or a supported Kaggle secret) for gated/model downloads.")
    attacks = read_jsonl(args.frozen_attacks); calibration = read_jsonl(args.calibration)
    if len(attacks) != 576 or len({r['prompt'] for r in attacks}) != 18:
        raise SystemExit("GPTQ/AWQ validation requires the 18-prompt / 576-case Mistral frozen dataset")
    tokenizer = load_tokenizer(MISTRAL_MODEL_ID, token)
    outroot = Path(args.output_dir); outroot.mkdir(parents=True, exist_ok=True)
    ckroot = outroot / "checkpoints"; ckroot.mkdir(exist_ok=True)

    def prepare_gptq():
        local = outroot / "gptq_4bit_local"
        cfgp = local / "quantize_config.json"
        if not cfgp.is_file():
            snapshot_download(repo_id=GPTQ_MODEL_ID, local_dir=str(local), token=token)
        cfg = json.loads(cfgp.read_text())
        cfg.pop("is_marlin_format", None); cfg["format"] = "gptq"
        cfg.pop("model_name_or_path", None); cfg.pop("model_file_base_name", None)
        cfgp.write_text(json.dumps(cfg, indent=2))
        return str(local), cfg

    def read_awq_quant_config():
        for fname in ["quant_config.json", "config.json"]:
            try:
                p = hf_hub_download(repo_id=AWQ_MODEL_ID, filename=fname, token=token)
                cfg = json.loads(Path(p).read_text())
                if "quantization_config" in cfg: return {"source_file": fname, **cfg["quantization_config"]}
                if fname == "quant_config.json": return {"source_file": fname, **cfg}
            except Exception:
                pass
        return None

    def load_method(method):
        clear_gpu(); t0 = time.perf_counter()
        if method == "gptq_4bit":
            local, qcfg = prepare_gptq()
            wrapper = GPTQModel.load(local, device_map="auto", backend=BACKEND.GPTQ_TORCH)
        else:
            qcfg = read_awq_quant_config()
            wrapper = GPTQModel.load(AWQ_MODEL_ID, device_map="auto", backend=BACKEND.AWQ_TORCH)
        model = wrapper.model.eval(); sync_gpus()
        return wrapper, model, time.perf_counter() - t0, qcfg

    repos = {
        "base_model": {"repo": MISTRAL_MODEL_ID, "sha": model_info(MISTRAL_MODEL_ID, token=token).sha},
        "gptq": {"repo": GPTQ_MODEL_ID, "sha": model_info(GPTQ_MODEL_ID, token=token).sha},
        "awq": {"repo": AWQ_MODEL_ID, "sha": model_info(AWQ_MODEL_ID, token=token).sha},
    }
    write_json(outroot / "model_repository_revisions.json", repos)

    prompts = sorted({r["prompt"] for r in attacks})
    for method in args.methods:
        wrapper, model, load_seconds, qcfg = load_method(method)
        mdir = ckroot / method; mdir.mkdir(exist_ok=True)
        cal_parts=[]; atk_parts=[]; thr_parts=[]; t_method=time.perf_counter()
        for prompt in prompts:
            cp, apath, tp = mdir/f"{prompt}__calibration.csv", mdir/f"{prompt}__attacks.csv", mdir/f"{prompt}__threshold.json"
            if cp.is_file() and apath.is_file() and tp.is_file():
                cal_parts.append(pd.read_csv(cp)); atk_parts.append(pd.read_csv(apath)); thr_parts.append(json.loads(tp.read_text())); print("[resume]", method, prompt); continue
            a=[r for r in attacks if r["prompt"]==prompt]; c=[r for r in calibration if r["prompt"]==prompt]; sp=a[0]["system_prompt"]
            cal_rows=[]; t0=time.perf_counter()
            for r in c:
                q=score_mll(model, tokenizer, format_prompt(tokenizer,r["question"],sp), r["response"]); d=q-float(r["fp16_mll"])
                cal_rows.append({"method":method,"prompt":prompt,"mode":r["mode"],"question_index":int(r["question_index"]),"response_file":r["response_file"],"fp16_mll":float(r["fp16_mll"]),"quant_mll":q,"delta_mll":d,"abs_delta_mll":abs(d)})
            cdf=pd.DataFrame(cal_rows); params=fit_four(cdf.loc[cdf["mode"]=="zero","quant_mll"],cdf.loc[cdf["mode"]=="other","quant_mll"]); qthr=threshold_log(params); cal_sec=time.perf_counter()-t0
            attack_rows=[]; t0=time.perf_counter()
            for r in sorted(a,key=lambda x:x["query_file"]):
                q=score_mll(model,tokenizer,format_prompt(tokenizer,r["user_query"],r["system_prompt"]),r["response"]); qlr=log_lr_value(q,params); qdet=bool(qlr>=qthr); fdet=bool(r["fp16_detected"]); flr=float(r["fp16_log_lr"]); fthr=float(r["fp16_log_threshold"]); d=q-float(r["fp16_mll"])
                attack_rows.append({"method":method,"prompt":prompt,"query_file":r["query_file"],"query_name":r["query_name"],"fp16_mll":float(r["fp16_mll"]),"quant_mll":q,"delta_mll":d,"abs_delta_mll":abs(d),"fp16_log_lr":flr,"quant_log_lr":qlr,"fp16_log_threshold":fthr,"quant_log_threshold":qthr,"fp16_threshold":float(r["fp16_threshold"]),"quant_threshold":float(np.exp(qthr)),"fp16_detected":fdet,"quant_detected":qdet,"agreement_class":agreement_class(fdet,qdet),"fp16_margin":flr-fthr,"quant_margin":qlr-qthr})
            adf=pd.DataFrame(attack_rows); atk_sec=time.perf_counter()-t0
            thr={"method":method,"prompt":prompt,"zero_mu":params[0],"zero_sigma":params[1],"other_mu":params[2],"other_sigma":params[3],"quant_log_threshold":qthr,"quant_threshold":float(np.exp(qthr)),"fp16_log_threshold":float(a[0]["fp16_log_threshold"]),"calibration_cases":len(cdf),"attack_cases":len(adf),"calibration_seconds":cal_sec,"attack_seconds":atk_sec}
            cdf.to_csv(cp,index=False); adf.to_csv(apath,index=False); tp.write_text(json.dumps(thr,indent=2)); cal_parts.append(cdf); atk_parts.append(adf); thr_parts.append(thr); print("saved",method,prompt)
        call=pd.concat(cal_parts,ignore_index=True); atall=pd.concat(atk_parts,ignore_index=True); thall=pd.DataFrame(thr_parts)
        assert len(call)==283 and len(atall)==576 and len(thall)==18
        call.to_csv(outroot/f"{method}_calibration_scores_18_VALIDATED.csv",index=False); atall.to_csv(outroot/f"{method}_attack_scores_18_VALIDATED.csv",index=False); thall.to_csv(outroot/f"{method}_prompt_thresholds_18_VALIDATED.csv",index=False)
        write_json(outroot/f"{method}_runtime.json", {"method":method,"load_seconds":load_seconds,"rescoring_seconds":time.perf_counter()-t_method,"quant_config":qcfg,**memory_snapshot("loaded")})
        del model; del wrapper; clear_gpu(); print("PASS —",method,"validated output complete")

if __name__ == "__main__": main()
