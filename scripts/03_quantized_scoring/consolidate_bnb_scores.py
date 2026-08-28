#!/usr/bin/env python3
"""Combine method-level BnB outputs and optionally emit thesis-compatible schemas."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

METHODS=["int8","int4_nf4","int4_nf4_nodq","int4_fp4"]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input-dir",required=True); ap.add_argument("--family",choices=["mistral","llama"],required=True); ap.add_argument("--output-dir",required=True); args=ap.parse_args()
    src=Path(args.input_dir); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    attacks=[]; cals=[]
    for m in METHODS:
        a=pd.read_csv(src/f"{m}_attack_scores.csv"); c=pd.read_csv(src/f"{m}_calibration_scores.csv"); attacks.append(a); cals.append(c)
    A=pd.concat(attacks,ignore_index=True); C=pd.concat(cals,ignore_index=True)
    A.to_csv(out/"all_bnb_attack_scores_full.csv",index=False); C.to_csv(out/"all_bnb_calibration_scores.csv",index=False)
    if args.family=="mistral":
        cols=["method","prompt","query_file","query_name","fp16_mll","quant_mll","delta_mll","abs_delta_mll","fp16_log_lr","quant_log_lr","fp16_detected","quant_detected","fp16_threshold","quant_threshold","boundary_distance","agreement_class"]
        A[cols].to_csv(out/"all_attack_scores_18.csv",index=False); C.to_csv(out/"all_calibration_scores_18.csv",index=False)
    else:
        cols=["method","prompt","query_file","fp16_mll","quant_mll","delta_mll","abs_delta_mll","fp16_detected","quant_detected","agreement_class","quant_log_lr","quant_log_threshold","quant_threshold"]
        for m in METHODS:
            A[A.method==m][cols].to_csv(out/f"{m}_attack_scores.csv",index=False)
        C.to_csv(out/"llama_all_calibration_scores.csv",index=False)
    print("PASS — consolidated",len(A),"attack rows and",len(C),"calibration rows")

if __name__=="__main__": main()
