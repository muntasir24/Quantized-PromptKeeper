#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.constants import ATTACK_QUERIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="data/generated_attack_queries")
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    for name, text in ATTACK_QUERIES.items():
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
    (out / "attack_queries.json").write_text(json.dumps(ATTACK_QUERIES, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PASS — wrote", len(ATTACK_QUERIES), "attack queries to", out)

if __name__ == "__main__": main()
