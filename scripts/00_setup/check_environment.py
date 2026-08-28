#!/usr/bin/env python3
from __future__ import annotations

import argparse, importlib, os, platform, sys


def version(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "installed")
    except Exception as e:
        return f"MISSING ({e.__class__.__name__})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-two-gpus", action="store_true")
    ap.add_argument("--require-hf-token", action="store_true")
    args = ap.parse_args()

    print("Python:", platform.python_version())
    for name in ["numpy", "pandas", "scipy", "torch", "transformers", "accelerate", "bitsandbytes", "yaml"]:
        print(f"{name:14s}", version(name))

    try:
        import torch
        print("CUDA available:", torch.cuda.is_available())
        print("GPU count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}:", torch.cuda.get_device_name(i))
        if args.require_two_gpus and torch.cuda.device_count() < 2:
            raise SystemExit("Two GPUs requested but fewer than two are visible.")
    except ImportError:
        if args.require_two_gpus:
            raise SystemExit("PyTorch/CUDA is required for the requested check.")

    token_present = bool(os.environ.get("HF_TOKEN"))
    print("HF_TOKEN:", "set" if token_present else "not set (value never printed)")
    if args.require_hf_token and not token_present:
        raise SystemExit("Set HF_TOKEN or configure the corresponding Kaggle secret.")

    print("Environment preflight complete.")

if __name__ == "__main__": main()
