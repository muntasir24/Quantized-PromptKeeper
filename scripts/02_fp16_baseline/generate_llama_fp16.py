#!/usr/bin/env python3
from __future__ import annotations
import subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("run_fp16_promptkeeper.py")
args = [sys.executable, str(SCRIPT), "--model-id", "meta-llama/Llama-3.1-8B-Instruct", "--run-name", "llama31_8b_instruct_fresh12"] + sys.argv[1:]
raise SystemExit(subprocess.call(args))
