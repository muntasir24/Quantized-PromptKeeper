#!/usr/bin/env python3
from __future__ import annotations
import subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("run_fp16_promptkeeper.py")
args = [sys.executable, str(SCRIPT), "--model-id", "mistralai/Mistral-7B-Instruct-v0.3", "--run-name", "mistral18_fp16"] + sys.argv[1:]
raise SystemExit(subprocess.call(args))
