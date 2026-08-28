#!/usr/bin/env python3
from __future__ import annotations
import subprocess, sys
from pathlib import Path
script = Path(__file__).with_name("score_bnb.py")
cmd = [sys.executable, str(script), "--family", "mistral"] + sys.argv[1:]
raise SystemExit(subprocess.call(cmd))
