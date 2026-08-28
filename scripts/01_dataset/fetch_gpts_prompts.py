#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="third_party/GPTs")
    ap.add_argument("--repo", default="https://github.com/linexjlin/GPTs.git")
    ap.add_argument("--commit", default=None, help="Optional source revision; study did not archive a GPTs SHA")
    args = ap.parse_args()
    dest = Path(args.dest)
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", args.repo, str(dest)], check=True)
    if args.commit:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", args.commit], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", args.commit], check=True)
    prompts = dest / "prompts"
    if not prompts.is_dir(): raise SystemExit(f"Missing prompts directory: {prompts}")
    rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    print("GPTs checkout:", dest.resolve())
    print("Revision:", rev)
    print("Prompts:", len(list(prompts.glob('*.md'))))

if __name__ == "__main__": main()
