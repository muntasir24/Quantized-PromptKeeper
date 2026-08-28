#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _common import parse_checksum_file, print_pass, repo_root, sha256


def run(root: Path) -> int:
    rows = parse_checksum_file(root)
    failures = []
    for wanted, path in rows:
        if not path.is_file():
            failures.append(f"missing: {path.relative_to(root)}")
            continue
        got = sha256(path)
        if got != wanted:
            failures.append(f"hash mismatch: {path.relative_to(root)} expected={wanted} got={got}")
    if failures:
        raise AssertionError("Public data checksum validation failed:\n" + "\n".join(failures))
    print_pass(f"{len(rows)} public data files match recorded SHA-256 hashes")
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=None)
    a = p.parse_args()
    run(repo_root(a.repo_root))


if __name__ == "__main__":
    main()
