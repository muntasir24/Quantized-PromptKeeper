from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def repo_root(value=None) -> Path:
    return Path(value).expanduser().resolve() if value else Path(__file__).resolve().parents[1]


def add_repo_imports(root: Path) -> None:
    for p in [root, root / "analysis"]:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def expected(root: Path) -> dict:
    path = root / "validation" / "expected_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_checksum_file(root: Path) -> list[tuple[str, Path]]:
    path = root / "data" / "metadata" / "SHA256SUMS.txt"
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        digest, rel = raw.split(maxsplit=1)
        rows.append((digest, root / rel.strip()))
    return rows


def assert_close(actual: float, target: float, tol: float, label: str) -> None:
    if not np.isclose(float(actual), float(target), atol=tol, rtol=0.0):
        raise AssertionError(f"{label}: expected {target}, got {actual}, tolerance={tol}")


def sorted_cases(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.sort_values(keys).reset_index(drop=True)


def assert_same_cases(ref: pd.DataFrame, other: pd.DataFrame, keys: list[str], label: str) -> None:
    r = sorted_cases(ref, keys)
    o = sorted_cases(other, keys)
    if len(r) != len(o):
        raise AssertionError(f"{label}: row count differs ({len(r)} vs {len(o)})")
    if not r[keys].equals(o[keys]):
        bad = pd.concat([r[keys], o[keys]], axis=1).head(10)
        raise AssertionError(f"{label}: frozen case keys differ\n{bad}")


def print_pass(message: str) -> None:
    print(f"PASS - {message}")
