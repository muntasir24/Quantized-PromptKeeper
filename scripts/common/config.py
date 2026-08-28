from __future__ import annotations

from pathlib import Path
from typing import Any


def find_repo_root(start: Path | None = None) -> Path:
    """Find the assembled repository root.

    The part-3 ZIP contains only ``scripts/``.  After all parts are merged, the root
    also contains ``configs/`` and ``data/``.  For a standalone part-3 test, cwd is
    used if no assembled root can be found.
    """
    p = (start or Path(__file__).resolve()).resolve()
    candidates = [p] + list(p.parents)
    for c in candidates:
        if (c / "configs").is_dir() and (c / "scripts").is_dir():
            return c
    return Path.cwd().resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError("PyYAML is required: pip install pyyaml") from e
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def load_family_config(family: str, repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or find_repo_root()
    family = family.lower()
    if family not in {"mistral", "llama"}:
        raise ValueError("family must be 'mistral' or 'llama'")
    return load_yaml(root / "configs" / f"{family}.yaml")
