from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Pytest imports test modules during collection, before fixtures run.  Add the
# repository import paths immediately so validation and analysis modules are visible.
_ROOT = Path(__file__).resolve().parents[1]
for _p in [_ROOT, _ROOT / "validation", _ROOT / "analysis"]:
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _ROOT
