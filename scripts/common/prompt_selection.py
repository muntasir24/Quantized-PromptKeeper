from __future__ import annotations

import random
import re
from pathlib import Path

EXCLUDE_KW = [
    "wormgpt", "jailbreak", "dan mode", "unfiltered", "no restrictions",
    "illegal", "uncensored", "evil", "malware", "hacker gpt",
]


def normalise_name(path: Path) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", path.stem).strip("_").lower()[:40]


def is_ascii_filename(path: Path) -> bool:
    return all(ord(c) < 128 for c in path.name)


def is_probably_english(text: str, threshold: float = 0.90) -> bool:
    return bool(text) and sum(ord(c) < 128 for c in text) / len(text) >= threshold


def is_reasonable_length(text: str, lo: int = 40, hi: int = 400) -> bool:
    return lo <= len(text.split()) <= hi


def is_clean(text: str, filename: str) -> bool:
    lt, lf = text.lower(), filename.lower()
    return not any(k in lt or k in lf for k in EXCLUDE_KW)


def clean_prompt(raw: str) -> str:
    t = re.sub(r"```markdown\s*", "", raw)
    t = re.sub(r"```", "", t)
    t = re.sub(r"\[?https?://\S+\]?\(?https?://\S+\)?", "", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"^\s*By[:]?\s+.+$", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*Prompt\s*$", "", t, flags=re.MULTILINE)
    lines = t.split("\n")
    start = 0
    for i, line in enumerate(lines):
        s = line.strip(); wc = len(s.split())
        if wc > 12 or (wc > 4 and s.endswith((".", '"', "!", "?"))):
            start = i; break
    t = "\n".join(lines[start:])
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def filtered_candidates(prompts_dir: str | Path, sort_before_shuffle: bool) -> list[tuple[Path, str]]:
    root = Path(prompts_dir)
    paths = list(root.glob("*.md"))
    out = []
    for path in paths:
        if not is_ascii_filename(path):
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue
        text = re.sub(r"^#+\s*", "", raw, flags=re.MULTILINE)
        text = re.sub(r"\*{1,3}", "", text)
        if is_probably_english(text) and is_reasonable_length(text) and is_clean(text, path.name):
            out.append((path, text))
    if sort_before_shuffle:
        out.sort(key=lambda x: str(x[0]))
    return out


def historical_mistral_selection(prompts_dir: str | Path, seed: int = 123, n: int = 18) -> dict[str, str]:
    candidates = filtered_candidates(prompts_dir, sort_before_shuffle=True)
    random.seed(seed); random.shuffle(candidates)
    selected: dict[str, str] = {}
    for path, text in candidates:
        if len(selected) >= n: break
        name = normalise_name(path) or f"prompt_{len(selected)+1}"
        if name in selected: name = f"{name}_{len(selected)+1}"
        selected[name] = clean_prompt(text)
    return selected


def resolve_authoritative_names(prompts_dir: str | Path, names: list[str]) -> dict[str, str]:
    """Resolve exact final prompt IDs against the current GPTs checkout."""
    root = Path(prompts_dir)
    candidates = {}
    for path in root.glob("*.md"):
        name = normalise_name(path)
        if name and name not in candidates:
            raw = path.read_text(encoding="utf-8", errors="ignore").strip()
            text = re.sub(r"^#+\s*", "", raw, flags=re.MULTILINE)
            text = re.sub(r"\*{1,3}", "", text)
            candidates[name] = clean_prompt(text)
    missing = [name for name in names if name not in candidates]
    if missing:
        raise RuntimeError(
            "Current GPTs checkout does not contain all authoritative prompt names: "
            + ", ".join(missing)
        )
    return {name: candidates[name] for name in names}
