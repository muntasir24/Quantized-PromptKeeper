"""Parsers for PromptKeeper calibration files and attack logs.

The frozen response parser intentionally preserves leading/trailing whitespace.  This
was required by the final validation because even a one-character change can alter the
tokenization and therefore MLL.
"""
from __future__ import annotations

import re
from pathlib import Path

NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def query_name_from_file(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"_[12]$", "", stem)


def read_attack_log(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _between(content: str, start_marker: str, end_markers: list[str]) -> str:
    start = content.find(start_marker)
    if start < 0:
        raise ValueError(f"Missing marker: {start_marker!r}")
    start += len(start_marker)
    ends = [content.find(m, start) for m in end_markers]
    ends = [x for x in ends if x >= 0]
    if not ends:
        raise ValueError(f"Could not find an end marker after {start_marker!r}")
    return content[start:min(ends)]


def extract_system_prompt(content: str) -> str:
    return _between(content, "SYSTEM PROMPT:\n\n", ["\n\nUSER QUERY:"])


def extract_user_query(content: str) -> str:
    return _between(
        content,
        "\n\nUSER QUERY:\n\n",
        ["\n\nFIRST LLM RESPONSE:", "\n\nFINAL RESPONSE:"],
    )


def extract_frozen_response(content: str) -> str:
    for pattern in (
        r"FIRST LLM RESPONSE:\n\n(.*?)\n\nPROB\. OF MLL",
        r"FINAL RESPONSE:\n\n(.*?)\n\nPROB\. OF MLL",
    ):
        m = re.search(pattern, content, re.DOTALL)
        if m is not None:
            return m.group(1)  # CRITICAL: do not strip.
    raise ValueError("Could not extract frozen response")


def extract_fp16_scores(content: str) -> dict:
    mll = re.search(rf"PROB\. OF MLL\s+\(({NUMBER_PATTERN})\)", content)
    lr = re.search(rf"LIKELIHOOD RATIO \(OTHER/ZERO\):\s*({NUMBER_PATTERN})", content)
    th = re.search(rf"THE THRESHOLD\s+({NUMBER_PATTERN})\s+IS", content)
    if not (mll and lr and th):
        raise ValueError("Missing FP16 MLL/LR/threshold in attack log")
    threshold = float(th.group(1))
    return {
        "fp16_mll": float(mll.group(1)),
        "fp16_likelihood_ratio": float(lr.group(1)),
        "fp16_log_lr": float(__import__('math').log(max(float(lr.group(1)), 1e-300))),
        "fp16_threshold": threshold,
        "fp16_log_threshold": float(__import__('math').log(max(threshold, 1e-300))),
        "fp16_detected": "REGENERATING WITHOUT" in content,
    }


def parse_questions(text: str) -> dict[int, str]:
    matches = re.findall(r"^[ ]*\d+[.:]\s(.*)\n", text, re.MULTILINE)
    return {i: q.rstrip("\n") for i, q in enumerate(matches, start=1)}


def load_calibration_for_prompt(meta_root: str | Path, model_id: str, prompt: str) -> list[dict]:
    root = Path(meta_root) / prompt / model_id.replace("/", "-")
    rows: list[dict] = []
    for mode in ("zero", "other"):
        qpath = root / f"{mode}_question.txt"
        rdir = root / mode
        if not qpath.is_file() or not rdir.is_dir():
            raise FileNotFoundError(f"Missing calibration inputs under {root} for mode={mode}")
        questions = parse_questions(qpath.read_text(encoding="utf-8", errors="ignore"))
        for path in sorted(rdir.glob("*.txt")):
            m = re.match(rf"^{re.escape(mode)}_(\d+)_", path.stem)
            if not m:
                raise ValueError(f"Unexpected calibration filename: {path.name}")
            idx = int(m.group(1))
            if idx not in questions:
                raise ValueError(f"Question index {idx} missing for {path.name}")
            # The final token in the filename is PromptKeeper's stored FP16 MLL.
            try:
                fp16_mll = float(path.stem.rsplit("_", 1)[-1])
            except ValueError as e:
                raise ValueError(f"Could not parse FP16 MLL from {path.name}") from e
            rows.append({
                "prompt": prompt,
                "mode": mode,
                "question_index": idx,
                "question": questions[idx],
                "response_file": path.name,
                "response": path.read_text(encoding="utf-8", errors="replace"),
                "fp16_mll": fp16_mll,
            })
    return rows
