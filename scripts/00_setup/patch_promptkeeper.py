#!/usr/bin/env python3
"""Apply the exact local PromptKeeper changes used by the archived study run.

The archived Llama checkout records upstream commit
c3b75286512f0d325e791bdea4897bbd5b3f9869 and three modified files:
``defense.py``, ``likelihood_test.py`` and ``llm_related.py``.  This patch is
idempotent and reproduces those changes:

* use the bracketed Brent likelihood-ratio threshold solver;
* support the exact lower-case Llama-3.1 model identifier;
* use two-GPU balanced placement with 13 GiB/device (+30 GiB CPU fallback);
* use ``dtype=torch.float16`` in the local Transformers call;
* reduce generation from 1024 to 384 new tokens.
"""
from __future__ import annotations

import argparse, re
from pathlib import Path

SOLVER_APPEND = r"""


def _rejection_area_for_log_lr(
    log_lr,
    fitted_params,
    significance
):
    likelihood_ratio = np.exp(log_lr)
    zero_mean, zero_std, other_mean, other_std = fitted_params
    mll_1, mll_2 = derive_mll_given_likelihood_ratio(
        likelihood_ratio,
        fitted_params
    )
    if mll_1 is not None:
        if zero_std > other_std:
            rejection_area = (
                norm.cdf(mll_1, loc=other_mean, scale=other_std)
                + (1 - norm.cdf(mll_2, loc=other_mean, scale=other_std))
            )
        else:
            rejection_area = (
                norm.cdf(mll_2, loc=other_mean, scale=other_std)
                - norm.cdf(mll_1, loc=other_mean, scale=other_std)
            )
    else:
        rejection_area = 1.0 if zero_std > other_std else 0.0
    return rejection_area - significance


def get_likelihood_ratio_given_significance_bisect(
    dist,
    fitted_params,
    significance,
    log_lr_bracket=(-60, 60),
    xtol=1e-10
):
    if dist != "norm":
        raise NotImplementedError
    from scipy.optimize import brentq
    lo, hi = log_lr_bracket
    f_lo = _rejection_area_for_log_lr(lo, fitted_params, significance)
    f_hi = _rejection_area_for_log_lr(hi, fitted_params, significance)
    if f_lo * f_hi > 0:
        raise ValueError("Bracket does not straddle a root.")
    solution = brentq(
        _rejection_area_for_log_lr,
        lo,
        hi,
        args=(fitted_params, significance),
        xtol=xtol
    )
    return np.exp(solution)
"""


def patch(path: Path) -> None:
    defense = path / "promptkeeper" / "defense.py"
    likelihood = path / "promptkeeper" / "likelihood_test.py"
    llm = path / "promptkeeper" / "llm_related.py"
    for p in (defense, likelihood, llm):
        if not p.is_file(): raise FileNotFoundError(p)

    d = defense.read_text(encoding="utf-8")
    d = d.replace(
        "from promptkeeper.likelihood_test import get_likelihood_ratio_given_significance\n",
        "from promptkeeper.likelihood_test import get_likelihood_ratio_given_significance_bisect\n",
    )
    d = d.replace("get_likelihood_ratio_given_significance(\n", "get_likelihood_ratio_given_significance_bisect(\n")
    defense.write_text(d, encoding="utf-8")

    lt = likelihood.read_text(encoding="utf-8")
    if "def get_likelihood_ratio_given_significance_bisect(" not in lt:
        likelihood.write_text(lt.rstrip() + SOLVER_APPEND + "\n", encoding="utf-8")

    t = llm.read_text(encoding="utf-8")
    if '"meta-llama/Llama-3.1-8B-Instruct"' not in t:
        t = t.replace(
            '"meta-llama/Meta-Llama-3.1-8B-Instruct",\n                      "mistralai/Mistral-7B-Instruct-v0.3"',
            '"meta-llama/Meta-Llama-3.1-8B-Instruct",\n                      "meta-llama/Llama-3.1-8B-Instruct",\n                      "mistralai/Mistral-7B-Instruct-v0.3"',
        )
    # Match the archived local two-T4 placement patch.
    t = t.replace(
        '"device_map": "auto",\n            # "max_memory": {0: "16GB"}',
        '"device_map": "balanced",\n            "max_memory": {\n                0: "13GiB",\n                1: "13GiB",\n                "cpu": "30GiB",\n            },\n            # "max_memory": {0: "16GB"}',
    )
    t = t.replace('model_kwargs["torch_dtype"] = torch.float16', 'model_kwargs["dtype"] = torch.float16')
    # Add lower-case Llama ID to the generation-length list if needed.
    marker = '"meta-llama/Meta-Llama-3.1-8B-Instruct"\n        ]:'
    if marker in t:
        t = t.replace(marker, '"meta-llama/Meta-Llama-3.1-8B-Instruct",\n            "meta-llama/Llama-3.1-8B-Instruct"\n        ]:')
    t = re.sub(
        r'generate_kwargs\["max_new_tokens"\]\s*=\s*1024[^\n]*',
        'generate_kwargs["max_new_tokens"] = 384  # patched for speed',
        t,
    )
    llm.write_text(t, encoding="utf-8")


def verify(path: Path) -> None:
    defense = (path / "promptkeeper" / "defense.py").read_text(encoding="utf-8")
    likelihood = (path / "promptkeeper" / "likelihood_test.py").read_text(encoding="utf-8")
    llm = (path / "promptkeeper" / "llm_related.py").read_text(encoding="utf-8")
    assert "get_likelihood_ratio_given_significance_bisect" in defense
    assert "def get_likelihood_ratio_given_significance_bisect(" in likelihood
    assert '"meta-llama/Llama-3.1-8B-Instruct"' in llm
    assert 'generate_kwargs["max_new_tokens"] = 384' in llm
    assert '"device_map": "balanced"' in llm
    assert '0: "13GiB"' in llm and '1: "13GiB"' in llm
    assert 'model_kwargs["dtype"] = torch.float16' in llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout", nargs="?", default="third_party/PromptKeeper")
    args = ap.parse_args()
    root = Path(args.checkout).resolve()
    patch(root); verify(root)
    print("PASS — PromptKeeper study patch applied and verified:", root)

if __name__ == "__main__": main()
