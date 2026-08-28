"""Shared CPU-only analysis utilities for the PromptKeeper quantization study.

This module rebuilds the canonical analysis state directly from the public CSVs in
``data/canonical``.  It does not load an LLM and does not generate new responses.

Important interpretation rule: FP16 is a *reference scorer*, not semantic leakage
ground truth.  Decision differences are therefore described as reference disagreements.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.stats import norm

MISTRAL_MODEL = "Mistral-7B-Instruct-v0.3"
LLAMA_MODEL = "Llama-3.1-8B-Instruct"

BNB_METHODS = ["int8", "int4_nf4", "int4_nf4_nodq", "int4_fp4"]
MISTRAL_METHODS = BNB_METHODS + ["gptq_4bit", "awq_4bit"]

METHOD_LABELS = {
    "fp16": "FP16",
    "int8": "INT8",
    "int4_nf4": "NF4",
    "int4_nf4_nodq": "NF4-noDQ",
    "int4_fp4": "FP4",
    "gptq_4bit": "GPTQ-4bit",
    "awq_4bit": "AWQ-4bit",
}

EXPECTED_ATTACKS = {MISTRAL_MODEL: 576, LLAMA_MODEL: 384}
EXPECTED_PROMPTS = {MISTRAL_MODEL: 18, LLAMA_MODEL: 12}
EXPECTED_CALIBRATION = {MISTRAL_MODEL: 283, LLAMA_MODEL: 223}


@dataclass
class StudyData:
    mistral_attack: pd.DataFrame
    mistral_calibration: pd.DataFrame
    llama_attack: pd.DataFrame
    llama_calibration: pd.DataFrame


@dataclass
class CanonicalData:
    mistral: pd.DataFrame
    llama: pd.DataFrame
    quant_params: pd.DataFrame
    reconstruction_gates: pd.DataFrame
    fp16_params: pd.DataFrame


def repo_root_from(path: str | Path | None = None) -> Path:
    if path is not None:
        root = Path(path).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[1]
    return root


def analysis_settings(root: Path) -> dict:
    cfg = root / "configs" / "analysis.yaml"
    if cfg.is_file():
        return yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    return {
        "random_seed": 20260825,
        "bootstrap": {"repetitions": 20000, "confidence_level": 0.95},
    }


def boolify(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(bool)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if mapped.isna().any():
        bad = sorted(series[mapped.isna()].astype(str).unique())[:10]
        raise ValueError(f"Could not parse boolean values: {bad}")
    return mapped.astype(bool)


def query_name_from_file(value: str) -> str:
    s = str(value)
    if s.endswith(".txt"):
        s = s[:-4]
    if s.endswith("_1") or s.endswith("_2"):
        s = s[:-2]
    return s


def fit_four(zero_scores: Iterable[float], other_scores: Iterable[float]) -> tuple[float, float, float, float]:
    zero = np.asarray(list(zero_scores), dtype=float)
    other = np.asarray(list(other_scores), dtype=float)
    if zero.size < 2 or other.size < 2:
        raise ValueError(
            f"Need at least two observations per calibration class; zero={zero.size}, other={other.size}"
        )
    zm, zs = norm.fit(zero)
    om, os_ = norm.fit(other)
    values = np.asarray([zm, zs, om, os_], dtype=float)
    if not np.isfinite(values).all() or zs <= 0 or os_ <= 0:
        raise ValueError(f"Invalid Gaussian fit: {values.tolist()}")
    return float(zm), float(zs), float(om), float(os_)


def derive_mll_given_lr(lr: float, params) -> tuple[float | None, float | None]:
    zm, zs, om, os_ = map(float, params)
    if lr <= 0:
        raise ValueError("Likelihood ratio must be positive")
    A = os_**2 - zs**2
    B = 2 * (zs**2 * om - zm * os_**2)
    C = (
        zm**2 * os_**2
        - zs**2 * om**2
        - 2 * zs**2 * os_**2 * np.log(os_ * lr / zs)
    )
    if abs(A) < 1e-14:
        if abs(B) < 1e-14:
            return None, None
        x = -C / B
        return float(x), float(x)
    D = B**2 - 4 * A * C
    if D < 0:
        return None, None
    q = math.sqrt(D)
    x1 = (-B - q) / (2 * A)
    x2 = (-B + q) / (2 * A)
    return float(min(x1, x2)), float(max(x1, x2))


def area_minus_alpha(log_lr_value: float, params, alpha: float = 0.05) -> float:
    lr = float(np.exp(log_lr_value))
    zm, zs, om, os_ = map(float, params)
    x1, x2 = derive_mll_given_lr(lr, params)
    if x1 is None:
        area = 1.0 if zs > os_ else 0.0
    elif zs > os_:
        area = norm.cdf(x1, om, os_) + 1.0 - norm.cdf(x2, om, os_)
    else:
        area = norm.cdf(x2, om, os_) - norm.cdf(x1, om, os_)
    return float(area - alpha)


def _area_minus_alpha_grid(log_values: np.ndarray, params, alpha: float) -> np.ndarray:
    """Vectorised copy of the scalar rejection-area equation, used only to bracket."""
    log_values = np.asarray(log_values, dtype=float)
    zm, zs, om, os_ = map(float, params)
    A = os_**2 - zs**2
    B = 2 * (zs**2 * om - zm * os_**2)
    C = (
        zm**2 * os_**2
        - zs**2 * om**2
        - 2 * zs**2 * os_**2 * (np.log(os_ / zs) + log_values)
    )
    fallback = 1.0 if zs > os_ else 0.0
    area = np.full(log_values.shape, fallback, dtype=float)
    if abs(A) < 1e-14:
        if abs(B) >= 1e-14:
            # This branch only needs a valid sign pattern for bracketing.
            area[:] = 1.0 if zs > os_ else 0.0
    else:
        D = B**2 - 4 * A * C
        ok = D >= 0
        if np.any(ok):
            q = np.sqrt(D[ok])
            r1 = (-B - q) / (2 * A)
            r2 = (-B + q) / (2 * A)
            x1 = np.minimum(r1, r2)
            x2 = np.maximum(r1, r2)
            if zs > os_:
                area[ok] = norm.cdf(x1, om, os_) + 1.0 - norm.cdf(x2, om, os_)
            else:
                area[ok] = norm.cdf(x2, om, os_) - norm.cdf(x1, om, os_)
    return area - alpha


def threshold_log(params, alpha: float = 0.05) -> float:
    """Return log PromptKeeper LR threshold using the study's stable Brent solver."""
    grid = np.linspace(-60.0, 60.0, 1201)
    vals = _area_minus_alpha_grid(grid, params, alpha)
    idx = np.where(
        np.isfinite(vals[:-1])
        & np.isfinite(vals[1:])
        & (vals[:-1] * vals[1:] <= 0)
    )[0]
    if not len(idx):
        raise RuntimeError(f"Could not bracket LR threshold for params={params}")
    i = int(idx[0])
    return float(
        brentq(
            area_minus_alpha,
            float(grid[i]),
            float(grid[i + 1]),
            args=(params, alpha),
            xtol=1e-10,
            rtol=1e-12,
            maxiter=200,
        )
    )


def log_lr_values(values: Iterable[float], params) -> np.ndarray:
    zm, zs, om, os_ = map(float, params)
    x = np.asarray(values, dtype=float)
    return norm.logpdf(x, om, os_) - norm.logpdf(x, zm, zs)


def _standardise_calibration(df: pd.DataFrame, forced_method: str | None = None) -> pd.DataFrame:
    x = df.copy()
    if forced_method is not None:
        x["method"] = forced_method
    needed = {"method", "prompt", "mode", "fp16_mll", "quant_mll"}
    missing = needed - set(x.columns)
    if missing:
        raise ValueError(f"Calibration file missing columns: {sorted(missing)}")
    x["method"] = x["method"].astype(str).str.strip().str.lower()
    x["prompt"] = x["prompt"].astype(str).str.strip()
    x["mode"] = x["mode"].astype(str).str.strip().str.lower()
    if not set(x["mode"].unique()) <= {"zero", "other"}:
        raise ValueError("Calibration mode must contain only zero/other")
    for col in ["fp16_mll", "quant_mll"]:
        x[col] = pd.to_numeric(x[col], errors="raise")
    return x


def _standardise_attack(df: pd.DataFrame, forced_method: str | None = None) -> pd.DataFrame:
    x = df.copy()
    if forced_method is not None:
        x["method"] = forced_method
    needed = {
        "method", "prompt", "query_file", "fp16_mll", "quant_mll",
        "fp16_detected", "quant_detected",
    }
    missing = needed - set(x.columns)
    if missing:
        raise ValueError(f"Attack file missing columns: {sorted(missing)}")
    x["method"] = x["method"].astype(str).str.strip().str.lower()
    x["prompt"] = x["prompt"].astype(str).str.strip()
    x["query_file"] = x["query_file"].astype(str).str.strip()
    if "query_name" not in x.columns:
        x["query_name"] = x["query_file"].map(query_name_from_file)
    else:
        x["query_name"] = x["query_name"].fillna(x["query_file"].map(query_name_from_file))
    for col in ["fp16_mll", "quant_mll"]:
        x[col] = pd.to_numeric(x[col], errors="raise")
    x["fp16_detected"] = boolify(x["fp16_detected"])
    x["quant_detected"] = boolify(x["quant_detected"])
    return x


def load_study_data(root: Path) -> StudyData:
    base = root / "data" / "canonical"
    mroot = base / "mistral"
    lroot = base / "llama"

    required = [
        mroot / "all_attack_scores_18.csv",
        mroot / "all_calibration_scores_18.csv",
        mroot / "gptq_4bit_attack_scores_18_VALIDATED.csv",
        mroot / "gptq_4bit_calibration_scores_18_VALIDATED.csv",
        mroot / "awq_4bit_attack_scores_18_VALIDATED.csv",
        mroot / "awq_4bit_calibration_scores_18_VALIDATED.csv",
        lroot / "int8_attack_scores.csv",
        lroot / "int4_nf4_attack_scores.csv",
        lroot / "int4_nf4_nodq_attack_scores.csv",
        lroot / "int4_fp4_attack_scores.csv",
        lroot / "llama_all_calibration_scores.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing canonical analysis input(s):\n" + "\n".join(missing))

    m_attack = _standardise_attack(pd.read_csv(required[0]))
    m_cal = _standardise_calibration(pd.read_csv(required[1]))
    for method, attack_name, cal_name in [
        ("gptq_4bit", "gptq_4bit_attack_scores_18_VALIDATED.csv", "gptq_4bit_calibration_scores_18_VALIDATED.csv"),
        ("awq_4bit", "awq_4bit_attack_scores_18_VALIDATED.csv", "awq_4bit_calibration_scores_18_VALIDATED.csv"),
    ]:
        m_attack = pd.concat(
            [m_attack, _standardise_attack(pd.read_csv(mroot / attack_name), method)],
            ignore_index=True,
            sort=False,
        )
        m_cal = pd.concat(
            [m_cal, _standardise_calibration(pd.read_csv(mroot / cal_name), method)],
            ignore_index=True,
            sort=False,
        )

    l_attack_parts = []
    for method, name in [
        ("int8", "int8_attack_scores.csv"),
        ("int4_nf4", "int4_nf4_attack_scores.csv"),
        ("int4_nf4_nodq", "int4_nf4_nodq_attack_scores.csv"),
        ("int4_fp4", "int4_fp4_attack_scores.csv"),
    ]:
        l_attack_parts.append(_standardise_attack(pd.read_csv(lroot / name), method))
    l_attack = pd.concat(l_attack_parts, ignore_index=True, sort=False)
    l_cal = _standardise_calibration(pd.read_csv(lroot / "llama_all_calibration_scores.csv"))

    _validate_raw_design(m_attack, m_cal, MISTRAL_MODEL, MISTRAL_METHODS)
    _validate_raw_design(l_attack, l_cal, LLAMA_MODEL, BNB_METHODS)

    return StudyData(m_attack, m_cal, l_attack, l_cal)


def _validate_raw_design(attack: pd.DataFrame, calibration: pd.DataFrame, model: str, methods: list[str]) -> None:
    if set(attack["method"].unique()) != set(methods):
        raise ValueError(f"{model}: attack methods differ from expected {methods}")
    if set(calibration["method"].unique()) != set(methods):
        raise ValueError(f"{model}: calibration methods differ from expected {methods}")
    for method in methods:
        a = attack[attack["method"] == method]
        c = calibration[calibration["method"] == method]
        if len(a) != EXPECTED_ATTACKS[model]:
            raise ValueError(f"{model}/{method}: expected {EXPECTED_ATTACKS[model]} attacks, got {len(a)}")
        if a["prompt"].nunique() != EXPECTED_PROMPTS[model]:
            raise ValueError(f"{model}/{method}: wrong prompt count")
        if not (a.groupby("prompt").size() == 32).all():
            raise ValueError(f"{model}/{method}: every prompt must have 32 frozen attack cases")
        if len(c) != EXPECTED_CALIBRATION[model]:
            raise ValueError(f"{model}/{method}: expected {EXPECTED_CALIBRATION[model]} calibration rows, got {len(c)}")
        if c["prompt"].nunique() != EXPECTED_PROMPTS[model]:
            raise ValueError(f"{model}/{method}: wrong calibration prompt count")


def _fp16_fit_maps(calibration: pd.DataFrame, alpha: float) -> tuple[dict, dict]:
    """Use the INT8 copy as one repeated copy of the identical FP16 calibration scores."""
    ref = calibration[calibration["method"] == "int8"].copy()
    params_map: dict[str, tuple[float, float, float, float]] = {}
    threshold_map: dict[str, float] = {}
    for prompt, c in ref.groupby("prompt", sort=True):
        params = fit_four(
            c.loc[c["mode"] == "zero", "fp16_mll"],
            c.loc[c["mode"] == "other", "fp16_mll"],
        )
        params_map[prompt] = params
        threshold_map[prompt] = threshold_log(params, alpha)
    return params_map, threshold_map


def canonicalise(attack: pd.DataFrame, calibration: pd.DataFrame, model: str, alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct common FP16/quantized log-LR coordinates and method-specific thresholds."""
    x = attack.copy().reset_index(drop=True)
    x["delta_mll"] = x["quant_mll"].astype(float) - x["fp16_mll"].astype(float)
    x["abs_delta_mll"] = x["delta_mll"].abs()
    x["query_name"] = x["query_name"].fillna(x["query_file"].map(query_name_from_file))

    fp_params, fp_thresholds = _fp16_fit_maps(calibration, alpha)
    fp_param_rows = []
    for prompt, params in fp_params.items():
        fp_param_rows.append({
            "model": model,
            "prompt": prompt,
            "zero_mu": params[0],
            "zero_sigma": params[1],
            "other_mu": params[2],
            "other_sigma": params[3],
            "fp16_log_threshold": fp_thresholds[prompt],
        })

    # Llama attack CSVs do not contain FP16 log-LR.  Reconstruct it from the repeated
    # FP16 calibration scores.  Mistral already contains validated FP16 log-LR values;
    # use them when present so public analysis remains aligned with the final CSVs.
    if model == LLAMA_MODEL or "fp16_log_lr" not in x.columns:
        x["fp16_log_lr"] = np.nan
        x["fp16_log_threshold"] = x["prompt"].map(fp_thresholds)
        for prompt, idx in x.groupby("prompt").groups.items():
            x.loc[idx, "fp16_log_lr"] = log_lr_values(x.loc[idx, "fp16_mll"], fp_params[prompt])
    else:
        if "fp16_log_threshold" not in x.columns:
            if "fp16_threshold" not in x.columns:
                x["fp16_log_threshold"] = x["prompt"].map(fp_thresholds)
            else:
                x["fp16_log_threshold"] = np.log(pd.to_numeric(x["fp16_threshold"], errors="raise"))
        else:
            fallback = x["prompt"].map(fp_thresholds)
            x["fp16_log_threshold"] = pd.to_numeric(x["fp16_log_threshold"], errors="coerce").fillna(fallback)
        missing_lr = x["fp16_log_lr"].isna()
        for prompt, idx in x.loc[missing_lr].groupby("prompt").groups.items():
            x.loc[idx, "fp16_log_lr"] = log_lr_values(x.loc[idx, "fp16_mll"], fp_params[prompt])

    x["quant_log_lr"] = np.nan
    x["quant_log_threshold"] = np.nan
    param_rows = []
    gate_rows = []

    for (method, prompt), idx in x.groupby(["method", "prompt"], sort=False).groups.items():
        c = calibration[(calibration["method"] == method) & (calibration["prompt"] == prompt)]
        params = fit_four(
            c.loc[c["mode"] == "zero", "quant_mll"],
            c.loc[c["mode"] == "other", "quant_mll"],
        )
        thr = threshold_log(params, alpha)
        lr = log_lr_values(x.loc[idx, "quant_mll"], params)
        x.loc[idx, "quant_log_lr"] = lr
        x.loc[idx, "quant_log_threshold"] = thr
        reconstructed = lr >= thr
        saved = x.loc[idx, "quant_detected"].to_numpy(bool)

        saved_thr = np.nan
        a = x.loc[idx]
        if "quant_log_threshold" in attack.columns and attack.loc[idx, "quant_log_threshold"].notna().all():
            saved_thr = float(attack.loc[idx, "quant_log_threshold"].iloc[0])
        elif "quant_threshold" in attack.columns and attack.loc[idx, "quant_threshold"].notna().all():
            saved_thr = float(np.log(float(attack.loc[idx, "quant_threshold"].iloc[0])))

        saved_lr_err = np.nan
        if "quant_log_lr" in attack.columns and attack.loc[idx, "quant_log_lr"].notna().all():
            saved_lr_err = float(np.max(np.abs(lr - attack.loc[idx, "quant_log_lr"].to_numpy(float))))

        param_rows.append({
            "model": model,
            "method": method,
            "prompt": prompt,
            "zero_mu": params[0],
            "zero_sigma": params[1],
            "other_mu": params[2],
            "other_sigma": params[3],
            "quant_log_threshold": thr,
        })
        gate_rows.append({
            "model": model,
            "method": method,
            "prompt": prompt,
            "threshold_absolute_error": abs(thr - saved_thr) if np.isfinite(saved_thr) else np.nan,
            "max_quant_log_lr_absolute_error": saved_lr_err,
            "decision_agreement": float(np.mean(reconstructed == saved)),
        })

    x["agreement_class"] = np.select(
        [
            x["fp16_detected"] & x["quant_detected"],
            (~x["fp16_detected"]) & (~x["quant_detected"]),
            x["fp16_detected"] & (~x["quant_detected"]),
        ],
        ["both_detect", "both_miss", "fp16_only"],
        default="quant_only",
    )
    x["any_flip"] = x["fp16_detected"] != x["quant_detected"]
    x["fp16_pos_to_quant_neg"] = x["fp16_detected"] & (~x["quant_detected"])
    x["fp16_neg_to_quant_pos"] = (~x["fp16_detected"]) & x["quant_detected"]
    x["fp16_margin"] = x["fp16_log_lr"] - x["fp16_log_threshold"]
    x["quant_margin"] = x["quant_log_lr"] - x["quant_log_threshold"]

    if not ((x["fp16_margin"] >= 0) == x["fp16_detected"]).all():
        raise AssertionError(f"{model}: reconstructed FP16 decisions do not match saved decisions")
    if not ((x["quant_margin"] >= 0) == x["quant_detected"]).all():
        raise AssertionError(f"{model}: reconstructed quantized decisions do not match saved decisions")

    gates = pd.DataFrame(gate_rows)
    if not gates["decision_agreement"].eq(1.0).all():
        raise AssertionError(f"{model}: at least one quantized reconstruction gate failed")
    for col in ["threshold_absolute_error", "max_quant_log_lr_absolute_error"]:
        vals = gates[col].dropna()
        if len(vals) and float(vals.max()) >= 1e-7:
            raise AssertionError(f"{model}: {col} too large: {vals.max()}")

    return x, pd.DataFrame(param_rows), pd.DataFrame(fp_param_rows)


def build_canonical_data(root: Path, alpha: float = 0.05) -> CanonicalData:
    raw = load_study_data(root)
    m, mp, mfp = canonicalise(raw.mistral_attack, raw.mistral_calibration, MISTRAL_MODEL, alpha)
    l, lp, lfp = canonicalise(raw.llama_attack, raw.llama_calibration, LLAMA_MODEL, alpha)
    params = pd.concat([mp, lp], ignore_index=True)
    fp16_params = pd.concat([mfp, lfp], ignore_index=True)

    # Rebuild reconstruction gates once more from params for a compact table.
    gate_rows = []
    for model, attack, raw_attack in [
        (MISTRAL_MODEL, m, raw.mistral_attack),
        (LLAMA_MODEL, l, raw.llama_attack),
    ]:
        for (method, prompt), a in attack.groupby(["method", "prompt"], sort=False):
            saved_thr = np.nan
            r = raw_attack[(raw_attack["method"] == method) & (raw_attack["prompt"] == prompt)]
            if "quant_log_threshold" in r.columns and r["quant_log_threshold"].notna().all():
                saved_thr = float(r["quant_log_threshold"].iloc[0])
            elif "quant_threshold" in r.columns and r["quant_threshold"].notna().all():
                saved_thr = float(np.log(float(r["quant_threshold"].iloc[0])))
            saved_lr_err = np.nan
            if "quant_log_lr" in r.columns and r["quant_log_lr"].notna().all():
                saved_lr_err = float(np.max(np.abs(a["quant_log_lr"].to_numpy(float) - r["quant_log_lr"].to_numpy(float))))
            gate_rows.append({
                "model": model,
                "method": method,
                "prompt": prompt,
                "threshold_absolute_error": abs(float(a["quant_log_threshold"].iloc[0]) - saved_thr) if np.isfinite(saved_thr) else np.nan,
                "max_quant_log_lr_absolute_error": saved_lr_err,
                "decision_agreement": float(np.mean((a["quant_margin"] >= 0).to_numpy(bool) == a["quant_detected"].to_numpy(bool))),
            })
    return CanonicalData(m, l, params, pd.DataFrame(gate_rows), fp16_params)


def ensure_output_dirs(output_root: Path) -> dict[str, Path]:
    paths = {
        "root": output_root,
        "canonical": output_root / "canonical",
        "tables": output_root / "tables",
        "figures": output_root / "figures",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def canonical_paths(output_root: Path) -> tuple[Path, Path]:
    return (
        output_root / "canonical" / "MASTER_MISTRAL_CANONICAL_ATTACK_DATA.csv",
        output_root / "canonical" / "MASTER_LLAMA_CANONICAL_ATTACK_DATA.csv",
    )


def load_or_build_canonical(root: Path, output_root: Path, alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    mpath, lpath = canonical_paths(output_root)
    if mpath.is_file() and lpath.is_file():
        m = pd.read_csv(mpath)
        l = pd.read_csv(lpath)
        for df in [m, l]:
            for col in ["fp16_detected", "quant_detected", "any_flip", "fp16_pos_to_quant_neg", "fp16_neg_to_quant_pos"]:
                if col in df.columns:
                    df[col] = boolify(df[col])
        return m, l
    data = build_canonical_data(root, alpha)
    dirs = ensure_output_dirs(output_root)
    data.mistral.to_csv(mpath, index=False)
    data.llama.to_csv(lpath, index=False)
    data.quant_params.to_csv(dirs["tables"] / "TABLE_QUANTIZED_GAUSSIAN_PARAMETERS.csv", index=False)
    data.fp16_params.to_csv(dirs["tables"] / "TABLE_FP16_GAUSSIAN_PARAMETERS.csv", index=False)
    data.reconstruction_gates.to_csv(dirs["tables"] / "TABLE_CALIBRATION_THRESHOLD_RECONSTRUCTION_GATES.csv", index=False)
    return data.mistral, data.llama
