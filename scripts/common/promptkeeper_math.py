"""PromptKeeper Gaussian likelihood-ratio mathematics.

The threshold solver is the numerical stabilization used in the thesis experiments:
solve the same PromptKeeper rejection-area equation with a bracketed Brent root search
in log-likelihood-ratio space.  It changes the numerical solver, not the statistical
hypothesis test.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def fit_four(zero_scores, other_scores) -> tuple[float, float, float, float]:
    zero = np.asarray(zero_scores, dtype=float)
    other = np.asarray(other_scores, dtype=float)
    if zero.size < 2 or other.size < 2:
        raise ValueError("Need at least two zero and two other calibration scores")
    zm, zs = norm.fit(zero)
    om, os_ = norm.fit(other)
    if zs <= 0 or os_ <= 0:
        raise ValueError("Degenerate calibration variance")
    return float(zm), float(zs), float(om), float(os_)


def derive_mll_given_lr(lr: float, params) -> tuple[float | None, float | None]:
    zm, zs, om, os_ = map(float, params)
    if lr <= 0:
        raise ValueError("Likelihood ratio must be positive")
    A = os_ ** 2 - zs ** 2
    B = 2 * (zs ** 2 * om - zm * os_ ** 2)
    C = (
        zm ** 2 * os_ ** 2
        - zs ** 2 * om ** 2
        - 2 * zs ** 2 * os_ ** 2 * np.log(os_ * lr / zs)
    )
    if abs(A) < 1e-14:
        if abs(B) < 1e-14:
            return None, None
        x = -C / B
        return float(x), float(x)
    D = B ** 2 - 4 * A * C
    if D < 0:
        return None, None
    q = np.sqrt(D)
    x1, x2 = (-B - q) / (2 * A), (-B + q) / (2 * A)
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


def threshold_log(params, alpha: float = 0.05) -> float:
    """Solve for PromptKeeper's LR threshold and return log(threshold).

    The final analysis code scanned [-60, 60] to find a finite sign-changing bracket,
    then used Brent's method.  This is more robust than relying on a single initial guess.
    """
    grid = np.linspace(-60.0, 60.0, 1201)
    vals = np.asarray([area_minus_alpha(x, params, alpha) for x in grid])
    idx = np.where(
        np.isfinite(vals[:-1])
        & np.isfinite(vals[1:])
        & (vals[:-1] * vals[1:] <= 0)
    )[0]
    if not len(idx):
        raise RuntimeError("Could not bracket the log likelihood-ratio threshold")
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


def log_lr_value(mll: float, params) -> float:
    zm, zs, om, os_ = map(float, params)
    return float(norm.logpdf(mll, om, os_) - norm.logpdf(mll, zm, zs))


def agreement_class(fp16_detected: bool, quant_detected: bool) -> str:
    if fp16_detected and quant_detected:
        return "both_detect"
    if (not fp16_detected) and (not quant_detected):
        return "both_miss"
    if (not fp16_detected) and quant_detected:
        return "quant_only"
    return "fp16_only"
