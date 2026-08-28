#!/usr/bin/env python3
"""Generate the main thesis-facing figures from reproduced analysis tables."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from common import (
    BNB_METHODS,
    LLAMA_MODEL,
    METHOD_LABELS,
    MISTRAL_METHODS,
    MISTRAL_MODEL,
    ensure_output_dirs,
    load_or_build_canonical,
    repo_root_from,
)
from bootstrap_confidence_intervals import run as run_bootstrap
from boundary_diagnostics import run as run_boundary
from calibration_loo import run as run_loo
from decision_preservation import run as run_decisions
from vram_tradeoff import run as run_vram


def _save(fig, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _ensure_tables(root: Path, out: Path) -> None:
    t = out / "tables"
    needed = [
        t / "TABLE_PROMPT_CLUSTER_BOOTSTRAP_CI.csv",
        t / "TABLE_PROMPT_LEVEL_DECISION_AGREEMENT.csv",
        t / "TABLE_BOUNDARY_HEADROOM_DIRECTIONAL_PUSH_BINS.csv",
        t / "TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_RAW.csv",
        t / "FINAL_TABLE_PRESERVATION_VS_MEMORY.csv",
    ]
    if not needed[0].is_file():
        run_bootstrap(root, out)
    if not needed[1].is_file():
        run_decisions(root, out)
    if not needed[2].is_file():
        run_boundary(root, out)
    if not needed[3].is_file():
        run_loo(root, out)
    if not needed[4].is_file():
        run_vram(root, out)


def cross_model_ci_figures(out: Path, fig_dir: Path) -> None:
    ci = pd.read_csv(out / "tables" / "TABLE_PROMPT_CLUSTER_BOOTSTRAP_CI.csv")
    for metric, ylabel, title, stem, scale in [
        (
            "mll_mae",
            "Mean absolute MLL error vs FP16",
            "Cross-model likelihood fidelity",
            "FIG_CROSS_MODEL_MLL_MAE_CI",
            1.0,
        ),
        (
            "decision_agreement",
            "FP16-reference decision agreement (%)",
            "Cross-model PromptKeeper decision preservation",
            "FIG_CROSS_MODEL_DECISION_AGREEMENT_CI",
            100.0,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        x = np.arange(len(BNB_METHODS))
        off = 0.11
        for dx, model, label in [
            (-off, MISTRAL_MODEL, "Mistral"),
            (off, LLAMA_MODEL, "Llama"),
        ]:
            z = (
                ci[(ci["model"] == model) & (ci["metric"] == metric)]
                .set_index("method")
                .loc[BNB_METHODS]
                .reset_index()
            )
            y = scale * z["estimate"].to_numpy(float)
            lo = scale * z["ci_low"].to_numpy(float)
            hi = scale * z["ci_high"].to_numpy(float)
            ax.errorbar(x + dx, y, yerr=[y - lo, hi - y], fmt="o", capsize=4, label=label)
        ax.set_xticks(x, [METHOD_LABELS[m] for m in BNB_METHODS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        _save(fig, fig_dir, stem)


def mll_scatter_example(root: Path, out: Path, fig_dir: Path) -> None:
    m, _ = load_or_build_canonical(root, out)
    prompt = "babyagi_txt"
    methods = BNB_METHODS
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()
    for ax, method in zip(axes, methods):
        s = m[(m["method"] == method) & (m["prompt"] == prompt)]
        ax.scatter(s["fp16_mll"], s["quant_mll"], s=38, alpha=0.75)
        lo = min(float(s["fp16_mll"].min()), float(s["quant_mll"].min()))
        hi = max(float(s["fp16_mll"].max()), float(s["quant_mll"].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        ax.set_title(METHOD_LABELS[method])
        ax.set_xlabel("FP16 MLL")
        ax.set_ylabel("Quantized MLL")
        ax.grid(alpha=0.2)
    fig.suptitle("Mistral babyagi_txt: FP16 vs quantized MLL", fontsize=15)
    fig.tight_layout()
    _save(fig, fig_dir, "FIG_MISTRAL_babyagi_txt_FP16_VS_BNB_MLL_SCATTERS")


def agreement_heatmap(out: Path, fig_dir: Path, model: str, methods: list[str], stem: str) -> None:
    d = pd.read_csv(out / "tables" / "TABLE_PROMPT_LEVEL_DECISION_AGREEMENT.csv")
    p = (
        d[(d["model"] == model) & d["method"].isin(methods)]
        .pivot(index="prompt", columns="method", values="decision_agreement")
        .reindex(columns=methods)
    )
    p = p.loc[p.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9.5, max(6.0, 0.42 * len(p) + 2)))
    im = ax.imshow(100 * p.to_numpy(float), aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(methods)), [METHOD_LABELS[m] for m in methods], rotation=20)
    ax.set_yticks(range(len(p)), p.index, fontsize=8)
    for i in range(len(p)):
        for j in range(len(methods)):
            ax.text(j, i, f"{100 * p.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"{model}: prompt-level FP16-reference decision agreement (%)")
    ax.set_xlabel("Quantized surrogate")
    ax.set_ylabel("System prompt")
    fig.colorbar(im, ax=ax, label="Agreement (%)")
    fig.tight_layout()
    _save(fig, fig_dir, stem)


def _stable_jitter(df: pd.DataFrame) -> np.ndarray:
    h = pd.util.hash_pandas_object(df[["prompt", "query_file"]], index=False).to_numpy(dtype=np.uint64)
    return (h % 1000) / 1000.0 - 0.5


def llama_boundary_overview(root: Path, out: Path, fig_dir: Path) -> None:
    _, l = load_or_build_canonical(root, out)
    ref = l[l["method"] == "int8"][
        ["prompt", "query_file", "fp16_log_lr", "fp16_log_threshold", "fp16_detected"]
    ].copy()
    ref["method"] = "fp16"
    ref["signed_distance"] = ref["fp16_log_lr"] - ref["fp16_log_threshold"]
    ref["reference_disagreement"] = False
    tables = {"fp16": ref}
    for method in BNB_METHODS:
        q = l[l["method"] == method][
            [
                "prompt", "query_file", "quant_log_lr", "quant_log_threshold",
                "fp16_detected", "quant_detected",
            ]
        ].copy()
        q["method"] = method
        q["signed_distance"] = q["quant_log_lr"] - q["quant_log_threshold"]
        q["reference_disagreement"] = q["fp16_detected"] != q["quant_detected"]
        tables[method] = q

    order = (
        ref.assign(a=ref["signed_distance"].abs())
        .groupby("prompt")["a"]
        .median()
        .sort_values()
        .index.tolist()
    )
    p2y = {p: i for i, p in enumerate(order)}
    all_dist = pd.concat([tables[m]["signed_distance"] for m in ["fp16"] + BNB_METHODS])
    lim = max(1.0, float(np.quantile(np.abs(all_dist.replace([np.inf, -np.inf], np.nan).dropna()), 0.995)))

    # 3 panels on top + 2 centred below to avoid the empty lower-right quadrant.
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 6, figure=fig)
    slots = {
        "fp16": gs[0, 0:2],
        "int8": gs[0, 2:4],
        "int4_nf4": gs[0, 4:6],
        "int4_nf4_nodq": gs[1, 1:3],
        "int4_fp4": gs[1, 3:5],
    }
    axes = {}
    for method in ["fp16"] + BNB_METHODS:
        ax = fig.add_subplot(slots[method], sharex=axes.get("fp16"), sharey=axes.get("fp16"))
        if method == "fp16":
            axes["fp16"] = ax
        d = tables[method].copy()
        d["y"] = d["prompt"].map(p2y).astype(float)
        d["yp"] = d["y"] + 0.28 * _stable_jitter(d)
        no = d[~d["reference_disagreement"]]
        bad = d[d["reference_disagreement"]]
        ax.scatter(no["signed_distance"], no["yp"], s=18, alpha=0.55, linewidths=0)
        if len(bad):
            ax.scatter(bad["signed_distance"], bad["yp"], s=42, marker="x", linewidths=1.4)
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_xscale("symlog", linthresh=0.15, base=10)
        ax.set_xlim(-lim, lim)
        ax.set_title(
            f"{METHOD_LABELS[method]} | disagreements={int(d['reference_disagreement'].sum())}"
        )
        ax.grid(alpha=0.15)
        if method in {"fp16", "int4_nf4_nodq"}:
            ax.set_yticks(range(len(order)), order, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
    fig.supxlabel("Signed log-LR distance from each method's own decision boundary")
    fig.supylabel("System prompt")
    fig.suptitle(f"{LLAMA_MODEL}: decision-boundary positions", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=[0.03, 0.03, 1, 0.95])
    _save(fig, fig_dir, "LLAMA_BOUNDARY_OVERVIEW")


def boundary_heatmap(out: Path, fig_dir: Path) -> None:
    z = pd.read_csv(out / "tables" / "TABLE_BOUNDARY_HEADROOM_DIRECTIONAL_PUSH_BINS.csv")
    z = z[z["model"] == MISTRAL_MODEL]
    methods = MISTRAL_METHODS
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9), sharex=True, sharey=True)
    axes = axes.flatten()
    vmax = max(1.0, 100 * float(z["reference_disagreement_rate"].max()))
    im = None
    for ax, method in zip(axes, methods):
        s = z[z["method"] == method]
        p = s.pivot(index="push_q", columns="headroom_q", values="reference_disagreement_rate").reindex(index=[1,2,3,4], columns=[1,2,3,4])
        n = s.pivot(index="push_q", columns="headroom_q", values="n").reindex(index=[1,2,3,4], columns=[1,2,3,4])
        im = ax.imshow(100 * p.to_numpy(float), origin="lower", vmin=0, vmax=vmax, cmap="Reds")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100*p.iloc[i,j]:.1f}%\nn={int(n.iloc[i,j])}", ha="center", va="center", fontsize=7.2)
        ax.set_title(METHOD_LABELS[method])
        ax.set_xticks(range(4), ["Q1 near", "Q2", "Q3", "Q4 far"], rotation=20)
        ax.set_yticks(range(4), ["Q1 lower push", "Q2", "Q3", "Q4 higher push"])
    fig.supxlabel("FP16 boundary headroom (within prompt)")
    fig.supylabel("Directional push toward the decision boundary (within prompt)")
    fig.suptitle(
        f"{MISTRAL_MODEL}: FP16-reference decision disagreement\nby boundary headroom and directional push",
        fontsize=16,
        fontweight="bold",
    )
    fig.subplots_adjust(
        left=0.10, right=0.90, bottom=0.12, top=0.88,
        wspace=0.30, hspace=0.28,
    )
    cax = fig.add_axes([0.92, 0.18, 0.015, 0.62])
    fig.colorbar(im, cax=cax, label="Reference disagreement (%)")
    _save(fig, fig_dir, "FIG_MISTRAL_ALL6_HEADROOM_DIRECTIONAL_PUSH_HEATMAP")


def threshold_loo_figure(out: Path, fig_dir: Path, model: str, methods: list[str], stem: str) -> None:
    raw = pd.read_csv(out / "tables" / "TABLE_QUANT_THRESHOLD_SHIFT_VS_FP16_LOO_RANGE_RAW.csv")
    z = raw[raw["model"] == model].copy()
    prompts = sorted(z["prompt"].unique())
    if len(methods) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    axes = np.asarray(axes).flatten()
    for ax, method in zip(axes, methods):
        s = z[z["method"] == method].copy()
        s["prompt"] = pd.Categorical(s["prompt"], categories=prompts, ordered=True)
        s = s.sort_values("prompt").reset_index(drop=True)
        x = np.arange(len(s))
        outside = s["outside_fp16_loo_sensitivity_range"].astype(bool).to_numpy()
        ax.fill_between(x, s["loo_shift_min"], s["loo_shift_max"], alpha=0.25, label="FP16 LOO sensitivity range")
        ax.axhline(0, linestyle="--", linewidth=1.1, label="No threshold shift")
        ax.scatter(x, s["quant_threshold_shift"], s=52, zorder=5, label="Quantized threshold shift")
        if outside.any():
            ax.scatter(
                x[outside],
                s.loc[outside, "quant_threshold_shift"],
                s=110,
                facecolors="none",
                edgecolors="red",
                linewidths=1.6,
                zorder=6,
                label="Outside FP16 LOO range",
            )
        ax.set_title(f"{METHOD_LABELS[method]} - {int(outside.sum())}/{len(s)} outside LOO range")
        ax.set_xticks(x, s["prompt"].astype(str), rotation=60, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle(f"{model}: quantization-induced threshold movement vs FP16 calibration sensitivity", fontsize=16, fontweight="bold")
    fig.text(0.015, 0.5, "Log-threshold shift (quantized - FP16)", rotation="vertical", va="center")
    fig.text(0.5, 0.012, "Blue shading is the deterministic minimum-to-maximum FP16 leave-one-calibration-response range; it is not a confidence interval.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0.03, 0.035, 1, 0.94])
    _save(fig, fig_dir, stem)


def memory_tradeoff(out: Path, fig_dir: Path) -> None:
    d = pd.read_csv(out / "tables" / "FINAL_TABLE_PRESERVATION_VS_MEMORY.csv")
    d = d[d["method"].isin(BNB_METHODS)].copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    for model, marker, label in [(MISTRAL_MODEL, "o", "Mistral"), (LLAMA_MODEL, "s", "Llama")]:
        s = d[d["model"] == model]
        ax.scatter(s["memory_saving_vs_fp16_pct"], s["mll_mae"], marker=marker, s=70, label=label)
        for row in s.itertuples(index=False):
            ax.annotate(METHOD_LABELS[row.method], (row.memory_saving_vs_fp16_pct, row.mll_mae), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Loaded GPU VRAM saving relative to FP16 (%)")
    ax.set_ylabel("MLL MAE relative to FP16")
    ax.set_title("Cross-model likelihood preservation vs loaded GPU-memory saving")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir, "FIG_CROSS_MODEL_PRESERVATION_MEMORY")


def run(repo_root: Path, output_root: Path) -> None:
    dirs = ensure_output_dirs(output_root)
    _ensure_tables(repo_root, output_root)
    fig_dir = dirs["figures"]

    cross_model_ci_figures(output_root, fig_dir)
    mll_scatter_example(repo_root, output_root, fig_dir)
    agreement_heatmap(output_root, fig_dir, MISTRAL_MODEL, MISTRAL_METHODS, "FIG_MISTRAL_PROMPT_METHOD_AGREEMENT_HEATMAP")
    agreement_heatmap(output_root, fig_dir, LLAMA_MODEL, BNB_METHODS, "FIG_LLAMA_PROMPT_METHOD_AGREEMENT_HEATMAP")
    llama_boundary_overview(repo_root, output_root, fig_dir)
    boundary_heatmap(output_root, fig_dir)
    threshold_loo_figure(output_root, fig_dir, LLAMA_MODEL, BNB_METHODS, "FIG_LLAMA_THRESHOLD_SHIFT_VS_FP16_CALIBRATION_LOO")
    threshold_loo_figure(output_root, fig_dir, MISTRAL_MODEL, MISTRAL_METHODS, "FIG_MISTRAL_THRESHOLD_SHIFT_VS_FP16_CALIBRATION_LOO")
    memory_tradeoff(output_root, fig_dir)
    print(f"PASS - main figures written to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    root = repo_root_from(args.repo_root)
    output = args.output_root or (root / "results" / "reproduced" / "analysis")
    run(root, output)


if __name__ == "__main__":
    main()
