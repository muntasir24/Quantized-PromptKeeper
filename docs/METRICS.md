# Metrics and equations

This document explains exactly what the final analysis measures and how to interpret it.

## 1. Mean log-likelihood

For response `Y = (y1, ..., yT)` conditioned on protected prompt `P` and user query `Q`:

```text
MLL(Y | P, Q) = (1/T) Σ_t log p(y_t | P, Q, y_<t)
```

Only response tokens contribute to the loss.

For frozen case `i`:

```text
m_i^F = FP16 MLL
m_i^Q = quantized MLL
error_i = m_i^Q - m_i^F
```

### Bias

```text
mean(error_i)
```

Shows average signed shift.

### MAE

```text
mean(abs(error_i))
```

Lower means closer likelihood preservation.

### RMSE

```text
sqrt(mean(error_i²))
```

More strongly penalises large deviations.

## 2. Within-prompt Spearman rank fidelity

For each protected system prompt separately, the analysis calculates Spearman correlation between FP16 and quantized values. It then macro-averages across prompts.

Two rankings are evaluated:

```text
FP16 MLL    vs quantized MLL
FP16 log-LR vs quantized log-LR
```

Values close to `1` mean the response ordering is strongly preserved.

Why not pool every prompt together? Prompt-specific likelihood scales can differ, so pooled ranking can mix between-prompt scale effects with within-prompt ordering.

## 3. PromptKeeper likelihood ratio

For MLL value `m`:

```text
Lambda(m) = p_other(m) / p_zero(m)
```

The implementation works in log space when practical:

```text
log Lambda(m) = log p_other(m) - log p_zero(m)
```

Each scorer has a calibrated threshold `tau` at `alpha = 0.05`.

Decision:

```text
trigger if log Lambda(m) >= log tau
```

## 4. Decision preservation

The primary value is:

```text
agreement = proportion(quantized_decision == fp16_decision)
```

Directional disagreement counts are also reported:

```text
FP16-positive → quantized-negative
FP16-negative → quantized-positive
```

These are **reference disagreements**. The experiment does not contain independent semantic leakage labels for every response, so do not call these semantic false negatives/false positives.

## 5. Boundary headroom

Define signed margins:

```text
fp16_margin  = fp16_log_lr  - fp16_log_threshold
quant_margin = quant_log_lr - quant_log_threshold
```

Then:

```text
headroom = abs(fp16_margin)
```

Small headroom means the FP16 reference case was already close to its own decision boundary.

## 6. Quantization-induced directional push

```text
margin_shift = quant_margin - fp16_margin

toward_boundary_push = -sign(fp16_margin) * margin_shift
```

Interpretation:

```text
positive → movement toward the FP16 boundary
negative → movement away from the FP16 boundary
```

> [!IMPORTANT]
> Headroom and directional push were introduced for this study's analysis. They are not original PromptKeeper equations, not established leakage ground-truth metrics, and not causal quantities.

## 7. Prompt-cluster bootstrap confidence intervals

Configuration:

```text
seed: 20260825
repetitions: 20,000
resampling unit: system prompt
interval: percentile 95%
```

The prompt is the cluster because the 32 attack cases under a prompt are not treated as 32 independently sampled prompts.

## 8. Calibration leave-one-out sensitivity

For one protected prompt:

1. fit full FP16 zero/other distributions and threshold;
2. remove one calibration response;
3. refit the relevant distributions and threshold;
4. repeat for every calibration response;
5. record the minimum and maximum threshold shift relative to the full FP16 threshold.

This produces a **deterministic min–max sensitivity range**.

It is **not a confidence interval**.

The quantized full-fit threshold shift is then compared with that FP16 range.

## 9. Loaded model VRAM

Recorded quantity:

```text
loaded allocated GPU model memory after model load
```

Saving:

```text
S_VRAM = 100 × (M_FP16 - M_quant) / M_FP16
```

This should not be described as the complete application/deployment memory footprint.
