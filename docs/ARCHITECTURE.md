# Architecture and experimental flow

## 1. Surrogate-selection experiment

The experiment isolates the **likelihood scorer** as the changed component.

```mermaid
flowchart TD
    P[Protected system prompt] --> G[FP16 reference generation]
    Q[Attack query] --> G
    G --> Y[Generated candidate response]
    Y --> F[Freeze exact response]
    F --> S1[FP16 scoring]
    F --> S2[Quantized surrogate scoring]
    C[Saved calibration responses] --> C1[FP16 calibration]
    C --> C2[Surrogate calibration]
    C1 --> T1[FP16 threshold]
    C2 --> T2[Surrogate-specific threshold]
    S1 --> D1[FP16 decision]
    T1 --> D1
    S2 --> D2[Quantized decision]
    T2 --> D2
    D1 --> E[Fidelity evaluation]
    D2 --> E
```

### Why freeze the response?

If FP16 and the quantized model each generate a different response, a likelihood difference mixes two effects: changed generation and changed scorer. Freezing the response isolates scorer fidelity.

## 2. PromptKeeper scoring

For response tokens `Y = (y1, ..., yT)` conditioned on protected prompt `P` and query `Q`:

```text
MLL(Y | P, Q) = (1/T) Σ_t log p(y_t | P, Q, y_<t)
```

Implementation detail: the prompt/query tokens remain in the model context but are masked with `-100` labels, so the loss is computed only over response tokens.

## 3. Calibration

For each protected prompt and scorer, PromptKeeper forms two calibration MLL distributions:

```text
zero  ~ Normal(mu_zero, sigma_zero²)
other ~ Normal(mu_other, sigma_other²)
```

The likelihood-ratio statistic is:

```text
Lambda(m) = p_other(m) / p_zero(m)
```

The decision threshold is calibrated at significance `alpha = 0.05`.

Every surrogate is recalibrated independently from the same saved calibration responses.

## 4. Proposed deployment interpretation

The thesis also motivates a dynamic-prompt/RAG setting where the effective protected context can change between requests. The experimentally validated contribution here is the **surrogate scorer comparison**. A full dynamic-RAG end-to-end deployment was proposed as future deployment architecture rather than experimentally validated end to end.

```mermaid
flowchart LR
    A[Query + application state] --> B[Dynamic protected context / RAG]
    B --> C[Primary LLM]
    C --> D[Candidate response]
    B --> E[Quantized PromptKeeper scorer]
    D --> E
    E --> F{Leakage trigger?}
    F -->|No| G[Return response]
    F -->|Yes| H[Apply defence / regenerate]
```
