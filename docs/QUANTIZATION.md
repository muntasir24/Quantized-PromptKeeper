# Quantization methods

This repository compares multiple reduced-precision scorers against an FP16 reference.

## BitsAndBytes methods shared by both model families

### INT8

```python
BitsAndBytesConfig(load_in_8bit=True)
```

This is the least aggressive quantization configuration in the study and produced the strongest likelihood fidelity among the evaluated methods.

### NF4

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

NF4 uses 4-bit NormalFloat weights with double quantization of scaling information.

### NF4-noDQ

Same NF4 weight representation, but:

```python
bnb_4bit_use_double_quant=False
```

This condition isolates whether double quantization materially changes PromptKeeper scoring.

### FP4

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="fp4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

## Additional Mistral methods

### GPTQ-4bit

Checkpoint:

```text
RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit
```

### AWQ-4bit

Checkpoint:

```text
solidrust/Mistral-7B-Instruct-v0.3-AWQ
```

These were validated as additional **Mistral** methods. They were not run as Llama replications, so they should not be included in cross-model common-method claims.

## Important distinction: weight precision vs scoring fidelity

Smaller weight representation does not directly tell us whether PromptKeeper will preserve:

- response MLL values;
- within-prompt response ranking;
- calibrated log-LR values;
- final decisions.

That is why the experiment measures those quantities directly rather than treating generic model benchmark quality as a substitute.

## Exact machine-readable configuration

See:

```text
configs/quantization.yaml
scripts/common/models.py
```
