# FAQ

## Is FP16 the ground truth for whether a response leaked the prompt?

No. FP16 is the **reference scorer** for this quantization-fidelity experiment. The project does not contain independent semantic leakage labels for every response.

## Did quantized models generate new attack responses?

No. The paired surrogate experiment freezes responses generated under FP16 and re-scores the exact same response text with each surrogate.

## Why is recalibration required?

Quantization changes likelihood distributions. Every surrogate therefore re-scores the same saved calibration responses and obtains its own zero/other fits and threshold.

## Why use Spearman correlation within each prompt?

Prompt-specific MLL scales differ. Within-prompt ranking asks the more relevant question: does the surrogate order responses similarly to FP16 under the same protected prompt?

## Why 20,000 bootstrap repetitions?

That is the frozen final analysis setting. System prompts are resampled as clusters so all cases belonging to a sampled prompt remain together.

## Are NF4 and NF4-noDQ identical?

They use the same NF4 representation but differ in whether double quantization is applied to scaling values. They produced very similar results in this study, but they remain separate experimental conditions.

## Why are GPTQ/AWQ only on Mistral?

They were validated as additional Mistral methods and were not run as Llama replications. Cross-model common-method conclusions therefore use the four shared BitsAndBytes conditions.

## Can I reproduce the final tables without a GPU?

Yes. That is the recommended first step:

```bash
pip install -r requirements.txt
python analysis/run_all.py --repo-root .
```

## Does a fresh GPU rerun have to generate exactly the historical response strings?

No. It must follow the same protocol and then keep **its own** FP16 responses frozen across all surrogate scoring.

## Is the calibration LOO blue range a 95% confidence interval?

No. It is a deterministic minimum-to-maximum threshold-shift range obtained by leaving out one FP16 calibration response at a time.

## Are boundary headroom and directional push PromptKeeper metrics?

No. They are study-defined diagnostics added to analyse where quantization-induced decision disagreements occur.

## Is loaded VRAM the full deployment cost?

No. It measures loaded allocated GPU model memory, not all application memory, KV cache, request batching, networking or other deployment components.
