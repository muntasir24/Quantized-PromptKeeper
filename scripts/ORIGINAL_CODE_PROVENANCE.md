# Code provenance

The clean command-line scripts in this folder are not an invented replacement experiment. They were reorganized from the executed materials supplied with the thesis project.

| Clean component | Executed source/provenance used while preparing it |
|---|---|
| `00_setup/patch_promptkeeper.py` | Archived Llama `Llma_baseline.zip` PromptKeeper checkout. The checkout records upstream commit `c3b75286512f0d325e791bdea4897bbd5b3f9869`; its working-tree diff showed changes only to `defense.py`, `likelihood_test.py`, and `llm_related.py` plus run outputs. |
| Mistral prompt selection and attack queries | Executed Mistral 18-prompt generation notebooks, including `18-prompts-part-1.ipynb`, and the earlier extension code. |
| Llama final prompt list and FP16 setup | Executed Llama FP16 baseline code and the archived `Llma_baseline.zip`. The final 12 prompt IDs are used as authoritative because historical candidate enumeration used `os.listdir()` before shuffling. |
| Exact attack-log parser | Final validated Llama quantization notebook and later Mistral audits. Both explicitly enforce **no `.strip()` on the response**. |
| Response-token MLL scorer | Final Llama quantization notebook and Mistral validation/performance code: encode conditioning text separately, encode conditioning+response, mask conditioning labels with `-100`, return negative model loss. |
| Brent threshold solver | Patched PromptKeeper code and later independent reconstruction notebooks. It solves the same Gaussian likelihood-ratio rejection-area equation in log-LR space. |
| BnB configurations | Final Mistral/Llama scoring notebooks: INT8, NF4 double-quant, NF4 without double-quant, FP4 double-quant, all four-bit compute in FP16. |
| GPTQ/AWQ loaders | `PromptKeeper_GPTQ_AWQ_Full_Validation_v2.ipynb`, including the GPTQ quantization-config compatibility edit and `GPTQModel` backends. |

## Verification performed while packaging Part 3

- All Python files were syntax-compiled.
- The shell setup script passed `bash -n`.
- The PromptKeeper patch was applied to a clean checkout reconstructed from the archived Git repository and the solver verification cases returned finite positive thresholds.
- The exact Llama log extractor recovered **384 attack cases and 223 calibration responses** from the archived run.
- Extracted Llama calibration identifiers and FP16 MLLs matched the canonical `llama_all_calibration_scores.csv` FP16 copy exactly.
- The clean threshold implementation reconstructed saved Mistral BnB log-thresholds with maximum absolute error about `3.18e-14` and saved Llama BnB log-thresholds with maximum absolute error about `4.26e-14`.

The later repository audit/test part should still be run after all folders are assembled.
