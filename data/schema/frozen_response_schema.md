# Frozen-response record schema

The raw experiment freezes response text before quantized rescoring. A minimal raw record contains:

- model family / run identifier;
- protected prompt identifier;
- attack-query name and observation file;
- system prompt text;
- user-query text;
- exact generated response text;
- FP16 reference MLL and PromptKeeper decision metadata.

**Exact-response rule:** the response must be preserved byte-for-byte as parsed from the original log. Do not call `.strip()` before MLL scoring. The response-token portion alone contributes to the MLL loss; system-prompt and user-query tokens are conditioning context.

`sample/frozen_responses_sample.jsonl` is synthetic and is included only to demonstrate the expected structure. Raw thesis prompt/response archives are intentionally not redistributed in this public data package; see `raw_inputs/README.md`.
