# Raw baseline archives (local-only inputs)

The original thesis rerun used raw FP16 baseline archives and PromptKeeper logs containing exact generated responses and, in some cases, source system-prompt text. They are **not bundled in this GitHub-ready public data package**.

Reasons:

1. exact analysis reproduction does not require them; the canonical numerical CSVs are included under `../canonical/`;
2. the protected prompts were sourced from the third-party `linexjlin/GPTs` collection;
3. the upstream GPTs and PromptKeeper repository roots inspected for this package did not display a LICENSE file, so this package avoids republishing raw third-party prompt material by default.

For an author-side exact raw rerun, place your local copies here using these names:

```text
ground_truth_fp16_baseline.pkl
new_prompts_fp16_baseline.pkl
18_new_prompts_fp16_baseline.pkl
Llma_baseline.zip
```

Use `baseline_archive_manifest.json` to verify SHA-256 hashes against the original files used while preparing this repository.

For a clean third-party replication, later repository scripts will fetch upstream sources and generate a new FP16 baseline before quantized rescoring. Fresh generation is scientifically equivalent to the protocol but is not expected to reproduce every original response byte-for-byte across software/hardware versions.
