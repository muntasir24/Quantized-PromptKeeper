import numpy as np


def test_primary_metrics_against_frozen_expectations(repo_root):
    from common import LLAMA_MODEL, MISTRAL_MODEL, build_canonical_data
    from mll_fidelity import preservation_summary
    from rank_fidelity import rank_tables
    from validation._common import expected

    exp = expected(repo_root)
    data = build_canonical_data(repo_root)
    for model, df in [(MISTRAL_MODEL, data.mistral), (LLAMA_MODEL, data.llama)]:
        core = preservation_summary(df, model).set_index("method")
        _, rank = rank_tables(df, model)
        rank = rank.set_index("method")
        for method, target in exp["core_preservation"][model].items():
            row = core.loc[method]
            assert np.isclose(row["mll_mae"], target["mll_mae"], atol=1e-6, rtol=0)
            assert np.isclose(row["decision_agreement"], target["decision_agreement"], atol=1e-6, rtol=0)
            assert int(row["fp16_only"]) == target["fp16_only"]
            assert int(row["quant_only"]) == target["quant_only"]
        for method, target in exp["rank_fidelity"][model].items():
            row = rank.loc[method]
            assert np.isclose(row["macro_mll_spearman"], target["macro_mll_spearman"], atol=1e-6, rtol=0)
            assert np.isclose(row["macro_log_lr_spearman"], target["macro_log_lr_spearman"], atol=1e-6, rtol=0)
