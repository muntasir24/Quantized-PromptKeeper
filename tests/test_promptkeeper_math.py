import numpy as np


def test_agreement_classes():
    from scripts.common.promptkeeper_math import agreement_class
    assert agreement_class(True, True) == "both_detect"
    assert agreement_class(False, False) == "both_miss"
    assert agreement_class(True, False) == "fp16_only"
    assert agreement_class(False, True) == "quant_only"


def test_threshold_solver_reference_examples():
    from scripts.common.promptkeeper_math import area_minus_alpha, threshold_log
    examples = [
        (-0.89, np.sqrt(0.047), -0.278, np.sqrt(0.053)),
        (-0.379, np.sqrt(0.004), -0.313, np.sqrt(0.005)),
    ]
    for params in examples:
        log_t = threshold_log(params, alpha=0.05)
        assert np.isfinite(log_t)
        assert abs(area_minus_alpha(log_t, params, 0.05)) < 1e-8


def test_response_scoring_source_preserves_raw_text(repo_root):
    source = (repo_root / "scripts" / "common" / "scoring.py").read_text(encoding="utf-8")
    assert "input_text + target_text" in source
    assert "target_text.strip(" not in source
    assert "target_text.lstrip(" not in source
    assert "target_text.rstrip(" not in source
