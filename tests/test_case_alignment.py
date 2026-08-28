from validate_calibration_alignment import run as calibration_run
from validate_frozen_case_alignment import run as attack_run


def test_attack_alignment(repo_root):
    out = attack_run(repo_root)
    assert out == {"mistral_cases": 576, "llama_cases": 384}


def test_calibration_alignment(repo_root):
    out = calibration_run(repo_root)
    assert out["mistral_reference_calibration"] == 283
    assert out["llama_reference_calibration"] == 223
