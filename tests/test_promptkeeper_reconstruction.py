from validate_promptkeeper_reconstruction import run


def test_promptkeeper_reconstruction(repo_root):
    out = run(repo_root)
    assert out["prompt_method_gates"] == 156
    assert out["max_threshold_error"] < 1e-7
    assert out["max_log_lr_error"] < 1e-7
