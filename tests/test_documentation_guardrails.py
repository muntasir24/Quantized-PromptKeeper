
def test_analysis_claim_guardrails(repo_root):
    text = (repo_root / "analysis" / "CLAIM_GUARDRAILS.md").read_text(encoding="utf-8").lower()
    assert "reference" in text
    assert "ground truth" in text
    assert "leave-one" in text or "loo" in text
    assert "vram" in text


def test_validation_readme_uses_reference_disagreement_language(repo_root):
    text = (repo_root / "validation" / "README.md").read_text(encoding="utf-8").lower()
    assert "semantic leakage ground truth" in text
    assert "disagreement with the fp16 reference" in text
