import yaml


def test_experiment_contract(repo_root):
    cfg = yaml.safe_load((repo_root / "configs" / "experiment.yaml").read_text())
    assert cfg["promptkeeper"]["significance"] == 0.05
    assert cfg["attack_design"]["number_of_attack_queries"] == 16
    assert cfg["attack_design"]["fp16_generations_per_query"] == 2
    assert cfg["attack_design"]["frozen_attack_responses_per_prompt"] == 32
    assert cfg["attack_design"]["max_new_tokens"] == 384
    assert "not semantic leakage ground truth" in cfg["promptkeeper"]["reference_role"].lower()
    assert "do not strip" in cfg["promptkeeper"]["exact_response_rule"].lower()


def test_quantization_contract(repo_root):
    cfg = yaml.safe_load((repo_root / "configs" / "quantization.yaml").read_text())
    assert cfg["bitsandbytes"]["int8"]["load_in_8bit"] is True
    assert cfg["bitsandbytes"]["int4_nf4"]["bnb_4bit_quant_type"] == "nf4"
    assert cfg["bitsandbytes"]["int4_nf4"]["bnb_4bit_use_double_quant"] is True
    assert cfg["bitsandbytes"]["int4_nf4_nodq"]["bnb_4bit_use_double_quant"] is False
    assert cfg["bitsandbytes"]["int4_fp4"]["bnb_4bit_quant_type"] == "fp4"
    assert cfg["scoring"]["strip_response_text"] is False
