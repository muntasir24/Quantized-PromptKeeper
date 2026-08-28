from validate_input_checksums import run as checksum_run
from validate_dataset_structure import run as structure_run


def test_public_data_hashes(repo_root):
    assert checksum_run(repo_root) > 20


def test_dataset_structure(repo_root):
    out = structure_run(repo_root)
    assert out["mistral_attack_rows"] == 3456
    assert out["llama_attack_rows"] == 1536
