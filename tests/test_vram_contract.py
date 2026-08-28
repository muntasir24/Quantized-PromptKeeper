import numpy as np
import pandas as pd


def test_recorded_vram_savings_formula(repo_root):
    path = repo_root / "analysis" / "reference_inputs" / "loaded_vram_measurements.csv"
    df = pd.read_csv(path)
    calc = 100 * (df["fp16_loaded_allocated_gib"] - df["loaded_allocated_gib"]) / df["fp16_loaded_allocated_gib"]
    assert np.allclose(calc, df["memory_saving_vs_fp16_pct"], atol=1e-10, rtol=0)
    assert (df["loaded_allocated_gib"] > 0).all()
