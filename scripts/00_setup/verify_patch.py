#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout", nargs="?", default="third_party/PromptKeeper")
    args = ap.parse_args()
    root = Path(args.checkout).resolve()
    sys.path.insert(0, str(root))
    import promptkeeper.likelihood_test as lt
    for params, alpha in [
        ([-0.89, np.sqrt(0.047), -0.278, np.sqrt(0.053)], 0.20),
        ([-0.379, np.sqrt(0.004), -0.313, np.sqrt(0.005)], 0.05),
    ]:
        lr = lt.get_likelihood_ratio_given_significance_bisect("norm", params, alpha)
        assert np.isfinite(lr) and lr > 0
        print(f"alpha={alpha}: LR={lr:.12g}")
    print("PASS — stable threshold solver returns finite positive thresholds.")

if __name__ == "__main__": main()
