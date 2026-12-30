"""Whole-cluster percentile intervals for the pooled review rate."""
from pathlib import Path

import numpy as np

COUNTS = Path(__file__).resolve().parents[2] / "artifacts" / "cluster_counts"
EXPECTED = {"confirmation": (8079, 43578, 560), "holdout": (9784, 48420, 668)}


def load_counts(split):
    path = COUNTS / f"{split}_cluster_counts.csv"
    with path.open(encoding="ascii") as stream:
        if stream.readline().strip() != "n,f":
            raise ValueError("Expected exactly n,f")
        n, f = np.loadtxt(stream, delimiter=",", dtype=np.int64, unpack=True)
    if (len(n), n.sum(), f.sum()) != EXPECTED[split] or np.any((n <= 0) | (f < 0) | (f > n)):
        raise ValueError(f"Invalid cluster counts for {split}")
    return n, f


def bounds(n, f, seed=2027):
    rng = np.random.default_rng(seed)
    rates = np.empty(10000)
    for i in range(len(rates)):
        j = rng.integers(len(n), size=len(n))
        rates[i] = f[j].sum() / n[j].sum()
    return np.quantile(rates, [0.025, 0.975])


if __name__ == "__main__":
    for split in EXPECTED:
        n, f = load_counts(split)
        lo, hi = bounds(n, f)
        print(f"{split} K={len(n)} N={n.sum()} F={f.sum()} "
              f"rate={f.sum()/n.sum():.2%} 95% CI [{lo:.2%}, {hi:.2%}]")
