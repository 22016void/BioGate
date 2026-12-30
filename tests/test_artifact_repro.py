"""Check the paper tables, released counts and frozen bootstrap convention."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit.recompute_cluster_bounds import bounds, load_counts

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "artifacts/results/biogate_aggregate_summary.json").read_text())


@pytest.mark.parametrize("split,expected,interval", [
    ("confirmation", (8079, 43578, 560), ("0.64%", "2.40%")),
    ("holdout", (9784, 48420, 668), ("0.82%", "2.11%")),
])
def test_counts_and_bounds(split, expected, interval):
    n, f = load_counts(split)
    assert (len(n), n.sum(), f.sum()) == expected
    assert tuple(f"{x:.2%}" for x in bounds(n, f, seed=2027)) == interval


@pytest.mark.parametrize("split,counts,scores,d1_ci", [
    ("confirmation", [42861, 40, 157, 520], (0.9078, 0.9953, 0.8424), (-6.749, -0.807)),
    ("historical_test", [47605, 63, 147, 605], (0.8953, 0.9940, 0.8515), (-2.027, 0.706)),
])
def test_paper_metrics(split, counts, scores, d1_ci):
    models = SUMMARY["ensemble"][split]
    full = models["v14_1_ens_full"]
    tn, fp, fn, tp = counts
    assert full["confusion_matrix_tn_fp_fn_tp"] == counts
    assert (full["n"], full["positive"], full["flagged"]) == (sum(counts), tp + fn, tp + fp)
    assert full["referral_fraction"] == pytest.approx((tp + fp) / sum(counts))
    assert tuple(round(full[k], 4) for k in ("average_precision", "auroc", "mcc")) == scores
    points = full["fixed_operating_points"]
    assert set(points) == {"0.001", "0.005", "0.01", "0.05"}
    for key, op in points.items():
        ref = SUMMARY["ensemble"]["confirmation"]["v14_1_ens_full"]["fixed_operating_points"][key]
        assert op["threshold"] == ref["threshold"]
        assert op["fpr"] == pytest.approx(op["fp"] / (tn + fp))
        assert op["recall"] == pytest.approx(op["tp"] / (tp + fn))
    paired = SUMMARY["bootstrap_" + split]
    assert set(paired) == set(models)
    assert tuple(round(x * 100, 3) for x in paired["v14_1_ens_wo_D1_homology"]["ap_ci95"]) == d1_ci
    for name, row in paired.items():
        for metric, field in (("ap", "average_precision"), ("mcc", "mcc")):
            assert row[metric + "_delta"] == pytest.approx(models[name][field] - full[field])
            lo, hi = row[metric + "_ci95"]
            assert -1 <= lo <= hi <= 1


def test_manifest():
    lines = (ROOT / "artifacts/protocol/SHA256SUMS.txt").read_text().splitlines()
    entries = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    for name, digest in entries.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for pattern in ("biogate_v14/*.py", "artifacts/cluster_counts/*.csv", "artifacts/results/*.json"):
        assert all(p.relative_to(ROOT).as_posix() in entries for p in ROOT.glob(pattern))
