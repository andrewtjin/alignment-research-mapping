import numpy as np
import pytest

from armap import spread as S


def test_clusters_holding():
    labels = [1] * 90 + [2] * 6 + [3] * 4
    assert S.clusters_holding(labels) == 2
    assert S.clusters_holding(labels, 0.04) == 3
    assert S.clusters_holding([]) == 0
    assert S.clusters_holding([1] * 95 + [2] * 5) == 2  # exactly 5% counts


def test_partition_by_year():
    labels = np.array([1, 2, 3, 1, 1, 1])
    years = np.array([2020, 2020, 2020, 2021, 2021, 2021])
    out = S.partition_by_year(labels, years, [2020, 2021], k=3)
    assert out[2020]["entropy"] == pytest.approx(1.0)
    assert out[2020]["clusters_ge_5pct"] == 3
    assert out[2021]["entropy"] == pytest.approx(0.0)
    assert out[2021]["clusters_ge_5pct"] == 1


def test_per_year_reports_cluster_count():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8))
    years = np.repeat([2020, 2021], 200)
    labels = rng.integers(1, 6, 400)
    groups = np.array(["AF", "arXiv"] * 200)
    rows = S.per_year(X, labels, years, groups, [2020, 2021], reps=2)["rows"]
    assert all(r["clusters_ge_5pct"] == 5 for r in rows)
