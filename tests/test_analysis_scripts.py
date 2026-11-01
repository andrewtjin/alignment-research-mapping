"""Helpers of the analysis scripts (20, 40) on synthetic data."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s20():
    return _script("20_faithful_2022.py")


@pytest.fixture(scope="module")
def s40():
    return _script("40_extended.py")


def test_table1_quantum_row(s20, tmp_path):
    t1 = tmp_path / "table1_counts.csv"
    pd.DataFrame({"source": ["alignmentforum.org", s20.QUANTUM_ROW], "paper_count": [2138, 1000],
                  "our_count": [2137, 0], "diff": [-1, -1000],
                  "note": ["x", "must be re-collected"]}).to_csv(t1, index=False)
    q = tmp_path / "q.parquet"
    pd.DataFrame({"arxiv_id": [f"2204.{i:05d}v1" for i in range(998)] + ["2204.00001v2", "2205.1"],
                  "date_published": pd.Timestamp("2022-05-01", tz="UTC")}).to_parquet(q)
    s20.table1_quantum(t1, q)
    out = pd.read_csv(t1)
    row = out[out["source"] == s20.QUANTUM_ROW].iloc[0]
    assert row["our_count"] == 999 and row["diff"] == -1
    assert "re-collected" in row["note"] and "must be" not in row["note"]
    assert out.loc[0, "note"] == "x"


def test_table1_extended_layout(s40, tmp_path):
    df = pd.DataFrame({
        "admission_route": ["v1_af"] * 3 + ["af_member_new"] * 2 + ["classifier_csai"] * 4,
        "source": ["alignmentforum"] * 3 + ["lesswrong", "alignmentforum"] + ["arxiv"] * 4,
        "corpus": ["v1_2022"] * 4 + ["scrape_2026"] * 5,
    })
    t = s40.table1_extended(df, tmp_path)
    assert (tmp_path / "table1_counts.csv").exists()
    assert list(t.columns[:5]) == ["source", "admission_route", "paper_count", "our_count", "diff"]
    v1 = t[t["admission_route"] == "v1_af"].iloc[0]
    assert v1["paper_count"] == 2138 and v1["our_count"] == 3 and v1["diff"] == 3 - 2138
    new = t[t["admission_route"] == "af_member_new"].iloc[0]
    assert (new["lesswrong"], new["alignmentforum"], new["v1_2022"], new["scrape_2026"]) == (1, 1, 1, 1)
    total = t[t["admission_route"] == "all"].iloc[0]
    assert total["our_count"] == len(df) == total["v1_2022"] + total["scrape_2026"]


def test_fig4f_recluster_panel(tmp_path):
    from armap import figures_extended as GX

    rng = np.random.default_rng(0)
    coords = rng.normal(size=(300, 2))
    base = np.r_[rng.integers(1, 6, 100), -np.ones(200, int)]
    ext = rng.integers(1, 8, 300)
    paths = GX.fig4f_recluster(coords, base, ext, tmp_path / "f4f", {1: "agent alignment"},
                               {6: "six (new)"}, 0.5, 0.7)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_baseline_agreement(s40, tmp_path):
    base = tmp_path / "assignments.parquet"
    pd.DataFrame({"doc_id": ["a", "b", "c"], "cluster": [1, 2, 2]}).to_parquet(base)
    res = {"doc_ids": ["a", "b", "c", "d"], "labels": np.array([1, 2, 6, 6])}
    assert s40.baseline_labels(res, base).tolist() == [1, 2, 2, -1]
    ag = s40.agreement_with_baseline(res, base)
    assert ag["n_shared"] == 3 and ag["same_paper_label_fraction"] == pytest.approx(2 / 3)
    assert ag["baseline"].endswith("assignments.parquet")
