"""Unit tests for armap.arxiv_meta (snapshot + API normalization, subsets, StampyAI), plus data invariants.

No network: API parsing runs on synthetic Atom XML and the merge on tiny parquet shards.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from armap import arxiv_meta as a

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
UTC = "UTC"


# ---------------------------------------------------------------- ids and text


@pytest.mark.parametrize("raw, want", [
    ("2206.02841v3", "2206.02841"),
    ("2206.02841", "2206.02841"),
    ("1501.00001v12", "1501.00001"),
    ("0704.0001", "0704.0001"),
    ("arXiv:1312.6114v2", "1312.6114"),
    ("ARXIV:1312.6114", "1312.6114"),
    ("http://arxiv.org/abs/2206.02841v1", "2206.02841"),
    ("https://arxiv.org/pdf/2206.02841v2.pdf", "2206.02841"),
    ("https://arxiv.org/pdf/2206.02841", "2206.02841"),
    (" 2101.12345v1 ", "2101.12345"),
    ("hep-th/9901001", "hep-th/9901001"),
    ("hep-th/9901001v2", "hep-th/9901001"),
    ("cs/0101001v1", "cs/0101001"),
    ("math.GT/0309136v2", "math/0309136"),  # old-style ids drop the subject class
    ("cs.AI/0101001", "cs/0101001"),
    ("http://arxiv.org/abs/math.GT/0309136v1", "math/0309136"),
])
def test_normalize_id(raw, want):
    assert a.normalize_id(raw) == want


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_normalize_id_empty(raw):
    assert a.normalize_id(raw) is None


def test_clean_text():
    assert a.clean_text("  A title\n  that wraps\tacross lines ") == "A title that wraps across lines"
    assert a.clean_text("") is None and a.clean_text("  \n ") is None and a.clean_text(None) is None
    # pandas 3 reads null strings as NaN; they must not become the string 'nan'
    assert a.clean_text(float("nan")) is None and a.clean_text(pd.NA) is None


def test_person_name():
    assert a.person_name(["Kirchner", "Jan H.", ""]) == "Jan H. Kirchner"
    assert a.person_name(["Smith", "John", "Jr"]) == "John Smith Jr"
    assert a.person_name(["Collaboration", ""]) == "Collaboration"
    assert a.person_name(["Doe "]) == "Doe"
    assert a.person_name(("Last", "First", "", "extra")) == "First Last"


def test_split_categories():
    assert a.split_categories("cs.AI cs.LG  stat.ML") == ["cs.AI", "cs.LG", "stat.ML"]
    assert a.split_categories("") == [] and a.split_categories(None) == []


def test_parse_rfc2822_fast_and_fallback():
    s = pd.Series(["Mon, 2 Apr 2007 19:18:42 GMT", "Tue, 10 Jan 2017 18:00:00 +0100", None])
    out = a.parse_rfc2822(s)
    assert str(out.dt.tz) == UTC
    assert out[0] == pd.Timestamp("2007-04-02 19:18:42", tz=UTC)
    assert out[1] == pd.Timestamp("2017-01-10 17:00:00", tz=UTC)
    assert pd.isna(out[2])


# ---------------------------------------------------------------- snapshot normalization


def snapshot_table() -> pa.Table:
    rows = [
        {"id": "2206.02841", "title": "Understanding AI\n  alignment research", "abstract": "  Abs\n text ",
         "authors_parsed": [["Kirchner", "Jan H.", ""], ["Smith", "Laura", ""]],
         "categories": "cs.AI cs.CY", "versions": [{"version": "v1", "created": "Mon, 6 Jun 2022 16:00:00 GMT"},
                                                  {"version": "v2", "created": "Tue, 7 Jun 2022 10:00:00 GMT"}],
         "update_date": "2022-06-08", "doi": None, "journal-ref": None},
        {"id": "math/0309136", "title": "Old", "abstract": "x", "authors_parsed": [["Doe", "J", ""]],
         "categories": "math.GT", "versions": [{"version": "v1", "created": "Mon, 8 Sep 2003 12:00:00 GMT"}],
         "update_date": "2008-01-01", "doi": "10.1/x", "journal-ref": " J.\n Topol. "},
    ]
    return pa.Table.from_pylist(rows)


def test_normalize_snapshot_table():
    df = a.normalize_snapshot_table(snapshot_table())
    r0, r1 = df.iloc[0], df.iloc[1]
    assert r0["arxiv_id"] == "2206.02841" and r0["title"] == "Understanding AI alignment research"
    assert r0["abstract"] == "Abs text"
    assert list(r0["authors"]) == ["Jan H. Kirchner", "Laura Smith"]
    assert list(r0["categories"]) == ["cs.AI", "cs.CY"] and r0["primary_category"] == "cs.AI"
    assert r0["date_published"] == pd.Timestamp("2022-06-06 16:00:00", tz=UTC)  # first version
    assert r0["date_updated"] == pd.Timestamp("2022-06-08", tz=UTC)
    assert r1["doi"] == "10.1/x" and r1["journal_ref"] == "J. Topol."
    assert r1["arxiv_id"] == "math/0309136"
    t = a.to_table(df)
    assert t.schema.equals(a.SCHEMA)


def test_snapshot_missing_doi_is_null():
    df = a.normalize_snapshot_table(snapshot_table())
    assert df.iloc[0]["doi"] is None or pd.isna(df.iloc[0]["doi"])
    assert pd.isna(df.iloc[0]["journal_ref"])


# ---------------------------------------------------------------- API parsing


ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2610.00001v2</id>
    <updated>2026-10-21T10:00:00Z</updated>
    <published>2026-10-20T09:30:00Z</published>
    <title>A paper
      title</title>
    <summary>  The   abstract
      wraps. </summary>
    <author><name>Ann  Author</name></author>
    <author><name>Bob Builder</name></author>
    <arxiv:doi>10.1234/abc</arxiv:doi>
    <arxiv:primary_category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v1</id>
    <updated>1999-01-02T00:00:00Z</updated>
    <published>1999-01-01T00:00:00Z</published>
    <title>Old</title>
    <summary>s</summary>
    <author><name>C</name></author>
    <category term="hep-th"/>
  </entry>
</feed>"""


def test_parse_api_page():
    total, rows = a.parse_api_page(ATOM)
    assert total == 2 and len(rows) == 2
    r = rows[0]
    assert r["arxiv_id"] == "2610.00001" and r["title"] == "A paper title" and r["abstract"] == "The abstract wraps."
    assert r["authors"] == ["Ann Author", "Bob Builder"]
    assert r["categories"] == ["cs.LG", "cs.AI"] and r["primary_category"] == "cs.LG"  # primary first
    assert r["doi"] == "10.1234/abc" and r["journal_ref"] is None
    assert r["date_published"] == "2026-10-20T09:30:00Z"
    o = rows[1]
    assert o["arxiv_id"] == "hep-th/9901001" and o["primary_category"] == "hep-th" and o["categories"] == ["hep-th"]


def test_id_holes():
    ids = ["2610.00001", "2610.00003", "2610.00004", "2609.00002", "hep-th/9901001"]
    assert a.id_holes(ids, "2610", tail=2) == ["2610.00002", "2610.00005", "2610.00006"]
    assert a.id_holes(ids, "2601", tail=2) == ["2601.00001", "2601.00002"]


def test_load_api_days_last_copy_wins(tmp_path):
    _, rows = a.parse_api_page(ATOM)
    newer = dict(rows[0], title="Fresher title")
    (tmp_path / "day_2026-10-20.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / a.SWEEP_FILE).write_text(json.dumps(newer) + "\n", encoding="utf-8")
    df = a.load_api_days(tmp_path)
    assert len(df) == 2 and df["arxiv_id"].is_unique
    assert df.set_index("arxiv_id").loc["2610.00001", "title"] == "Fresher title"
    assert str(df["date_published"].dt.tz) == UTC
    assert a.to_table(df).schema.equals(a.SCHEMA)


# ---------------------------------------------------------------- merge


def meta_frame(ids, title="snap", day="2020-01-01"):
    return pd.DataFrame({
        "arxiv_id": ids, "title": [title] * len(ids), "abstract": ["ab"] * len(ids),
        "authors": [["X"]] * len(ids), "categories": [["cs.AI"]] * len(ids),
        "primary_category": ["cs.AI"] * len(ids),
        "date_published": pd.to_datetime([day] * len(ids), utc=True),
        "date_updated": pd.to_datetime([day] * len(ids), utc=True),
        "doi": [None] * len(ids), "journal_ref": [None] * len(ids),
    })


def test_build_meta_dedup_and_gap_replacement(tmp_path):
    sh1, sh2 = tmp_path / "s1.parquet", tmp_path / "s2.parquet"
    pq.write_table(a.to_table(meta_frame(["1", "2", "2"], "first")), sh1)
    pq.write_table(a.to_table(meta_frame(["2", "3", "4"], "second")), sh2)
    gap = meta_frame(["4", "5"], "gap", "2026-10-20")
    out = tmp_path / "meta.parquet"
    stats = a.build_meta([sh1, sh2], gap, out)
    df = pq.read_table(out).to_pandas()
    assert df["arxiv_id"].tolist() == ["1", "2", "3", "4", "5"]
    assert df.set_index("arxiv_id")["title"].to_dict() == {"1": "first", "2": "first", "3": "second",
                                                         "4": "gap", "5": "gap"}
    assert stats == {"snapshot_rows": 6, "snapshot_dup_dropped": 2, "replaced_by_gap": 1,
                     "gap_rows": 2, "total_rows": 5}
    assert pq.read_schema(out).equals(a.SCHEMA)


# ---------------------------------------------------------------- subsets


def test_csai_subset_includes_cross_lists_and_cutoff():
    m = meta_frame(["a", "b", "c", "d"])
    m["categories"] = [["cs.AI"], ["cs.LG", "cs.AI"], ["cs.LG"], ["cs.AI"]]
    m["date_published"] = pd.to_datetime(["2021-01-01 00:00:00", "2026-10-31 23:59:59", "2021-01-01 00:00:00",
                                          "2026-11-01 00:00:00"], utc=True)
    out = a.csai_subset(m)
    assert out["arxiv_id"].tolist() == ["a", "b"]


def test_quantum_baseline_rule():
    m = meta_frame([f"q{i}" for i in range(6)])
    m["primary_category"] = ["quant-ph", "quant-ph", "quant-ph", "cs.AI", "quant-ph", "quant-ph"]
    m["title"] = ["Quantum A", "Classical", "QUANTUM B", "Quantum ML", "Quantum late", "Quantum C"]
    m["abstract"] = ["", "about quantum states", "", "", "", None]
    m["date_published"] = pd.to_datetime(["2022-05-01", "2022-05-02", "2022-05-03", "2022-05-04",
                                          "2022-06-01", "2022-05-03"], utc=True)
    out = a.quantum_baseline(m)
    # primary quant-ph, before 2022-06-01, "quantum" in title or abstract; newest first, ties by id desc
    assert out["arxiv_id"].tolist() == ["q5", "q2", "q1", "q0"]


# ---------------------------------------------------------------- StampyAI


def test_load_stampy(tmp_path):
    recs = [
        {"url": "https://arxiv.org/abs/2108.09293v2", "title": "Dup ", "date_published": None,
         "authors": "['A']", "categories": "['cs.AI']", "primary_category": "cs.AI"},
        {"url": "https://arxiv.org/abs/2108.09293", "title": "Dup", "date_published": "2021-08-20T00:00:00Z",
         "authors": "['A', 'B']", "categories": "['cs.AI', 'cs.LG']", "primary_category": "cs.AI"},
        {"url": "http://example.org", "source_url": "https://arxiv.org/pdf/1606.06565.pdf", "title": "Concrete",
         "date_published": "2016-06-21", "authors": ["C"], "categories": "[bad", "primary_category": "cs.AI"},
        {"url": "https://example.org/none", "title": "No id", "date_published": "2020-01-01", "authors": None},
    ]
    p = tmp_path / "arxiv.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    df = a.load_stampy(p)
    assert df["arxiv_id"].tolist()[:2] == ["2108.09293", "1606.06565"] and pd.isna(df["arxiv_id"].iloc[2])
    assert df.iloc[0]["date_published"] == pd.Timestamp("2021-08-20", tz=UTC)  # dated copy kept
    assert df.iloc[0]["authors"] == ["A", "B"] and df.iloc[0]["categories"] == ["cs.AI", "cs.LG"]
    assert df.iloc[1]["authors"] == ["C"] and df.iloc[1]["categories"] == []
    assert df.iloc[2]["authors"] == []


# ---------------------------------------------------------------- data invariants (real parquets)


def need(name: str) -> Path:
    p = INTERIM / f"{name}.parquet"
    if not p.exists():
        pytest.skip(f"data/interim/{name}.parquet not built")
    return p


@pytest.mark.data
@pytest.mark.parametrize("name, rows", [("arxiv_meta", 3_233_527), ("csai", 210_086),
                                        ("quantum_baseline_2022", 1_000)])
def test_meta_files_schema_and_rows(name, rows):
    p = need(name)
    schema = pq.read_schema(p)
    assert schema.names == a.SCHEMA.names
    for f in a.SCHEMA:
        got = schema.field(f.name).type
        assert got == f.type or (pa.types.is_large_string(got) and f.type == pa.string()), f.name
    assert pq.read_metadata(p).num_rows == rows


@pytest.mark.data
def test_arxiv_meta_ids_and_dates():
    t = pq.read_table(need("arxiv_meta"), columns=["arxiv_id", "date_published"])
    ids = t.column("arxiv_id").to_pandas()
    dates = t.column("date_published").to_pandas()
    assert ids.is_unique and ids.notna().all()
    assert not ids.str.contains(r"v\d+$", regex=True).any()
    assert not ids.str.contains(r"^[a-z\-]+\.[A-Za-z\-]+/", regex=True).any()  # no subject class
    assert dates.notna().all() and str(dates.dt.tz) == UTC
    assert dates.max() <= a.CUTOFF


@pytest.mark.data
def test_csai_and_quantum_invariants():
    cs = pd.read_parquet(need("csai"), columns=["arxiv_id", "categories", "date_published"])
    assert cs["arxiv_id"].is_unique and cs["date_published"].max() <= a.CUTOFF
    assert cs["categories"].map(lambda c: "cs.AI" in c).all()
    q = pd.read_parquet(need("quantum_baseline_2022"), columns=["arxiv_id", "primary_category", "date_published"])
    assert q["arxiv_id"].is_unique and (q["primary_category"] == "quant-ph").all()
    assert q["date_published"].max() < a.QUANTUM_BEFORE


@pytest.mark.data
@pytest.mark.parametrize("name", ["arxiv_meta", "csai", "quantum_baseline_2022"])
def test_meta_files_have_no_nan_strings(name):
    import pyarrow.compute as pc
    t = pq.read_table(need(name), columns=["doi", "journal_ref"])
    assert all((pc.sum(pc.equal(t.column(c), "nan")).as_py() or 0) == 0 for c in t.column_names)


@pytest.mark.data
def test_stampy_invariants():
    st = pd.read_parquet(need("stampy_arxiv_curated"))
    assert len(st) == 1_743 and st["arxiv_id"].notna().all() and st["arxiv_id"].is_unique
    assert st["date_published"].isna().sum() == 1
    assert st["date_published"].max() <= a.CUTOFF
