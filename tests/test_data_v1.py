"""Unit tests for armap.data_v1 (v1.0 alignment_texts.jsonl loader), plus data invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from armap import data_v1 as d
from armap.arxiv_meta import normalize_id

ROOT = Path(__file__).resolve().parents[1]
V1_PARQUET = ROOT / "data" / "interim" / "v1_docs.parquet"
CUTOFF = pd.Timestamp("2026-10-31 23:59:59", tz="UTC")

SPEC_COLUMNS = ["doc_id", "source", "corpus", "title", "abstract", "text", "authors", "date_published",
                "url", "arxiv_id", "categories", "citation_level", "tags", "af", "in_v1", "admission_route"]


# ---------------------------------------------------------------- arXiv ids


@pytest.mark.parametrize("rec, want", [
    ({"url": "https://arxiv.org/abs/2206.02841v2"}, "2206.02841"),
    ({"url": "http://arxiv.org/abs/2206.02841"}, "2206.02841"),
    ({"paper_version": "1312.6114v10"}, "1312.6114"),
    ({"source_file": "arxiv_dl/0704.0001v1.tex"}, "0704.0001"),
    ({"url": "http://arxiv.org/abs/2101.12345v3"}, "2101.12345"),
    ({"url": "http://arxiv.org/abs/hep-th/9901001v1"}, "hep-th/9901001"),
    ({"url": "http://arxiv.org/abs/cs/0101001"}, "cs/0101001"),
])
def test_arxiv_id_strips_version(rec, want):
    assert d.arxiv_id(rec) == want


def test_arxiv_id_field_priority_and_missing():
    rec = {"url": "https://arxiv.org/abs/2001.00001v1", "paper_version": "1999.99999v2"}
    assert d.arxiv_id(rec) == "2001.00001"
    assert d.arxiv_id({"url": "", "paper_version": "1905.00002v4"}) == "1905.00002"
    assert d.arxiv_id({"url": "https://example.org/paper"}) is None
    assert d.arxiv_id({}) is None


def test_arxiv_id_old_style_subject_class_matches_arxiv_meta():
    rec = {"url": "http://arxiv.org/abs/math.GT/0309136v2"}
    assert d.arxiv_id(rec) == normalize_id("math.GT/0309136v2") == "math/0309136"


# ---------------------------------------------------------------- forum text


def test_math_with_less_than_is_not_parsed_as_html():
    text = "Let 0<a<1 and b>2.\nThen <p\\inf holds for x<y."
    assert d.forum_plain_text(text) == "Let 0<a<1 and b>2.\n\nThen <p\\inf holds for x<y."


def test_real_html_is_converted_and_stray_lt_kept():
    out = d.forum_plain_text("<p>First para 0<a<1 here</p><p>Second para</p>")
    assert out == "First para 0<a<1 here\n\nSecond para"
    assert "<" not in d.forum_plain_text("<p>a</p><br/><p>b</p>").replace("0<a", "")


def test_inline_html_does_not_split_paragraph():
    out = d.forum_plain_text("<p>Hello <em>world</em> again</p><p>Second</p>")
    assert out == "Hello world again\n\nSecond"


def test_link_post_marker_and_contents_list_dropped():
    text = "Link post\nContents\n - Intro\n - Results\nThe actual first paragraph."
    assert d.forum_plain_text(text) == "The actual first paragraph."
    assert d.forum_plain_text("Link post") is None


def test_markdown_markup_removed():
    text = ("# A Header\nSome **bold**, *italic* and [a link](http://x.com/a_(b)) text.\n"
            "- bullet one\n> quoted line\n![alt](http://img.png)\nsnake\\_case and **glued**word")
    assert d.forum_plain_text(text) == (
        "A Header\n\nSome bold, italic and a link text.\n\nbullet one\n\nquoted line\n\n"
        "snake_case and glued word")


def test_escaped_star_is_unescaped():
    assert d.forum_plain_text("5\\*3 = 15 and a note\\* here") == "5*3 = 15 and a note* here"


def test_one_paragraph_per_line_posts_are_not_joined():
    text = "First paragraph ends here.\nsecond paragraph starts lowercase.\nThird one."
    assert d.forum_plain_text(text).count("\n\n") == 2


HARD_WRAPPED = [
    "This is a long line that continues the sentence and then",
    "wraps onto the next line which keeps going and going on",
    "until the end. But then the next sentence starts and also",
    "wraps around because it is long and the author used hard",
    "wrapping in their editor and it keeps going with more and",
    "more words until it finishes here.",
    "",
    "Second paragraph is here and it is",
    "also wrapped.",
    "- a bullet stays",
    "separate from its neighbours",
]


def test_is_hard_wrapped_detection():
    assert d.is_hard_wrapped(HARD_WRAPPED)
    long_lines = [ln + " " + "x" * 90 for ln in HARD_WRAPPED]
    assert not d.is_hard_wrapped(long_lines)  # median line >= 90 chars
    assert not d.is_hard_wrapped(HARD_WRAPPED[:4])  # fewer than 5 mid-sentence breaks


def test_hard_wrapped_post_unwraps_into_paragraphs():
    paras = d.forum_plain_text("\n".join(HARD_WRAPPED)).split("\n\n")
    assert paras[0].startswith("This is a long line") and paras[0].endswith("finishes here.")
    assert "\n" not in paras[0]
    assert paras[1] == "Second paragraph is here and it is also wrapped."
    assert paras[2] == "a bullet stays separate from its neighbours"


def test_forum_text_whitespace_and_empty():
    assert d.forum_plain_text("a\r\nb\xa0c​") == "a\n\nb c"
    assert d.forum_plain_text("") is None
    assert d.forum_plain_text(None) is None
    assert d.forum_plain_text("\n\n  \n") is None


def test_plain_text_and_abstract():
    assert d.plain_text("a\r\n\r\n\r\n\r\nb\xa0c ") == "a\n\nb c"
    assert d.plain_text("") is None and d.plain_text(None) is None
    assert d.clean_abstract("  An\n  abstract\twith  wraps ") == "An abstract with wraps"
    assert d.clean_abstract("") is None and d.clean_abstract(None) is None


# ---------------------------------------------------------------- dates, lists, sources


@pytest.mark.parametrize("raw, want", [
    ("2022-03-21T10:00", "2022-03-21 10:00:00+00:00"),  # forum times are taken as UTC
    ("2020-01-01 00:00:00+00:00", "2020-01-01 00:00:00+00:00"),
    ("2021-06-01T12:00:00+02:00", "2021-06-01 10:00:00+00:00"),
    ("2019-05-04", "2019-05-04 00:00:00+00:00"),
    ("Mon, 02 Apr 2007 19:18:42 -0500", "2007-04-03 00:18:42+00:00"),  # RFC 822
])
def test_parse_date_to_utc(raw, want):
    ts = d.parse_date(raw)
    assert ts == pd.Timestamp(want)
    assert str(ts.tz) == "UTC"


@pytest.mark.parametrize("raw", ["0101-01-01", "1899-12-31", None, "", "None", "not a date"])
def test_parse_date_placeholder_and_bad_values_are_null(raw):
    assert d.parse_date(raw) is None


def test_as_list():
    assert d.as_list("['a', 'b']") == ["a", "b"]
    assert d.as_list("[broken") == ["[broken"]
    assert d.as_list("x") == ["x"]
    assert d.as_list(["y"]) == ["y"]
    assert d.as_list(None) == [] and d.as_list("") == []


@pytest.mark.parametrize("rec, want", [
    ({"source": "alignment forum"}, "alignmentforum"),
    ({"source": "lesswrong"}, "lesswrong"),
    ({"source": "arxiv"}, "arxiv"),
    ({"source": "https://www.intelligence.org/"}, "intelligence.org"),
    ({"url": "https://www.greaterwrong.com/tag/corrigibility"}, "lesswrong_concepts"),
    ({"url": "https://www.cold-takes.com/post"}, "cold-takes.com"),
    ({"fullurl": "https://stampy.ai/?state=1"}, "stampy.ai"),
    ({}, "unknown"),
])
def test_source_name(rec, want):
    assert d.source_name(rec) == want


# ---------------------------------------------------------------- normalizers


def af_raw(**kw):
    rec = {"source": "alignment forum", "id": "abc123", "title": "  A  post ",
           "authors": "Jane Doe", "date_published": "2021-02-03T04:05", "score": "12",
           "omega_karma": "-3", "votes": "n/a", "tags": "AI/Agency",
           "url": "https://www.alignmentforum.org/posts/abc123/a-post", "text": "Body line."}
    rec.update(kw)
    return rec


def test_norm_forum_af():
    r = d.normalize(af_raw())
    assert r["doc_id"] == "af:abc123" and r["source"] == "alignmentforum"
    assert r["raw_source"] == "alignment forum" and r["corpus"] == "v1_2022" and r["in_v1"] is True
    assert r["title"] == "A post" and r["authors"] == ["Jane Doe"]
    assert r["tags"] == ["AI", "Agency"] and r["af"] is True
    assert (r["score"], r["omega_karma"], r["votes"]) == (12, -3, None)
    assert r["date_published"] == pd.Timestamp("2021-02-03 04:05", tz="UTC")
    assert r["abstract"] is None and r["text"] == "Body line."


def test_norm_forum_lw_id_from_url_and_no_author():
    rec = af_raw(source="lesswrong", url="https://www.lesswrong.com/posts/XyZ9/slug", authors="", tags="")
    del rec["id"]
    r = d.normalize(rec)
    assert r["doc_id"] == "lw:XyZ9" and r["af"] is False
    assert r["authors"] == [] and r["tags"] == []


def arxiv_raw(**kw):
    rec = {"source": "arxiv", "url": "https://arxiv.org/abs/2001.00001v2", "title": "T",
           "abstract": " An\n abstract ", "authors": ["A One", "B Two"], "date_published":
           "2020-01-01 10:00:00+00:00", "categories": ["cs.AI", "cs.LG"], "primary_category": "cs.AI",
           "citation_level": "0", "alignment_text": "pos", "confidence_score": 1.0, "text": "", "doi": "None"}
    rec.update(kw)
    return rec


def test_norm_paper_arxiv():
    r = d.normalize(arxiv_raw())
    assert r["source"] == "arxiv" and r["arxiv_id"] == "2001.00001"
    assert r["abstract"] == "An abstract" and r["text"] is None
    assert r["authors"] == ["A One", "B Two"] and r["categories"] == ["cs.AI", "cs.LG"]
    assert r["citation_level"] == 0 and r["confidence_score"] == 1.0 and r["doi"] is None
    assert "doc_id" not in r  # assigned later by assign_ids
    r2 = d.normalize(arxiv_raw(authors="['C Three']", citation_level="", confidence_score=""))
    assert r2["authors"] == ["C Three"] and r2["citation_level"] is None and r2["confidence_score"] is None


def test_norm_other_blog_and_placeholder_date():
    blog = {"source": "https://intelligence.org", "title": "Blog", "authors": [{"name": "MIRI"}, {"name": ""}],
            "published": "Tue, 10 Jan 2017 18:00:00 +0000", "tags": [{"term": "News"}],
            "link": "https://intelligence.org/x", "text": "p1\n\n\n\np2"}
    r = d.normalize(blog)
    assert r["source"] == "intelligence.org" and r["authors"] == ["MIRI"] and r["tags"] == ["News"]
    assert r["url"] == "https://intelligence.org/x" and r["text"] == "p1\n\np2"
    assert r["date_published"] == pd.Timestamp("2017-01-10 18:00", tz="UTC")
    ebook = d.normalize({"source": "ebook", "title": "Book", "date_published": "0101-01-01", "text": "t"})
    assert ebook["date_published"] is None
    gh = d.normalize({"source": "GitHub", "book_title": "The Book", "text": "t"})
    assert gh["title"] == "The Book"
    assert d.normalize({"source": "x", "alignment_newsletter": {}})["has_alignment_newsletter"] is True


# ---------------------------------------------------------------- doc ids and dedup


def blog(title, url, text="t", source="blog.example"):
    r = d._base({"source": source}, source)
    r.update(title=title, url=url, text=text)
    return r


def test_assign_ids_formats():
    recs = [d.normalize(arxiv_raw()), d.normalize(af_raw()),
            blog("A", "https://b/1"), blog("B", "https://b/1"), blog("B", None, "zz")]
    d.assign_ids(recs)
    assert recs[0]["doc_id"] == "arxiv:2001.00001"
    assert recs[1]["doc_id"] == "af:abc123"
    # url shared within the source -> fall back to title; title shared -> text
    assert recs[2]["doc_id"] == f"v1:blog.example:{d.sha1('A')}"
    assert recs[3]["doc_id"] == f"v1:blog.example:{d.sha1('B')}"
    assert recs[4]["doc_id"] == f"v1:blog.example:{d.sha1('zz')}"
    assert recs[3]["doc_id"] != recs[4]["doc_id"]


def test_arxiv_without_id_gets_hash_id():
    r = d.normalize(arxiv_raw(url="https://example.org/p", paper_version=None))
    d.assign_ids([r])
    assert r["doc_id"].startswith("v1:arxiv:")


def test_dedup_keeps_first_and_takes_full_text_from_repeat():
    first = d.normalize(arxiv_raw(text="", abstract=""))
    repeat = d.normalize(arxiv_raw(source="arxiv", text="Full text of the paper.", title="T (pdf copy)",
                                   abstract="Abs"))
    other = d.normalize(arxiv_raw(url="https://arxiv.org/abs/2002.00002v1", text="x"))
    kept, stats = d.dedupe([first, repeat, other])
    assert [r["doc_id"] for r in kept] == ["arxiv:2001.00001", "arxiv:2002.00002"]
    assert kept[0] is first and kept[0]["title"] == "T"
    assert kept[0]["text"] == "Full text of the paper." and kept[0]["abstract"] == "Abs"
    assert stats["same_id_dropped"] == 1 and stats["same_id_dropped_ids"] == ["arxiv:2001.00001"]
    assert stats["same_id_text_filled"] == 1 and stats["exact_duplicates"] == 0


def test_dedup_does_not_overwrite_existing_text():
    first = d.normalize(arxiv_raw(text="kept text"))
    repeat = d.normalize(arxiv_raw(text="other text", title="T2"))
    kept, _ = d.dedupe([first, repeat])
    assert len(kept) == 1 and kept[0]["text"] == "kept text"


def test_dedup_exact_duplicates_and_hash_suffix():
    a = blog("", "https://c/1", "same")
    b = blog("", "https://c/1", "same")  # exact copy -> dropped
    c = blog("", "https://c/1", "same")
    c["date_published"] = pd.Timestamp("2020-01-01", tz="UTC")  # same hash key, other content
    e = blog("", "https://c/1", "different")  # unique text -> its own hash id
    kept, stats = d.dedupe([a, b, c, e])
    assert stats["exact_duplicates"] == 1 and stats["hash_id_suffixed"] == 1
    ids = [r["doc_id"] for r in kept]
    assert ids[0] == f"v1:blog.example:{d.sha1('same')}"
    assert ids[1] == ids[0] + ":1" and ids[2] == f"v1:blog.example:{d.sha1('different')}"
    assert len(set(ids)) == 3


def test_forum_repeat_dropped():
    kept, stats = d.dedupe([d.normalize(af_raw()), d.normalize(af_raw(title="Edited"))])
    assert len(kept) == 1 and kept[0]["title"] == "A post" and stats["same_id_dropped"] == 1


# ---------------------------------------------------------------- events and paper sets


def frame(rows):
    base = {"source": "alignmentforum", "tags": [], "title": "t", "citation_level": None,
            "confidence_score": None, "date_published": pd.Timestamp("2021-01-01", tz="UTC")}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["citation_level"] = df["citation_level"].astype("Int64")
    df["confidence_score"] = df["confidence_score"].astype("float64")
    return df


def test_is_event_tag_or_title_prefix():
    df = frame([
        {"tags": ["Events (Community)"]},
        {"title": "[Event] Coffee time"},
        {"title": "[weekly event] Meetup"},
        {"title": "Not an [Event] prefix"},
        {"tags": None},
        {"source": "lesswrong", "tags": ["Events (Community)", "AI"]},
        {"source": "arxiv", "title": "[Event] arxiv is never an event"},
    ])
    assert d.is_event(df).tolist() == [True, True, True, False, False, True, False]


def test_is_event_events_url():
    df = frame([
        {"url": "https://www.lesswrong.com/events/cyYv9oYy8sD2nvC7P/ai-safety-discussion-day"},
        {"source": "lesswrong", "url": "https://www.lesswrong.com/events/m6dctnKwmdCS4Eqbu/pi-day-2018"},
        {"url": "https://www.alignmentforum.org/posts/abc123/on-events/"},
        {"url": None},
        {"source": "arxiv", "url": "https://example.org/events/x"},
    ])
    assert d.is_event(df).tolist() == [True, True, False, False, False]


def test_paper_set_rules():
    df = frame([
        {"source": "arxiv", "citation_level": 0, "confidence_score": 1.0},
        {"source": "arxiv", "citation_level": 0, "confidence_score": 0.8},
        {"source": "arxiv", "citation_level": 1, "confidence_score": 0.0},
        {"date_published": pd.Timestamp("2022-03-21 23:59", tz="UTC")},
        {"date_published": pd.Timestamp("2022-03-22 00:00", tz="UTC")},
        {"title": "[Event] x"},
        {"source": "lesswrong"},
        {"source": "intelligence.org"},
    ])
    df["is_event"] = d.is_event(df)
    got = [None if pd.isna(x) else x for x in d.paper_set(df)]
    assert got == ["arxiv_level0", "csai_filtered", "arxiv_level1", "af_2022", None, None, "lw_baseline", None]


# ---------------------------------------------------------------- load_v1 end to end on a tiny file


def test_load_v1_tiny_file_schema_and_dedup(tmp_path):
    lines = [
        af_raw(),
        af_raw(),  # exact duplicate
        af_raw(id="ev1", title="[Event] Coffee", url="https://www.alignmentforum.org/posts/ev1/x"),
        af_raw(source="lesswrong", id="lw1", url="https://www.lesswrong.com/posts/lw1/x", tags="AI"),
        arxiv_raw(text=""),
        arxiv_raw(text="full text", source_file="pdf"),
        arxiv_raw(url="https://arxiv.org/abs/2002.00002v1", citation_level="1", confidence_score=0),
        {"source": "ebook", "title": "Book", "date_published": "0101-01-01", "text": "t"},
    ]
    p = tmp_path / "alignment_texts.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n\n", encoding="utf-8")
    df, stats = d.load_v1(p)
    assert stats["raw_records"] == 8 and stats["exact_duplicates"] == 1 and stats["same_id_dropped"] == 1
    assert len(df) == 6 and df["doc_id"].is_unique
    assert list(df.columns) == d.COLUMNS
    assert set(SPEC_COLUMNS) <= set(df.columns)
    assert str(df["date_published"].dt.tz) == "UTC"
    assert str(df["citation_level"].dtype) == "Int64" and str(df["af"].dtype) == "boolean"
    assert str(df["score"].dtype) == "Int64"
    by = df.set_index("doc_id")
    assert by.loc["arxiv:2001.00001", "text"] == "full text"
    assert by.loc["arxiv:2001.00001", "paper_set"] == "arxiv_level0"
    assert by.loc["arxiv:2002.00002", "paper_set"] == "arxiv_level1"
    assert by.loc["af:ev1", "is_event"] and pd.isna(by.loc["af:ev1", "paper_set"])
    assert by.loc["af:abc123", "paper_set"] == "af_2022"
    assert by.loc["lw:lw1", "paper_set"] == "lw_baseline"
    assert pd.isna(by.loc[by["source"] == "ebook", "date_published"]).all()
    assert (df["corpus"] == "v1_2022").all() and df["in_v1"].all()


# ---------------------------------------------------------------- data invariants (real parquet)


@pytest.fixture(scope="module")
def v1():
    if not V1_PARQUET.exists():
        pytest.skip("data/interim/v1_docs.parquet not built")
    cols = ["doc_id", "source", "corpus", "date_published", "arxiv_id", "in_v1", "af",
            "is_event", "paper_set", "confidence_score", "citation_level"]
    return pd.read_parquet(V1_PARQUET, columns=cols)


@pytest.mark.data
def test_v1_required_columns():
    import pyarrow.parquet as pq
    if not V1_PARQUET.exists():
        pytest.skip("data/interim/v1_docs.parquet not built")
    import pyarrow as pa
    schema = pq.read_schema(V1_PARQUET)
    assert schema.names == d.COLUMNS
    assert pq.read_metadata(V1_PARQUET).num_rows == 40_182
    text_cols = ["doc_id", "source", "corpus", "title", "abstract", "text", "url", "arxiv_id", "admission_route"]
    for c in text_cols:
        assert pa.types.is_string(schema.field(c).type) or pa.types.is_large_string(schema.field(c).type), c
    for c in ("authors", "categories", "tags"):
        t = schema.field(c).type
        assert pa.types.is_list(t) and pa.types.is_string(t.value_type), c
    assert schema.field("date_published").type == pa.timestamp("us", tz="UTC")
    assert pa.types.is_integer(schema.field("citation_level").type)
    assert schema.field("af").type == pa.bool_() and schema.field("in_v1").type == pa.bool_()


@pytest.mark.data
def test_v1_ids_dates_counts(v1):
    assert v1["doc_id"].is_unique
    assert str(v1["date_published"].dt.tz) == "UTC"
    assert v1["date_published"].max() <= CUTOFF
    assert v1["date_published"].min() >= pd.Timestamp("1900-01-01", tz="UTC")
    assert (v1["corpus"] == "v1_2022").all() and v1["in_v1"].all()
    af = v1["source"] == "alignmentforum"
    assert af.sum() == 2_137
    assert (af & ~v1["is_event"]).sum() == 2_127
    assert v1.loc[af, "doc_id"].str.startswith("af:").all()
    assert v1.loc[v1["source"] == "lesswrong", "doc_id"].str.startswith("lw:").all()
    arx = v1[v1["source"] == "arxiv"]
    assert (arx["doc_id"] == "arxiv:" + arx["arxiv_id"]).all()
    assert not arx["arxiv_id"].str.contains(r"v\d+$", regex=True).any()


@pytest.mark.data
def test_v1_paper_sets(v1):
    counts = v1["paper_set"].value_counts().to_dict()
    assert counts["af_2022"] == 2_001
    assert counts["arxiv_level0"] == 602
    assert counts["arxiv_level1"] == 1_966
    assert counts["csai_filtered"] == 4_442
    assert counts["lw_baseline"] == 26_535
