"""Unit tests for armap.scrape_forums (ForumMagnum scrape -> canonical schema), plus data invariants.

No network: HTTP functions are not exercised; build_frame runs on synthetic checkpoint files.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from armap import scrape_forums as s

ROOT = Path(__file__).resolve().parents[1]
FORUMS_PARQUET = ROOT / "data" / "interim" / "forums_2026.parquet"
UTC = timezone.utc

SPEC_COLUMNS = ["doc_id", "source", "corpus", "title", "abstract", "text", "authors", "date_published",
                "url", "arxiv_id", "categories", "citation_level", "tags", "af", "in_v1", "admission_route"]


# ---------------------------------------------------------------- HTML -> text


def test_paragraphs_and_whitespace():
    html = "<p>First   para\n wraps.</p><div>Second</div><h2>Head</h2><ul><li>one</li><li>two</li></ul>"
    assert s.html_to_text(html) == "First para wraps.\n\nSecond\n\nHead\n\none\n\ntwo"


def test_inline_tags_do_not_split_paragraphs():
    html = "<p>Hello <em>world</em>, see <a href='https://x.org'>this link</a> and <strong>more</strong>.</p>"
    assert s.html_to_text(html) == "Hello world, see this link and more."


def test_br_and_table_cells_become_spaces():
    assert s.html_to_text("<p>Line<br>break</p>") == "Line break"
    out = s.html_to_text("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table>")
    assert out == "a b\n\nc"


def test_entities_and_math_text_kept():
    assert s.html_to_text("<p>0 &lt; a &lt; 1 and b &gt; 2 &amp; c</p>") == "0 < a < 1 and b > 2 & c"


def test_mathjax_replaced_by_latex_source():
    html = ('<p>Let <span class="mjpage"><span class="mjx-chtml"><span class="mjx-math" '
            'aria-label="0 < a < 1"><span class="mjx-mrow">rendered glyphs</span></span></span></span> hold.</p>')
    assert s.html_to_text(html) == "Let 0 < a < 1 hold."


def test_mathjax_without_label_kept_as_text():
    html = '<p>x <span class="math-tex">\\(y\\)</span> z</p>'
    assert s.html_to_text(html) == "x \\(y\\) z"


def test_classed_footnotes_stripped():
    html = ('<p>Claim<sup class="footnote-ref"><a href="#fn-1" id="fnref-1">[1]</a></sup> continues.</p>'
            '<ol class="footnotes"><li id="fn-1">Note text '
            '<a href="#fnref-1" class="footnote-backref">back</a></li></ol>')
    assert s.html_to_text(html) == "Claim continues."


def test_footnote_reference_and_section_classes():
    html = ('<p>A<span class="footnote-reference" data-footnote-reference="">[2]</span> B.</p>'
            '<section class="footnote-section"><ol><li class="footnote-item">Gone.</li></ol></section>')
    assert s.html_to_text(html) == "A B."


def test_legacy_unclassed_footnotes_stripped():
    html = ('<p>Legacy<sup><a href="#fn1">1</a></sup> ref.</p>'
            '<ol><li id="fn1"><p>Footnote body <a href="#fnref1">back</a></p></li></ol><p>After.</p>')
    assert s.html_to_text(html) == "Legacy ref.\n\nAfter."
    assert s.html_to_text("<p>about <a href='about:blank#fn3'>3</a> x</p>") == "about x"


def test_list_items_with_fnref_id_are_not_footnotes():
    html = '<ol><li id="fnref-x">kept item</li><li id="other">also kept</li></ol>'
    assert s.html_to_text(html) == "kept item\n\nalso kept"


def test_media_scripts_styles_dropped_tail_kept():
    html = ("<p>a<img src='x.png'>b<script>bad()</script>c<style>.x{}</style>d</p>"
            "<iframe src='y'></iframe><p>e</p>")
    assert s.html_to_text(html) == "a b c d\n\ne"


def test_control_chars_comments_and_empty():
    assert s.html_to_text("<p>a\x01b\x0bc</p><!-- comment --><p>d</p>") == "abc\n\nd"
    assert s.html_to_text("") == ""
    assert s.html_to_text(None) == ""
    assert s.html_to_text("   ") == ""
    assert s.html_to_text("plain text only") == "plain text only"


def test_bodies_to_text_parallel_matches_serial():
    posts = [{"contents": {"html": "<p>a</p><p>b</p>"}}, {"contents": None, "htmlBody": "<p>c</p>"}, {}]
    assert s.bodies_to_text(posts, workers=1) == ["a\n\nb", "c", ""]


# ---------------------------------------------------------------- post fields


def post(pid="p1", **kw):
    p = {"_id": pid, "title": " A title ", "postedAt": "2024-05-06T07:08:09.123Z", "af": False,
         "isEvent": False, "draft": False, "unlisted": False, "status": 2,
         "pageUrl": f"https://www.lesswrong.com/posts/{pid}/slug", "baseScore": 10, "commentCount": 3,
         "wordCount": 120.0, "user": {"displayName": "Main Author"},
         "coauthors": [{"displayName": "Co One"}, None, {"displayName": ""}],
         "tags": [{"_id": "t1", "name": "AI", "slug": "ai"}],
         "fmCrosspost": {"isCrosspost": False, "hostedHere": None, "foreignPostId": None},
         "contents": {"html": "<p>Body.</p>"}}
    p.update(kw)
    return p


def test_authors_main_first_then_coauthors():
    assert s.authors(post()) == ["Main Author", "Co One"]
    assert s.authors(post(user=None, coauthors=None)) == []
    assert s.authors(post(user={"displayName": None}, coauthors=[{"displayName": "X"}])) == ["X"]


@pytest.mark.parametrize("kw, want", [
    ({}, False),
    ({"isEvent": True}, True),
    ({"tags": [{"name": "Events", "slug": "x"}]}, True),
    ({"tags": [{"name": "External Events", "slug": "external-events"}]}, True),
    ({"tags": [{"name": "Event", "slug": "event"}]}, True),
    ({"tags": [{"name": "Events on the EA Forum", "slug": "events-on-the-ea-forum"}]}, False),
    ({"tags": [{"name": "LessWrong Event Transcripts", "slug": "lesswrong-event-transcripts"}]}, False),
    ({"tags": [{"name": "Events (Community)", "slug": "community-events"}]}, True),
    ({"tags": None}, False),
    ({"tags": [None, {"name": "AI", "slug": "ai"}]}, False),
    ({"tags": [None, {"name": "Events", "slug": "events"}]}, True),
    ({"pageUrl": "https://www.lesswrong.com/events/ev1/meetup"}, True),
    ({"pageUrl": "https://forum.effectivealtruism.org/events/ev1/x?a=b"}, True),
    ({"pageUrl": "https://www.lesswrong.com/posts/p1/slug#events/"}, False),
    ({"pageUrl": "https://www.lesswrong.com/posts/p1/notes-on-events"}, False),
    ({"pageUrl": None}, False),
    ({"title": "[Event] Weekly Alignment Research Coffee Time"}, True),
    ({"title": " [event] leading space"}, True),
    ({"title": "[Weekly Event] Alignment Researcher Coffee Time"}, True),
    ({"title": "Notes from the [Event] last week"}, False),
    ({"title": "[Eventual] consistency"}, False),
    ({"title": None}, False),
])
def test_is_event(kw, want):
    assert s.is_event(post(**kw)) is want


def test_event_title_rule_matches_v1():
    from armap import data_v1
    titles = ["[Event] x", "[weekly event] y", "[WEEKLY EVENT] y", "x [Event]", "[Events] z", "[Weekly Events] w",
              "  [Event] padded"]
    v1 = pd.Series(titles).str.contains(data_v1.EVENT_TITLE, regex=True).tolist()
    assert [s.is_event(post(title=t)) for t in titles] == v1


def test_build_frame_drops_url_and_title_events(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "bodies_to_text", lambda posts, workers=None: ["" for _ in posts])
    write_forum(tmp_path, "alignmentforum", [post("a1", af=True), post("a2", af=True, title="[Event] Coffee")])
    write_forum(tmp_path, "lesswrong", [post("l1", tags=[None]),
                                        post("l2", pageUrl="https://www.lesswrong.com/events/l2/x")])
    write_forum(tmp_path, "eaforum", [post("e1", title="[Weekly Event] Office hours")])
    df, stats = s.build_frame(tmp_path)
    assert df["doc_id"].tolist() == ["af:a1", "lw:l1"]
    assert [stats[f]["events"] for f in ("alignmentforum", "lesswrong", "eaforum")] == [1, 1, 1]


@pytest.mark.parametrize("kw, want", [
    ({}, True),
    ({"_id": ""}, False),
    ({"draft": True}, False),
    ({"unlisted": True}, False),
    ({"status": 1}, False),
    ({"status": None}, True),
    ({"isEvent": True}, False),
    ({"postedAt": "2026-10-31T23:59:59.999Z"}, True),
    ({"postedAt": "2026-11-01T00:00:00.000Z"}, False),
])
def test_keep_post(kw, want):
    assert s.keep_post(post(**kw)) is want


def test_parse_ts_and_iso_are_utc():
    ts = s.parse_ts("2024-05-06T07:08:09.123Z")
    assert ts == datetime(2024, 5, 6, 7, 8, 9, 123000, tzinfo=UTC)
    assert s.parse_ts("2024-05-06T09:08:09+02:00") == datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)
    assert s.iso(datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)) == "2024-01-02T03:04:05Z"


def test_public_url_and_post_html():
    bot = "https://forum-bots.effectivealtruism.org/posts/abc/slug"
    assert s.public_url(bot) == "https://forum.effectivealtruism.org/posts/abc/slug"
    assert s.public_url("https://www.lesswrong.com/posts/x") == "https://www.lesswrong.com/posts/x"
    assert s.public_url(None) is None
    assert s.post_html(post()) == "<p>Body.</p>"
    assert s.post_html(post(contents=None, htmlBody="<p>B</p>")) == "<p>B</p>"
    assert s.post_html(post(contents={"html": None})) == ""


def test_to_record_doc_id_and_crosspost_fields():
    ea = s.FORUMS["eaforum"]
    p = post("ea1", pageUrl="https://forum-bots.effectivealtruism.org/posts/ea1/slug",
             fmCrosspost={"isCrosspost": True, "hostedHere": False, "foreignPostId": "lwXYZ"})
    r = s.to_record(p, ea, "Body.")
    assert r["doc_id"] == "eaf:ea1" and r["source"] == "eaforum" and r["corpus"] == "scrape_2026"
    assert r["url"] == "https://forum.effectivealtruism.org/posts/ea1/slug"
    assert r["crosspost_foreign_id"] == "lwXYZ"
    assert r["title"] == "A title" and r["authors"] == ["Main Author", "Co One"] and r["tags"] == ["AI"]
    assert r["abstract"] is None and r["in_v1"] is False and r["af"] is False
    assert r["date_published"] == datetime(2024, 5, 6, 7, 8, 9, 123000, tzinfo=UTC)
    assert (r["base_score"], r["comment_count"], r["word_count"]) == (10, 3, 120.0)
    assert set(SPEC_COLUMNS) <= set(r)
    assert s.to_record(post(fmCrosspost=None), s.FORUMS["lesswrong"], "")["crosspost_foreign_id"] is None
    assert s.to_record(post(), s.FORUMS["alignmentforum"], "")["doc_id"] == "af:p1"
    assert s.to_record(post(), s.FORUMS["lesswrong"], "")["doc_id"] == "lw:p1"


def test_dedupe_ids_keeps_first():
    out = s.dedupe_ids([{"_id": "a", "n": 1}, {"_id": "b"}, {"_id": "a", "n": 2}])
    assert [p["_id"] for p in out] == ["a", "b"] and out[0]["n"] == 1


# ---------------------------------------------------------------- windows and queries


def test_month_windows_cover_range_contiguously():
    w = s.month_windows()
    assert len(w) == 262  # 2005-01 .. 2026-10
    assert w[0] == (datetime(2005, 1, 1, tzinfo=UTC), datetime(2005, 2, 1, tzinfo=UTC))
    assert w[-1] == (datetime(2026, 10, 1, tzinfo=UTC), datetime(2026, 11, 1, tzinfo=UTC))
    assert all(a[1] == b[0] for a, b in zip(w, w[1:]))
    dec = s.month_windows(datetime(2020, 12, 1, tzinfo=UTC), datetime(2021, 1, 15, tzinfo=UTC))
    assert dec == [(datetime(2020, 12, 1, tzinfo=UTC), datetime(2021, 1, 1, tzinfo=UTC)),
                   (datetime(2021, 1, 1, tzinfo=UTC), datetime(2021, 1, 15, tzinfo=UTC))]
    assert s.window_name(*dec[0]) == "2020-12"


def test_posts_query_terms():
    a, b = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC)
    q_af = s.posts_query(s.FORUMS["alignmentforum"], a, b)
    assert 'after:"2024-01-01T00:00:00Z"' in q_af and 'before:"2024-02-01T00:00:00Z"' in q_af
    assert "af:true" in q_af and "filterSettings" not in q_af and "limit:5000" in q_af
    q_lw = s.posts_query(s.FORUMS["lesswrong"], a, b)
    assert "af:true" not in q_lw and 'tagId:"sYm3HiWcfZvrGu3ui", filterMode:"Required"' in q_lw
    assert "fmCrosspost { isCrosspost hostedHere foreignPostId }" in q_lw


def test_fetch_window_filters_to_exact_window(monkeypatch):
    rows = [post("in1", postedAt="2024-01-01T00:00:00.000Z"), post("in2", postedAt="2024-01-31T23:59:59.000Z"),
            post("before", postedAt="2023-12-31T23:59:59.000Z"), post("after", postedAt="2024-02-01T00:00:00.000Z")]
    monkeypatch.setattr(s, "graphql", lambda forum, q, session: {"posts": {"results": rows}})
    monkeypatch.setattr(s.time, "sleep", lambda _: None)
    a, b = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC)
    keep, log = s.fetch_window(s.FORUMS["lesswrong"], a, b, session=None)
    assert [p["_id"] for p in keep] == ["in1", "in2"]
    assert log == [{"after": "2023-12-31T00:00:00Z", "before": "2024-02-02T00:00:00Z", "raw_rows": 4}]


# ---------------------------------------------------------------- build_frame on synthetic checkpoints


def write_forum(root: Path, name: str, posts: list[dict]) -> None:
    out = root / name
    out.mkdir(parents=True)
    (out / "2024-05.jsonl").write_text("".join(json.dumps(p) + "\n" for p in posts), encoding="utf-8")
    (out / "_manifest.json").write_text(json.dumps({"2024-05": {"posts": len(posts)}}), encoding="utf-8")


@pytest.fixture
def raw_root(tmp_path, monkeypatch):
    serial = lambda posts, workers=None: [s.html_to_text(s.post_html(p)) for p in posts]
    monkeypatch.setattr(s, "bodies_to_text", serial)
    write_forum(tmp_path, "alignmentforum", [
        post("af1", af=True, pageUrl="https://www.alignmentforum.org/posts/af1/x"),
        post("afev", af=True, isEvent=True),
        post("af1", af=True),  # repeated id
    ])
    write_forum(tmp_path, "lesswrong", [
        post("af1", af=True),  # LW copy of an AF post
        post("lwaf", af=True),  # af flag, not in AF scrape
        post("lw1", fmCrosspost={"isCrosspost": True, "hostedHere": True, "foreignPostId": "ea1"}),
        post("", title="empty id"),
        post("lwlate", postedAt="2026-11-01T00:00:01.000Z"),
    ])
    write_forum(tmp_path, "eaforum", [
        post("ea1", pageUrl="https://forum-bots.effectivealtruism.org/posts/ea1/x",
             fmCrosspost={"isCrosspost": True, "hostedHere": False, "foreignPostId": "lw1"},
             contents=None, htmlBody="<p>Backfilled body.</p>", wordCount=None),
        post("ea2", tags=[{"name": "Events", "slug": "events"}]),
    ])
    return tmp_path


def test_build_frame_rules(raw_root):
    df, stats = s.build_frame(raw_root)
    assert df["doc_id"].tolist() == ["af:af1", "eaf:ea1", "lw:lw1"]  # sorted by source, date
    assert stats["alignmentforum"]["raw"] == 2 and stats["alignmentforum"]["events"] == 1
    assert stats["lesswrong"]["af_overlap_dropped"] == 2 and stats["lesswrong"]["empty_id"] == 1
    assert stats["lesswrong"]["kept"] == 1 and stats["eaforum"]["body_backfilled"] == 1
    by = df.set_index("doc_id")
    assert by.loc["eaf:ea1", "text"] == "Backfilled body."
    assert by.loc["eaf:ea1", "url"] == "https://forum.effectivealtruism.org/posts/ea1/x"
    assert by.loc["eaf:ea1", "crosspost_foreign_id"] == "lw1" and by.loc["lw:lw1", "crosspost_foreign_id"] == "ea1"
    assert pd.isna(by.loc["af:af1", "crosspost_foreign_id"])
    assert by.loc["af:af1", "af"] and not by.loc["lw:lw1", "af"]
    assert str(df["date_published"].dt.tz) == "UTC"


def test_to_table_schema_and_dtypes(raw_root):
    df, _ = s.build_frame(raw_root)
    t = s.to_table(df)
    assert t.schema.equals(s.SCHEMA)
    assert t.schema.names[:16] == SPEC_COLUMNS
    assert t.schema.field("authors").type == pa.list_(pa.string())
    assert t.schema.field("date_published").type == pa.timestamp("us", tz="UTC")
    # all-null canonical columns keep their declared types
    assert t.schema.field("abstract").type == pa.string() and t.column("abstract").null_count == 3
    assert t.schema.field("categories").type == pa.list_(pa.string())
    assert t.schema.field("citation_level").type == pa.int64()
    wc = t.column("word_count").to_pylist()
    assert wc[df["doc_id"].tolist().index("eaf:ea1")] is None and 120 in wc


# ---------------------------------------------------------------- data invariants (real parquet)


@pytest.fixture(scope="module")
def forums():
    if not FORUMS_PARQUET.exists():
        pytest.skip("data/interim/forums_2026.parquet not built")
    cols = ["doc_id", "source", "corpus", "date_published", "af", "in_v1", "url", "crosspost_foreign_id"]
    return pd.read_parquet(FORUMS_PARQUET, columns=cols)


@pytest.mark.data
def test_forums_schema():
    import pyarrow.parquet as pq
    if not FORUMS_PARQUET.exists():
        pytest.skip("data/interim/forums_2026.parquet not built")
    assert pq.read_schema(FORUMS_PARQUET).equals(s.SCHEMA, check_metadata=False)


@pytest.mark.data
def test_forums_invariants(forums):
    assert forums["doc_id"].is_unique
    assert str(forums["date_published"].dt.tz) == "UTC"
    assert forums["date_published"].max() <= pd.Timestamp("2026-10-31 23:59:59.999999", tz="UTC")
    assert forums["source"].value_counts().to_dict() == {"lesswrong": 12_515, "eaforum": 5_422,
                                                         "alignmentforum": 4_676}
    prefix = forums["doc_id"].str.split(":").str[0].map({"af": "alignmentforum", "lw": "lesswrong", "eaf": "eaforum"})
    assert (prefix == forums["source"]).all()
    assert (forums["af"] == (forums["source"] == "alignmentforum")).all()
    assert (forums["corpus"] == "scrape_2026").all() and not forums["in_v1"].any()
    assert not forums["url"].str.contains("forum-bots", na=False).any()
    assert forums["crosspost_foreign_id"].notna().sum() == 1_959
