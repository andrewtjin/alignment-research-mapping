import pandas as pd

from armap import corpus as C

BODY = " ".join(f"word{i}" for i in range(300))
OTHER = " ".join(f"other{i}" for i in range(300))


def _row(doc_id, title, text, authors, day, source="lesswrong"):
    return {"doc_id": doc_id, "post_id": doc_id.split(":", 1)[1], "source": source, "title": title,
            "text": text, "authors": authors, "date_published": pd.Timestamp(day, tz="UTC")}


def test_text_match():
    assert C.text_match(BODY, BODY + " a short coda") is True
    assert C.text_match(BODY, OTHER) is False
    # templated thread: the same header, different bodies
    head = " ".join(f"h{i}" for i in range(100))
    assert C.text_match(head + " " + BODY, head + " " + OTHER) is False
    assert C.text_match("deleted", "deleted") is None
    assert C.text_match(None, BODY) is None


def test_same_post_rules():
    a = _row("lw:aaaaaaaaaaaaaaaaa", "Goodhart Taxonomy", BODY, ["Scott Garrabrant"], "2017-12-30")
    legacy = _row("lw:5bd75cc58225bf067037552d", "Goodhart taxonomy", BODY, ["Scott_Garrabrant"],
                  "2019-03-01")
    assert C.same_post(a, legacy)  # legacy-id double record, far apart in time
    far = dict(legacy, post_id="bbbbbbbbbbbbbbbbb", doc_id="lw:bbbbbbbbbbbbbbbbb")
    assert not C.same_post(a, far)  # same text a year later, no legacy id: a repost
    near = dict(far, date_published=pd.Timestamp("2018-01-05", tz="UTC"), authors=["Someone"])
    assert C.same_post(a, near)  # double submission within 14 days
    empty = dict(legacy, text="", date_published=pd.Timestamp("2017-12-30", tz="UTC"))
    assert C.same_post(a, empty)  # missing text: shared author decides
    assert not C.same_post(a, dict(empty, authors=["Someone Else"], post_id="ccccccccccccccccc"))
    assert not C.same_post(a, dict(near, title="Another title"))
    assert not C.same_post(dict(a, text=OTHER), near)


def test_same_post_duplicates_keeps_first_ranked():
    rows = [
        _row("af:aaaaaaaaaaaaaaaaa", "Oracle paper", BODY, ["Stuart Armstrong"], "2017-11-28",
             "alignmentforum"),
        _row("lw:5bd75cc58225bf0670375524", "Oracle paper", BODY, ["Stuart Armstrong"], "2017-11-28"),
        _row("lw:ddddddddddddddddd", "[deleted]", "deleted", ["x"], "2025-03-14"),
        _row("lw:eeeeeeeeeeeeeeeee", "[deleted]", "deleted", ["y"], "2025-03-15"),
        _row("eaf:fffffffffffffffff", "Oracle paper", BODY, ["Stuart Armstrong"], "2017-11-28",
             "eaforum"),
    ]
    assert C.same_post_duplicates(pd.DataFrame(rows)) == ["lw:5bd75cc58225bf0670375524"]


def test_text_crossposts_any_gap():
    ea = pd.DataFrame([_row("eaf:e1", "A post", BODY, ["A"], "2024-01-01", "eaforum"),
                       _row("eaf:e2", "Another", OTHER, ["A"], "2024-01-01", "eaforum")])
    lw = pd.DataFrame([_row("lw:l1", "A post", BODY, ["B"], "2023-01-01"),
                       _row("lw:l2", "Another", BODY, ["A"], "2024-01-02")])
    assert C.text_crossposts(ea, lw) == {"e1"}
    assert C.title_crossposts(ea, lw) == {"e2"}


def test_deleted_placeholder():
    df = pd.DataFrame({"title": ["deleted", "[deleted]", "Deleted", "deleted", "Deleted scenes",
                                 None],
                       "text": ["deleted", None, "  ", "Most of this post was deleted.", "deleted",
                                "deleted"]})
    assert C.deleted_placeholder(df).tolist() == [True, True, True, False, False, False]


def test_norm_title_ignores_punctuation():
    assert C.norm_title("AISN #64: New AGI") == C.norm_title("AISN#64: New AGI")
    assert C.norm_title("AI may attain human level soon") == C.norm_title("AI may attain human-level soon")
    assert C.norm_title("Can Oversight Catch It?") == C.norm_title("Can oversight catch it")
    assert C.norm_title("Thoughts on Toby Ords Series") == C.norm_title("Thoughts on Toby Ords' Series")
    assert C.norm_title("Podcast: Interview") == C.norm_title("Podcast interview")
    assert C.norm_title("A “quoted” title") != C.norm_title("A quoted subtitle")
    assert C.norm_title("?!") == ""


def test_same_post_resubmitted_same_day():
    a = _row("af:5bd75cc58225bf067037507c", "Desiderata for Normalizers", BODY, ["IAFF-User-4"],
             "2015-12-03 20:45", "alignmentforum")
    b = _row("lw:5bd75cc58225bf067037507b", "Desiderata for Normalizers", OTHER, ["IAFF-User-4"],
             "2015-12-03 07:51")
    assert C.same_post(a, b)  # two drafts of one post, 13 hours apart
    assert not C.same_post(a, dict(b, authors=["Someone Else"]))
    assert not C.same_post(a, dict(b, date_published=pd.Timestamp("2015-12-06", tz="UTC")))
