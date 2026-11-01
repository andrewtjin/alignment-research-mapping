import numpy as np

from armap.graph import build_interactive_map, read_payload


def test_map_contains_every_point(docs, tmp_path):
    df, _ = docs
    df = df.copy()
    df.loc[0, "title"] = "<script>alert(1)</script> & co"
    df.loc[1, "url"] = "javascript:alert(1)"
    coords = np.random.default_rng(0).normal(size=(len(df), 2))
    labels = np.arange(len(df)) % 5 + 1
    out = build_interactive_map(df, coords, labels, tmp_path / "map.html",
                                cluster_names={1: "agent alignment"})
    html = out.read_text(encoding="utf-8")
    payload = read_payload(html)
    assert payload["n"] == len(df)
    assert len(payload["x"]) == len(payload["y"]) == len(payload["hover"]) == len(df)
    for mode in ("cluster", "source", "year", "corpus"):
        assert len(payload["modes"][mode]["codes"]) == len(df)
    assert "scattergl" in html and "plotly_click" in html and "_blank" in html
    assert "<script>alert(1)" not in html
    assert payload["url"][1] == ""
    assert "1: agent alignment" in payload["modes"]["cluster"]["names"]


def test_compact_map_extra_mode_and_slugs(docs, tmp_path):
    import pandas as pd

    from armap.graph import build_alignment_map, payload_urls

    df, _ = docs
    df = df.copy()
    df["admission_route"] = "v1_af"
    df.loc[0, "url"] = "https://www.lesswrong.com/posts/abc123/a-post-slug"
    df.loc[1, "url"] = "https://arxiv.org/abs/cs/0101001"
    df["af"] = pd.array([True] * len(df), dtype="boolean")
    df.loc[2, "source"] = "lesswrong"
    coords = np.random.default_rng(0).normal(size=(len(df), 2))
    labels = np.arange(len(df)) % 5 + 1
    elbow = np.arange(len(df)) % 7 + 1
    out = build_alignment_map(df, coords, labels, tmp_path / "m.html",
                              cluster_names={1: "agent alignment"},
                              extra_clusterings=[("cluster_elbow", "cluster (elbow k=7)", elbow,
                                                  {6: "six (new)"})])
    html = out.read_text(encoding="utf-8")
    payload = read_payload(html)
    assert list(payload["modes"])[:2] == ["cluster", "cluster_elbow"]
    assert "6: six (new)" in payload["modes"]["cluster_elbow"]["names"]
    assert 'value="cluster_elbow"' in html and "cluster (elbow k=7)" in html
    urls = payload_urls(payload)
    assert urls[0] == "https://www.lesswrong.com/posts/abc123/a-post-slug"
    assert urls[1] == "https://arxiv.org/abs/cs/0101001"
    # numpy-bool af: the LessWrong record of an AF post is grouped as AF
    src = payload["modes"]["source"]
    assert src["names"][src["codes"][2]] == "alignment forum"


def test_compact_map_legend_escapes_query_and_marks_missing_authors(docs, tmp_path):
    from armap.graph import build_alignment_map

    df, _ = docs
    df = df.copy()
    df["admission_route"] = "v1_af"
    df.loc[0, "authors"] = None
    coords = np.random.default_rng(0).normal(size=(len(df), 2))
    out = build_alignment_map(df, coords, np.ones(len(df), dtype=int), tmp_path / "m.html")
    html = out.read_text(encoding="utf-8")
    payload = read_payload(html)
    assert payload["authors"][0] == "(no author listed)"
    assert "showlegend: true" in html
    assert "esc(query)" in html and "replace(/[<>&\"]/g, '')" not in html
