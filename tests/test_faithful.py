import numpy as np
import pytest

from armap import faithful as F


def test_gini_known_values():
    assert F.gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert F.gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert F.gini([]) == 0.0


def test_gini_matches_double_sum():
    x = np.random.default_rng(1).integers(1, 50, size=37)
    brute = np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) ** 2 * x.mean())
    assert F.gini(x) == pytest.approx(brute)


def test_elbow_inertia_non_increasing(docs):
    _, X = docs
    inertia = F.kmeans_elbow(X, ks=range(1, 11))
    vals = [inertia[k] for k in sorted(inertia)]
    assert all(b <= a + 1e-6 for a, b in zip(vals, vals[1:]))
    assert F.elbow_knee(inertia) == 5


def test_kmeans_stability_on_blobs(docs):
    _, X = docs
    st = F.kmeans_stability(X, seeds=[0, 1, 2])
    assert st["mean"] > 0.99


def test_umap_runs_and_is_stable(docs):
    _, X = docs
    a = F.run_umap(X, n_neighbors=30, random_state=42)
    b = F.run_umap(X, n_neighbors=30, random_state=43)
    assert a.shape == (len(X), 2)
    assert 0.0 <= F.neighbor_overlap(a, b, k=10) <= 1.0


def test_author_normalization():
    assert F.normalize_author("Stúart  J. Armstrong") == "stuart armstrong"
    assert F.normalize_author("Stuart_Armstrong") == "stuart armstrong"
    assert F.normalize_author("Anca D. Dragan") == F.normalize_author("Anca Dragan")
    assert F.normalize_author("johnswentworth") == "john wentworth"
    assert F.normalize_author("G Gordon Worley III") == "gordon worley"
    assert F.canonical_author("paulfchristiano") == "Paul Christiano"
    assert F.author_key_short("Stuart J. Armstrong") == "s armstrong"
    assert F.author_key_short("Gordon Worley III") == "g worley"
    assert F.author_key_short("evhub") == "e hubinger"
    assert F.author_key_short("Diffractor") == "diffractor"


def test_author_statistics():
    authors = [["A B", "C D"], ["a b"], ["E F"], None]
    counts = F.articles_per_researcher(authors)
    assert counts["a b"] == 2 and counts["c d"] == 1
    assert F.researchers_per_article(authors).tolist() == [2, 1, 1, 0]


def test_match_clusters_to_paper_recovers_permutation(docs):
    df, X = docs
    labels = F.kmeans(X, 5).labels_
    m = F.match_clusters_to_paper(list(df["authors"]), labels)
    relabeled = F.relabel(labels, m["mapping"])
    truth = np.array([int(d.split(":")[1].split("-")[0]) + 1 for d in df["doc_id"]])
    assert (relabeled == truth).mean() > 0.99
    top = F.top_authors_per_cluster(list(df["authors"]), relabeled)
    assert top[2][0][0] == "Stuart Armstrong"


def test_classifier_separable():
    rng = np.random.default_rng(0)
    pos = rng.normal(3, 1, size=(200, 16))
    neg = rng.normal(-3, 1, size=(200, 16))
    out = F.train_classifier(pos, neg)
    assert out["auc"] > 0.99
    assert len(out["test_idx"]) == 80
    s = F.score(out["model"], np.vstack([pos[:5], neg[:5]]))
    assert F.admit(s).tolist() == [True] * 5 + [False] * 5
    assert F.THRESHOLD == 0.75


def test_source_group():
    assert F.source_group("arxiv") == "arXiv"
    assert F.source_group("alignmentforum") == "AF"
    assert F.source_group("lesswrong", af=True) == "AF"
    assert F.source_group("lesswrong") == "LW"
    assert F.source_group("eaforum") == "EAF"


def test_run_analysis_end_to_end(docs, tmp_path):
    df, X = docs
    res = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                         stability_seeds=[42, 43, 44], log=None)
    assert sum(res["sizes"].values()) == len(df)
    assert set(res["sizes"]) == {1, 2, 3, 4, 5}
    assert res["stability"]["kmeans_ari"]["mean"] > 0.99
    metrics = F.metrics_json(res)
    assert metrics["k"] == 5
    table = F.compare_to_paper(res)
    assert "metric" in F.frame_to_markdown(table)
    again = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                           stability_seeds=[42, 43, 44], log=None)
    assert np.allclose(again["coords"], res["coords"])


def test_two_step_umap_path(docs, tmp_path, monkeypatch):
    _, X = docs
    monkeypatch.setattr(F, "TWO_STEP_UMAP_MIN_DOCS", 10)
    cache = F.StepCache(tmp_path, "fp")
    coords = F.headline_umap(X, cache, 30, 42, lambda *_: None)
    assert coords.shape == (len(X), 2)
    assert len(list(tmp_path.glob("knn_idx_*.npy"))) == 1
    assert np.allclose(F.headline_umap(X, cache, 30, 42, lambda *_: None), coords)


def test_source_group_numpy_and_nullable_bools():
    import pandas as pd

    assert F.source_group("lesswrong", af=np.bool_(True)) == "AF"
    assert F.source_group("lesswrong", af=np.bool_(False)) == "LW"
    assert F.source_group("lesswrong", af=pd.NA) == "LW"
    assert F.source_group("lesswrong", af=float("nan")) == "LW"
    df = pd.DataFrame({"source": ["lesswrong"] * 4 + ["eaforum"],
                       "af": pd.array([True, False, None, True, None], dtype="boolean")})
    assert F.groups_for(df).tolist() == ["AF", "LW", "LW", "AF", "EAF"]
    # read back from Parquet the column is numpy-bool backed
    assert F.groups_for(df.astype({"af": object})).tolist() == ["AF", "LW", "LW", "AF", "EAF"]


def test_paper_style_name_keeps_unabbreviable_names():
    assert F.paper_style_name("Stuart_Armstrong") == "S. Armstrong"
    assert F.paper_style_name("G Gordon Worley III") == "G. Worley III"
    assert F.paper_style_name("Dan H") == "Dan H"
    assert F.paper_style_name("80000 Hours") == "80000 Hours"
    assert F.paper_style_name("Diffractor") == "Diffractor"
    assert F.paper_style_name("Jan H. Kirchner") == "J. Kirchner"


def test_repo_relative():
    assert F.repo_relative(F.ROOT / "outputs" / "x.json") == "outputs/x.json"
    assert F.repo_relative(F.ROOT.resolve() / "data" / "y.parquet") == "data/y.parquet"
    assert "\\" not in F.repo_relative(F.ROOT / "a" / "b")


def test_v1_main_set_rule():
    import pandas as pd

    v1 = pd.DataFrame({
        "doc_id": ["af:1", "af:2", "arxiv:1", "arxiv:2", "arxiv:3", "lw:1"],
        "source": ["alignmentforum", "alignmentforum", "arxiv", "arxiv", "arxiv", "lesswrong"],
        "is_event": [False, True, False, False, False, False],
        "paper_set": [None, None, "arxiv_level0", "csai_filtered", "csai_filtered", None],
        "alignment_text": [None, None, "pos", "pos", "neg", None],
    })
    s = F.v1_main_set(v1)
    assert s["doc_id"].tolist() == ["af:1", "arxiv:1", "arxiv:2"]
    assert s["admission_route"].tolist() == ["v1_af", "v1_level0", "v1_classifier_pos"]


def test_paper_style_name_title_cases_lowercase_surnames():
    assert F.paper_style_name("ryan greenblatt") == "R. Greenblatt"
    assert F.paper_style_name("jan van der waals") == "J. van der Waals"


def _match(S):
    S = np.asarray(S, dtype=float)
    return {"mapping": {i: i + 1 for i in range(5)},
            "similarity": {i: float(S[i, i]) for i in range(5)},
            "similarity_matrix": S.tolist(), "our_clusters": list(range(5))}


def test_label_ambiguity_flags_weak_and_tied_labels(monkeypatch):
    S = np.full((5, 5), 0.01)
    np.fill_diagonal(S, [0.7, 0.7, 0.30, 0.5, 0.20])
    S[2, 4] = 0.28  # cluster 3 nearly ties cluster 5 for paper value: 5 ambiguous
    S[4, 3] = 0.25  # cluster 5 is closer to paper governance than to value
    monkeypatch.setattr(F, "match_by_top5_names", lambda authors, raw: {
        "mapping": {i: i + 1 for i in range(5)}, "overlap_matrix": np.eye(5, dtype=int).tolist()})
    raw = np.arange(5)
    amb = F.label_ambiguity(_match(S), raw, raw + 1, [[]] * 5)
    assert set(amb) == {5}
    assert "governance" in amb[5] and "cluster 3 is about as close" in amb[5]
    res = {"sizes": {c: 1 for c in range(1, 6)}, "cluster_labels": dict(F.PAPER_LABELS),
           "label_ambiguous": amb}
    assert F.display_labels(res)[5] == "value alignment (ambiguous)"
    assert F.display_labels(res)[1] == "agent alignment"


def test_label_ambiguity_names_where_the_paper_researchers_are(monkeypatch):
    S = np.full((5, 5), 0.01)
    np.fill_diagonal(S, [0.7, 0.7, 0.30, 0.5, 0.20])
    S[2, 4] = 0.28  # cluster 3 nearly ties cluster 5 for paper value alignment
    monkeypatch.setattr(F, "match_by_top5_names", lambda authors, raw: {
        "mapping": {i: i + 1 for i in range(5)}, "overlap_matrix": np.eye(5, dtype=int).tolist()})
    raw = np.arange(5)
    authors = [["S. Byrnes"], ["A. Demski"], ["R. Ngo"], ["D. Kokotajlo"], ["X. Nobody"]]
    amb = F.label_ambiguity(_match(S), raw, raw + 1, authors)
    assert "its top 5 hold more of the paper's value alignment researchers (R. Ngo; " in amb[5]
    assert "this cluster's top 5 hold 0)" in amb[5]


def test_paper_agreement_skips_unmatched_paper_clusters():
    res = {"sizes": {1: 10, 2: 10, 3: 10, 4: 10, 6: 10},
           "shares": {c: {"arXiv": 0.9, "AF": 0.1} for c in (1, 2, 3, 4, 6)},
           "top_authors": {}, "gini": {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.3, 6: 0.3}}
    a = F.paper_agreement(res)
    assert "5" not in a["arxiv_share"] and "5" not in a["share_side_matches"]
    assert a["unmatched_paper_clusters"] == [5]
    assert a["share_side_matches_n"] == 2  # agent and tool on the arXiv side; 2 and 4 are not


def test_unmatched_note_names_partner_and_new_cluster():
    res = {"sizes": {1: 1, 2: 1, 3: 1, 4: 1, 6: 1}, "label_threshold": 0.15,
           "cluster_labels": {6: "LLM agents (new)"},
           "match": {"mapping": {0: 1, 1: 2, 2: 3, 3: 4, 4: 5},
                     "similarity": {0: 0.7, 1: 0.8, 2: 0.5, 3: 0.6, 4: 0.03}}}
    note = F.unmatched_note(res, 5)
    assert "similarity 0.03, below 0.15" in note and "cluster 6 LLM agents (new)" in note
