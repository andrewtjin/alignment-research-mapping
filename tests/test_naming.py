import json
import warnings

import numpy as np
import pytest

from armap import faithful as F
from armap import naming as N
from armap.embed import input_strings


def _res(docs, tmp_path, k=5):
    df, X = docs
    return F.run_analysis(df, X, tmp_path / "cache", k=k, n_neighbors=30, ks=range(1, 8),
                          stability_seeds=[], log=None)


def test_relabel_numbers_new_clusters_from_six():
    labels = [0, 1, 2, 3, 0]
    out = F.relabel(labels, {0: 2, 2: 1})
    assert out.tolist() == [2, 6, 1, 7, 2]


def test_paper_mapping_applies_threshold():
    match = {"mapping": {0: 1, 1: 5}, "similarity": {0: 0.4, 1: 0.03}}
    assert F.paper_mapping(match, 0.15) == {0: 1}
    assert F.paper_mapping(match, 0.0) == {0: 1, 1: 5}


def test_threshold_keeps_all_labels_on_clean_blobs(docs, tmp_path):
    res = _res(docs, tmp_path)
    assert res["paper_labels"] == F.PAPER_LABELS
    assert res["label_source"] == {c: "paper" for c in range(1, 6)}


def test_low_similarity_cluster_is_new_and_unnamed(docs, tmp_path, monkeypatch):
    df, X = docs
    res = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                         stability_seeds=[], log=None, label_threshold=1.01)
    assert res["paper_labels"] == {}
    assert sorted(res["sizes"]) == [6, 7, 8, 9, 10]
    with pytest.warns(UserWarning, match="unnamed cluster 6"):
        N.apply_names(res, "test_run", tmp_path / "missing.json")
    assert res["cluster_labels"][6] == "unnamed cluster 6"
    m = F.metrics_json(res)
    assert m["cluster_labels"]["6"] == "unnamed cluster 6"
    assert m["cluster_label_source"]["6"] == "unnamed"
    assert np.isnan(m["paper_agreement"]["gini_spearman_vs_paper"])


def test_names_file_names_new_clusters_and_rejects_stale(docs, tmp_path):
    df, X = docs
    res = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                         stability_seeds=[], log=None, label_threshold=1.01)
    path = tmp_path / "names.json"
    names = {str(c): f"topic {c}" for c in range(6, 11)}
    path.write_text(json.dumps({"runs": {"r": {"k5": {"assignment": res["assignment_hash"],
                                                       "names": names}}}}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        N.apply_names(res, "r", path)
    assert res["cluster_labels"][6] == "topic 6 (new)"
    assert res["label_source"][6] == "config"
    path.write_text(json.dumps({"runs": {"r": {"k5": {"assignment": "0000000000", "names": names}}}}))
    with pytest.raises(N.StaleClusterNames, match="current assignment"):
        N.apply_names(res, "r", path)
    # another k or run is not stale, only unnamed
    with pytest.warns(UserWarning):
        N.apply_names(res, "other", path)


def test_assignment_hash_changes_with_assignment():
    a = N.assignment_hash(["x", "y"], [1, 2])
    assert a == N.assignment_hash(["x", "y"], np.array([1, 2]))
    assert a != N.assignment_hash(["x", "y"], [2, 1])
    assert a != N.assignment_hash(["x", "z"], [1, 2])


def test_evidence_files(docs, tmp_path):
    df, X = docs
    res = _res(docs, tmp_path)
    N.apply_names(res, "test_run", tmp_path / "none.json")
    ev = N.write_evidence(df, X, input_strings(df), res, tmp_path / "out")
    assert (tmp_path / "out" / "cluster_evidence.md").exists()
    saved = json.loads((tmp_path / "out" / "cluster_evidence.json").read_text(encoding="utf-8"))
    assert saved["assignment_hash"] == res["assignment_hash"] == ev["assignment_hash"]
    assert len(saved["clusters"]) == 5
    c = saved["clusters"][0]
    assert set(c["paper_similarity"]) == set(F.PAPER_LABELS.values())
    assert 0 < len(c["top_authors"]) <= N.N_AUTHORS
    assert 0 < len(c["top_words"]) <= N.N_WORDS
    assert len(c["titles_nearest_centroid"]) == N.N_TITLES
    assert sum(c["source_mix"].values()) == c["n"] == sum(c["year_mix"].values())
    words = {w.lower() for w, _ in c["top_words"]}
    assert not words & {"will", "post", "model", "sep"}
    # the nearest titles are members of the cluster
    members = set(np.asarray(res["doc_ids"])[res["labels"] == c["cluster"]])
    assert {t["doc_id"] for t in c["titles_nearest_centroid"]} <= members


def test_labels_flow_into_outputs(docs, tmp_path):
    df, X = docs
    res = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                         stability_seeds=[], log=None, label_threshold=1.01)
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"runs": {"r": {"k5": {"assignment": res["assignment_hash"],
                                                       "names": {"6": "six"}}}}}))
    with pytest.warns(UserWarning):
        N.apply_names(res, "r", path)
    from armap import figures as G

    G.render_cluster_panels(res, input_strings(df), tmp_path / "figs", 2015, 2022)
    t2 = (tmp_path / "figs" / "table2.md").read_text(encoding="utf-8")
    assert "six (new)" in t2 and "unnamed cluster 7" in t2
    a = F.assignments_frame(df, res)
    assert "six (new)" in set(a["cluster_label"])
