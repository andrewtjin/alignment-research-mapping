"""Cluster names and the evidence they are chosen from.

The paper named its five clusters by reading each cluster's top researchers and
word cloud. Here a cluster keeps one of the paper's Table 2 labels only when its
one-to-one (Hungarian) top-author match to that paper cluster has a similarity
of at least ``LABEL_THRESHOLD`` (``faithful.match_clusters_to_paper``). Every
other cluster is new: its name is read from ``config/cluster_names.json`` and
shown as ``'<name> (new)'``; without a name it is ``'unnamed cluster N'`` and a
warning is raised.

Threshold. In the 2022 main run (3,085 documents) the five matched
similarities are 0.76 (foundations), 0.73 (agent), 0.51 (tool),
0.48 (governance) and 0.17 (value alignment); in the three 2022 sensitivity
variants every match is 0.25 or more. 0.15 is the largest round value that
keeps all five 2022 labels, so every cluster the replication accepts as the
paper's keeps its name, and a cluster whose matched paper researchers put well
under a sixth of their articles in it (the extended k=5 run's fifth cluster:
0.03) does not. ``similarity_chance`` in the evidence is the value expected if
those researchers' articles fell into clusters in proportion to cluster size.

Names file layout (``config/cluster_names.json``)::

    {"runs": {"<run>": {"k<k>": {"assignment": "<hash>",
                                 "names": {"<cluster number>": "<name>"}}}}}

``<hash>`` is ``assignment_hash`` of the run's document ids and cluster
numbers. Names written for another assignment raise ``StaleClusterNames``, so a
changed clustering never inherits names read off a different one.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from armap import faithful as F

LABEL_THRESHOLD = F.LABEL_THRESHOLD
NAMES_PATH = F.ROOT / "config" / "cluster_names.json"
NEW_SUFFIX = " (new)"
N_AUTHORS = 10
N_WORDS = 30
N_TITLES = 20


class StaleClusterNames(RuntimeError):
    """Names in the names file were written for a different cluster assignment."""


def assignment_hash(doc_ids: Sequence[str], labels: Sequence[int]) -> str:
    """Short hash of the (doc_id, cluster number) assignment."""
    h = hashlib.sha1()
    for d, c in zip(doc_ids, np.asarray(labels).tolist()):
        h.update(f"{d}\t{int(c)}\n".encode("utf-8"))
    return h.hexdigest()[:10]


def unnamed(c: int) -> str:
    return f"unnamed cluster {int(c)}"


def load_names(path: Path | str = NAMES_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return {"runs": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(run: str | None, k: int, assignment: str, paper_labels: Mapping[int, str],
            clusters: Sequence[int], path: Path | str = NAMES_PATH) -> tuple[dict, dict]:
    """(label per cluster, label source per cluster): 'paper', 'config' or 'unnamed'.

    Raises StaleClusterNames when the file has names for this run and k but for
    another assignment; warns for every new cluster without a name.
    """
    names: dict = {}
    entry = load_names(path).get("runs", {}).get(run or "", {}).get(f"k{k}") if run else None
    if entry:
        if entry.get("assignment") != assignment:
            raise StaleClusterNames(
                f"{F.repo_relative(path)}: names for run {run!r} k={k} were written for assignment "
                f"{entry.get('assignment')!r}, but the current assignment is {assignment!r}. Read "
                f"the run's cluster_evidence.md and update the entry (or remove it).")
        names = {str(c): str(v).strip() for c, v in (entry.get("names") or {}).items()}
    labels, source = {}, {}
    for c in sorted(int(x) for x in clusters):
        if c in paper_labels:
            labels[c], source[c] = paper_labels[c], "paper"
            if names.get(str(c)):
                warnings.warn(f"{run} k={k}: cluster {c} keeps the paper label "
                              f"{paper_labels[c]!r}; the name {names[str(c)]!r} is ignored")
        elif names.get(str(c)):
            labels[c], source[c] = names[str(c)] + NEW_SUFFIX, "config"
        else:
            labels[c], source[c] = unnamed(c), "unnamed"
            warnings.warn(f"{run or 'run'} k={k}: cluster {c} matches no paper cluster and has no "
                          f"name in {F.repo_relative(path)}; shown as {unnamed(c)!r}")
    return labels, source


def apply_names(res: dict, run: str | None, path: Path | str = NAMES_PATH) -> dict:
    """Set res['cluster_labels'] / res['label_source'] from the paper match and the names file."""
    labels, source = resolve(run, res["k"], res["assignment_hash"], res["paper_labels"],
                             list(res["sizes"]), path)
    res["cluster_labels"], res["label_source"], res["run"] = labels, source, run
    return res


# --------------------------------------------------------------------------- evidence

def top_words(texts: Sequence[str], n: int = N_WORDS) -> list[tuple[str, int]]:
    """The n most frequent word-cloud words (same tokenizer and stopwords as Sup Fig 1)."""
    from wordcloud import WordCloud

    from armap.figures import stopwords

    body = " ".join(t for t in texts if isinstance(t, str))
    if not body.strip():
        return []
    freq = WordCloud(stopwords=stopwords(), min_word_length=2).process_text(body)
    return sorted(((w, int(v)) for w, v in freq.items()), key=lambda kv: (-kv[1], kv[0]))[:n]


def nearest_titles(X: np.ndarray, idx: np.ndarray, n: int = N_TITLES) -> np.ndarray:
    """Row indices (into X) of the n members of ``idx`` closest to their mean (euclidean)."""
    sub = np.asarray(X[idx], dtype=np.float64)
    d = np.linalg.norm(sub - sub.mean(axis=0), axis=1)
    return idx[np.argsort(d, kind="stable")[:n]]


def cluster_evidence(df: pd.DataFrame, X: np.ndarray, texts: Sequence[str], res: dict) -> dict:
    """Per-cluster naming evidence for one run: paper-cluster similarities, top 10
    researchers, top 30 word-cloud words, the 20 titles nearest the centroid and the
    source and year mix."""
    labels = np.asarray(res["labels"])
    raw = np.asarray(res["raw_labels"])
    m = res["match"]
    S = np.asarray(m["similarity_matrix"])
    row_of = {c: i for i, c in enumerate(m["our_clusters"])}
    top = F.top_authors_per_cluster(list(df["authors"]), labels, N_AUTHORS)
    titles = df["title"].fillna("").astype(str).to_numpy()
    ids = df["doc_id"].astype(str).to_numpy()
    years = np.asarray(res["years"])
    groups = np.asarray(res["groups"])
    texts = list(texts)
    n_all = len(labels)
    out = []
    for c in sorted(res["sizes"]):
        members = np.flatnonzero(labels == c)
        r = int(Counter(raw[members].tolist()).most_common(1)[0][0])
        sims = S[row_of[r]]
        paper = m["mapping"].get(r)
        sim = m["similarity"].get(r)
        share = len(members) / n_all
        near = nearest_titles(X, members)
        out.append({
            "cluster": int(c), "label": res["cluster_labels"][c],
            "label_source": res["label_source"][c], "kmeans_id": r,
            "n": int(len(members)), "share_of_docs": round(share, 4),
            "paper_similarity": {F.PAPER_LABELS[row["cluster"]]: round(float(v), 4)
                                 for row, v in zip(F.PAPER_TABLE2, sims)},
            "matched_paper_cluster": None if paper is None else {
                "cluster": int(paper), "label": F.PAPER_LABELS[paper],
                "similarity": round(float(sim), 4), "similarity_chance": round(share, 4)},
            "keeps_paper_label": c in res["paper_labels"],
            "top_authors": [[F.paper_style_name(a), int(v)] for a, v in top.get(c, [])],
            "top_words": [[w, v] for w, v in top_words([texts[i] for i in members])],
            "titles_nearest_centroid": [{"doc_id": ids[i], "title": titles[i], "year": int(years[i]),
                                         "source": str(groups[i])} for i in near],
            "source_mix": {str(g): int(v) for g, v in Counter(groups[members].tolist()).most_common()},
            "year_mix": {str(int(y)): int(v) for y, v in sorted(Counter(years[members].tolist()).items())},
        })
    return {
        "run": res.get("run"), "k": int(res["k"]), "n_docs": int(n_all),
        "assignment_hash": res["assignment_hash"], "label_threshold": res["label_threshold"],
        "rule": "a cluster keeps the paper label of its one-to-one top-author match when the "
                "matched similarity is >= label_threshold; otherwise it is named in "
                f"{F.repo_relative(NAMES_PATH)} under runs.{res.get('run')}.k{res['k']} = "
                f"{{\"assignment\": \"{res['assignment_hash']}\", \"names\": {{\"<cluster>\": \"<name>\"}}}}",
        "paper_labels_kept": int(len(res["paper_labels"])),
        "clusters": out,
    }


def _cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def evidence_markdown(ev: dict) -> str:
    """Readable version of cluster_evidence(): one section per cluster."""
    lines = [f"# Cluster naming evidence: {ev['run']} (k={ev['k']}, {ev['n_docs']:,} documents)", "",
             f"Assignment hash `{ev['assignment_hash']}`; paper labels kept: "
             f"{ev['paper_labels_kept']} of {len(ev['clusters'])}.", "",
             f"Rule: {ev['rule']}.", ""]
    for c in ev["clusters"]:
        mt = c["matched_paper_cluster"]
        match = ("no paper cluster matched" if mt is None else
                 f"matched to paper cluster {mt['cluster']} ({mt['label']}) at similarity "
                 f"{mt['similarity']:.3f} (threshold {ev['label_threshold']}; chance "
                 f"{mt['similarity_chance']:.3f})")
        lines += [f"## Cluster {c['cluster']}: {c['label']}", "",
                  f"- {c['n']:,} documents ({c['share_of_docs']:.1%}); k-means id {c['kmeans_id']}; "
                  f"label from {c['label_source']}; {match}",
                  "- similarity to each paper cluster: " + ", ".join(
                      f"{k} {v:.3f}" for k, v in c["paper_similarity"].items()),
                  "- top researchers: " + ", ".join(f"{a} ({n})" for a, n in c["top_authors"]),
                  "- word-cloud words: " + ", ".join(f"{w} ({n})" for w, n in c["top_words"]),
                  "- sources: " + ", ".join(f"{g} {n:,}" for g, n in c["source_mix"].items()),
                  "- years: " + ", ".join(f"{y}: {n}" for y, n in c["year_mix"].items()), "",
                  "| # | year | source | title nearest the centroid |", "|---|---|---|---|"]
        lines += [f"| {i + 1} | {t['year']} | {t['source']} | {_cell(t['title'])} |"
                  for i, t in enumerate(c["titles_nearest_centroid"])]
        lines.append("")
    return "\n".join(lines)


def write_evidence(df: pd.DataFrame, X: np.ndarray, texts: Sequence[str], res: dict,
                   out_dir) -> dict:
    """cluster_evidence.json and cluster_evidence.md in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = cluster_evidence(df, X, texts, res)
    (out / "cluster_evidence.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    (out / "cluster_evidence.md").write_text(evidence_markdown(ev), encoding="utf-8")
    return ev
