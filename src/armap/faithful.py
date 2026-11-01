"""The paper's analysis methods (PAPER_SPEC sections 1-2)."""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.75
# A cluster keeps a paper label only when its matched top-author similarity reaches this
# (justified in armap.naming).
LABEL_THRESHOLD = 0.15
UMAP_NEIGHBORS = 250
K_CLUSTERS = 5
SEED = 42
ELBOW_KS = tuple(range(1, 21))
# scikit-learn's k-means default at the time of the paper (sklearn 1.0/1.1, 2022).
KMEANS_N_INIT = 10

# Table 2 of the paper. "Clarck" in the paper is Jack Clark; keyed by first
# initial + surname to match author_key_short().
PAPER_TABLE2 = [
    {"cluster": 1, "label": "agent alignment", "n": 567,
     "authors": {"s levine": 55, "p abbeel": 34, "a dragan": 29, "s russell": 23, "s armstrong": 22}},
    {"cluster": 2, "label": "alignment foundations", "n": 988,
     "authors": {"s armstrong": 154, "s garrabrant": 95, "a demski": 94, "j wentworth": 57, "diffractor": 44}},
    {"cluster": 3, "label": "tool alignment", "n": 593,
     "authors": {"j steinhardt": 20, "d hendrycks": 17, "e hubinger": 14, "p christiano": 13, "p kohli": 11}},
    {"cluster": 4, "label": "AI governance", "n": 383,
     "authors": {"d kokotajlo": 21, "a dafoe": 19, "g worley": 11, "j clark": 10, "s armstrong": 9}},
    {"cluster": 5, "label": "value alignment", "n": 670,
     "authors": {"s armstrong": 54, "s byrnes": 32, "p christiano": 29, "r ngo": 25, "r shah": 25}},
]
PAPER_LABELS = {row["cluster"]: row["label"] for row in PAPER_TABLE2}

# Targets read from the paper's text and figures (approximate where read off a plot).
PAPER_TARGETS = {
    "n_af": 2138,
    "n_arxiv_level0": 707,
    "n_level1": 1679,
    "n_quantum": 1000,
    "n_csai_filtered": 4621,
    "k": 5,
    "table2_total": 3201,
    "classifier_test_auc": 0.75,
    "gini_approx": {"alignment foundations": 0.65, "value alignment": 0.55,
                    "agent alignment": 0.35, "tool alignment": 0.35, "AI governance": 0.35},
    # Fig 3e bars read off the figure (page 7, rendered at 400 dpi); the text's approximations
    # are gini_approx. Comparisons and the Spearman rho use the read-off values.
    "gini_readoff": {"agent alignment": 0.38, "alignment foundations": 0.66,
                     "tool alignment": 0.30, "AI governance": 0.39, "value alignment": 0.52},
    "mostly_arxiv": ["agent alignment", "tool alignment"],
    "mostly_af": ["alignment foundations", "AI governance", "value alignment"],
    "researchers_over_60": ["s armstrong", "s garrabrant", "a demski", "j wentworth",
                            "p christiano", "s levine"],
}


# --------------------------------------------------------------------------- projection

def umap_knn(X: np.ndarray, n_neighbors: int = UMAP_NEIGHBORS, random_state: int = SEED
             ) -> tuple[np.ndarray, np.ndarray]:
    """UMAP's own k-NN graph (NN-descent, euclidean), computed separately so it can be cached."""
    from sklearn.utils import check_random_state
    from umap.umap_ import nearest_neighbors

    n_neighbors = min(n_neighbors, len(X) - 1)
    idx, dist, _ = nearest_neighbors(np.asarray(X, dtype=np.float32), n_neighbors, "euclidean",
                                     {}, False, check_random_state(random_state),
                                     low_memory=True, n_jobs=1)
    return idx, dist


def run_umap(X: np.ndarray, n_neighbors: int = UMAP_NEIGHBORS, random_state: int | None = SEED,
             knn: tuple[np.ndarray, np.ndarray] | None = None, **kwargs) -> np.ndarray:
    """2-D UMAP with umap-learn defaults apart from n_neighbors and the seed.

    ``knn`` = (indices, distances) from umap_knn() skips the neighbour search.
    """
    import warnings

    import umap

    n_neighbors = min(n_neighbors, len(X) - 1)
    if knn is not None:
        kwargs["precomputed_knn"] = (knn[0], knn[1])
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=random_state,
                        **kwargs)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value .* overridden")
        warnings.filterwarnings("ignore", message="precomputed_knn")
        return reducer.fit_transform(np.asarray(X, dtype=np.float32))


def knn_sets(coords: np.ndarray, k: int) -> np.ndarray:
    """Indices of each point's k nearest neighbours (self excluded)."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)
    return idx[:, 1:]


def neighbor_overlap(a: np.ndarray, b: np.ndarray, k: int = 15) -> float:
    """Mean fraction of shared k-nearest neighbours between two embeddings of the same points."""
    na, nb = knn_sets(a, k), knn_sets(b, k)
    shared = [len(set(x).intersection(y)) / k for x, y in zip(na, nb)]
    return float(np.mean(shared))


def umap_stability(X: np.ndarray, seeds: Sequence[int], k: int = 15,
                   embeddings: dict[int, np.ndarray] | None = None,
                   n_neighbors: int = UMAP_NEIGHBORS) -> dict:
    """Pairwise k-NN overlap of UMAP layouts across seeds."""
    embs = embeddings if embeddings is not None else {
        s: run_umap(X, n_neighbors=n_neighbors, random_state=s) for s in seeds}
    vals = [neighbor_overlap(embs[a], embs[b], k) for a, b in itertools.combinations(seeds, 2)]
    return {"metric": f"mean shared {k}-NN fraction (pairwise)", "seeds": list(seeds),
            "mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


# --------------------------------------------------------------------------- clustering

def kmeans(X: np.ndarray, k: int = K_CLUSTERS, random_state: int = SEED,
           n_init: int = KMEANS_N_INIT):
    """Fit scikit-learn k-means on the 768-d embedding; returns the fitted model."""
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(X)


def kmeans_elbow(X: np.ndarray, ks: Iterable[int] = ELBOW_KS, random_state: int = SEED,
                 n_init: int = KMEANS_N_INIT) -> dict[int, float]:
    """Sum of squared residuals (inertia) for each k."""
    return {int(k): float(kmeans(X, k, random_state, n_init).inertia_) for k in ks}


def elbow_knee(inertia: dict[int, float]) -> int:
    """k farthest from the chord between the first and last elbow points."""
    ks = np.array(sorted(inertia))
    ys = np.array([inertia[k] for k in ks])
    xn = (ks - ks[0]) / max(ks[-1] - ks[0], 1)
    yn = (ys - ys.min()) / max(ys.max() - ys.min(), 1e-12)
    dist = np.abs((yn[-1] - yn[0]) * xn - (xn[-1] - xn[0]) * yn + xn[-1] * yn[0] - yn[-1] * xn[0])
    return int(ks[int(np.argmax(dist))])


def kmeans_stability(X: np.ndarray, seeds: Sequence[int], k: int = K_CLUSTERS,
                     n_init: int = KMEANS_N_INIT) -> dict:
    """Pairwise adjusted Rand index of k-means labels across seeds."""
    from sklearn.metrics import adjusted_rand_score

    labels = {s: kmeans(X, k, s, n_init).labels_ for s in seeds}
    vals = [adjusted_rand_score(labels[a], labels[b]) for a, b in itertools.combinations(seeds, 2)]
    return {"metric": "adjusted Rand index (pairwise)", "seeds": list(seeds),
            "mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


# --------------------------------------------------------------------------- inequality

def gini(counts: Sequence[float]) -> float:
    """G = sum_i sum_j |x_i - x_j| / (2 n^2 mean(x)) (half the relative mean absolute difference)."""
    x = np.asarray(counts, dtype=np.float64)
    if x.size == 0 or x.mean() == 0:
        return 0.0
    sx = np.sort(x)
    n = sx.size
    # sum_i sum_j |x_i - x_j| = 2 * sum_i (2i - n - 1) x_(i) for sorted x, i = 1..n
    total = 2.0 * np.sum((2 * np.arange(1, n + 1) - n - 1) * sx)
    return float(total / (2 * n**2 * x.mean()))


# --------------------------------------------------------------------------- authors

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def as_list(value) -> list[str]:
    """Coerce a list/array/None author cell into a list of non-empty strings."""
    if value is None or (isinstance(value, float) and value != value):
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(v) for v in value if v is not None and str(v).strip()]


# Forum usernames that are plainly the poster's own name (or self-published
# identities) mapped to the name used on arXiv, so one researcher is counted
# once across AF and arXiv. Underscored names ("Stuart_Armstrong") need no entry.
AUTHOR_ALIASES = {
    "abramdemski": "Abram Demski", "johnswentworth": "John Wentworth",
    "paulfchristiano": "Paul Christiano", "evhub": "Evan Hubinger", "jsteinhardt": "Jacob Steinhardt",
    "jessicata": "Jessica Taylor", "turntrout": "Alex Turner", "adamshimi": "Adam Shimi",
    "danielfilan": "Daniel Filan", "michaelcohen": "Michael Cohen", "davidmanheim": "David Manheim",
    "vojtakovarik": "Vojta Kovarik", "alexmennen": "Alex Mennen", "jesseclifton": "Jesse Clifton",
    "ryancarey": "Ryan Carey", "tsvibt": "Tsvi Benson-Tilsen", "jsevillamol": "Jaime Sevilla",
    "vika": "Victoria Krakovna", "habryka": "Oliver Habryka", "riceissa": "Issa Rice",
    "abergal": "Asya Bergal", "zhukeepa": "Alex Zhu",
    "leogao": "Leo Gao", "koenholtman": "Koen Holtman", "sameisenstat": "Sam Eisenstat",
    "tom4everitt": "Tom Everitt", "janleike": "Jan Leike", "katjagrace": "Katja Grace",
    "stuhlmueller": "Andreas Stuhlmuller", "cullenokeefe": "Cullen O'Keefe",
    # first-name spelling variants of one researcher within v1
    "danielhendrycks": "Dan Hendrycks", "alexandermattturner": "Alex Turner",
    "benjafallenstein": "Benya Fallenstein", "vojtechkovarik": "Vojta Kovarik",
}

# Forum pseudonyms kept verbatim (an underscore in them is not a first/last-name
# separator, and they have no initial-plus-surname form).
PSEUDONYMS = {"cousin_it", "vlad_m", "william_s", "grue_slinky", "iaff-user-4"}

_SURNAME_PARTICLES = {"van", "von", "de", "der", "den", "la", "le", "du", "da", "di", "del", "dos"}


def _fold(name: str) -> str:
    """Strip accents, lowercase, turn underscores/punctuation into spaces."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s-]", " ", text.lower()).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def canonical_author(name: str) -> str:
    """Display name with forum aliases resolved and underscores replaced."""
    raw = str(name).strip()
    if raw.lower() in PSEUDONYMS:
        return raw
    alias = AUTHOR_ALIASES.get(re.sub(r"[\s_.]", "", raw).lower())
    return alias or re.sub(r"\s+", " ", raw.replace("_", " ")).strip()


def paper_style_name(name: str) -> str:
    """Name as the paper prints it: first initial + surname ('Stuart_Armstrong' -> 'S. Armstrong',
    'G Gordon Worley III' -> 'G. Worley III'); pseudonyms and single names are kept as they are."""
    disp = canonical_author(name)
    if str(name).strip().lower() in PSEUDONYMS:
        return disp
    tokens = disp.replace(".", ". ").split()
    suffix = []
    while len(tokens) > 1 and tokens[-1].lower().strip(".,") in _SUFFIXES:
        suffix.insert(0, tokens.pop())
    if len(tokens) < 2:
        return disp
    i = len(tokens) - 1
    while i > 1 and tokens[i - 1].lower() in _SURNAME_PARTICLES:
        i -= 1
    surname = " ".join(tokens[i:] + suffix)
    if surname == surname.lower():  # forum names typed in lower case ('ryan greenblatt')
        surname = " ".join(t if t in _SURNAME_PARTICLES else t[:1].upper() + t[1:]
                           for t in surname.split())
    first = tokens[0].strip(".")
    # an initial needs a letter to abbreviate and a surname longer than one letter;
    # forum names such as 'Dan H' or '80000 Hours' are kept as written
    if not first or not first[0].isalpha() or len(tokens[-1].strip(".")) < 2:
        return disp
    return f"{first[0].upper()}. {surname}"


def paper_key_display(key: str) -> str:
    """Table 2 key ('s levine', 'diffractor') in the paper's print style ('S. Levine')."""
    tokens = key.split()
    if len(tokens) < 2:
        return key[:1].upper() + key[1:]
    return f"{tokens[0].upper()}. {' '.join(t.capitalize() for t in tokens[1:])}"


def normalize_author(name: str) -> str:
    """Researcher key: alias-resolved, accent/case/punctuation-insensitive, middle initials and
    generational suffixes dropped ('Anca D. Dragan' and 'Anca Dragan' -> 'anca dragan')."""
    tokens = _fold(canonical_author(name)).split()
    tokens = [t for t in tokens if t not in _SUFFIXES] or tokens
    if len(tokens) > 2:
        kept = [t for t in tokens if len(t) > 1]
        tokens = kept if len(kept) >= 2 else tokens
    return " ".join(tokens)


def author_key_short(name: str) -> str:
    """First initial + surname ('Stuart J. Armstrong' -> 's armstrong'); single tokens kept."""
    tokens = normalize_author(name).replace("-", " ").split()
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    return f"{tokens[0][0]} {tokens[-1]}"


def articles_per_researcher(authors: Iterable) -> pd.Series:
    """Article count per normalized researcher name, descending."""
    counts = Counter()
    for cell in authors:
        for key in {normalize_author(a) for a in as_list(cell)}:
            if key:
                counts[key] += 1
    # ties broken by name so the order does not depend on string-hash randomization
    return pd.Series(counts, dtype="int64").sort_index().sort_values(ascending=False, kind="stable")


def researchers_per_article(authors: Iterable) -> np.ndarray:
    """Number of listed authors per article."""
    return np.array([len(as_list(cell)) for cell in authors], dtype=int)


def display_names(authors: Iterable) -> dict[str, str]:
    """Most frequent alias-resolved display spelling per normalized name."""
    seen: dict[str, Counter] = {}
    for cell in authors:
        for a in as_list(cell):
            seen.setdefault(normalize_author(a), Counter())[canonical_author(a)] += 1
    return {k: c.most_common(1)[0][0] for k, c in seen.items()}


def gini_per_cluster(authors: Sequence, labels: Sequence[int]) -> dict[int, float]:
    """Gini of articles-per-researcher within each cluster."""
    frame = pd.DataFrame({"authors": list(authors), "label": np.asarray(labels)})
    return {int(c): gini(articles_per_researcher(g["authors"]).to_numpy())
            for c, g in frame.groupby("label")}


def top_authors_per_cluster(authors: Sequence, labels: Sequence[int], n: int = 5
                            ) -> dict[int, list[tuple[str, int]]]:
    """Top-n researchers (display name, articles) per cluster."""
    names = display_names(authors)
    frame = pd.DataFrame({"authors": list(authors), "label": np.asarray(labels)})
    out = {}
    for c, g in frame.groupby("label"):
        counts = articles_per_researcher(g["authors"]).head(n)
        out[int(c)] = [(names.get(k, k), int(v)) for k, v in counts.items()]
    return out


def short_key_counts(authors: Sequence, labels: Sequence[int]) -> dict[int, Counter]:
    """Per-cluster article counts keyed by author_key_short."""
    out: dict[int, Counter] = {}
    for cell, lab in zip(authors, np.asarray(labels)):
        keys = {author_key_short(a) for a in as_list(cell)}
        out.setdefault(int(lab), Counter()).update(k for k in keys if k)
    return out


def match_clusters_to_paper(authors: Sequence, labels: Sequence[int],
                            table: list[dict] = PAPER_TABLE2) -> dict:
    """Hungarian matching of our clusters to Table 2 by top-author overlap.

    For each Table 2 researcher (keyed by first initial + surname) we take the
    share of their articles that falls in each of our clusters; the similarity
    of our cluster c to paper cluster p is the average of those shares over p's
    top researchers, weighted by their article counts in Table 2. Shares (not
    raw counts) keep one prolific author from dominating every cluster.
    """
    from scipy.optimize import linear_sum_assignment

    vocab = sorted({a for row in table for a in row["authors"]})
    ours = short_key_counts(authors, labels)
    ids = sorted(ours)
    U = np.array([[ours[c].get(a, 0) for a in vocab] for c in ids], dtype=float)
    P = np.array([[row["authors"].get(a, 0) for a in vocab] for row in table], dtype=float)
    share = U / np.maximum(U.sum(axis=0, keepdims=True), 1)
    S = share @ (P / P.sum(axis=1, keepdims=True)).T
    rows, cols = linear_sum_assignment(-S)
    mapping = {int(ids[r]): int(table[c]["cluster"]) for r, c in zip(rows, cols)}
    return {
        "mapping": mapping,
        "labels": {k: PAPER_LABELS[v] for k, v in mapping.items()},
        "similarity": {int(ids[r]): float(S[r, c]) for r, c in zip(rows, cols)},
        "similarity_matrix": S.round(4).tolist(),
        "our_clusters": [int(c) for c in ids],
    }


def match_by_top5_names(authors: Sequence, labels: Sequence[int], n: int = 5,
                        table: list[dict] = PAPER_TABLE2) -> dict:
    """Diagnostic alternative to match_clusters_to_paper: Hungarian matching on the number
    of the paper's top-5 researchers found in each of our clusters' top n."""
    from scipy.optimize import linear_sum_assignment

    ours = short_key_counts(authors, labels)
    ids = sorted(ours)
    tops = {c: {k for k, _ in sorted(ours[c].items(), key=lambda kv: (-kv[1], kv[0]))[:n]}
            for c in ids}
    M = np.array([[len(tops[c] & set(row["authors"])) for row in table] for c in ids], dtype=float)
    rows, cols = linear_sum_assignment(-M)
    return {"mapping": {int(ids[r]): int(table[c]["cluster"]) for r, c in zip(rows, cols)},
            "overlap_total": int(M[rows, cols].sum()), "overlap_matrix": M.astype(int).tolist()}


FIRST_NEW_CLUSTER = max(PAPER_LABELS) + 1


def paper_mapping(match: dict, threshold: float = LABEL_THRESHOLD) -> dict[int, int]:
    """The Hungarian mapping restricted to matches with similarity >= threshold."""
    return {r: p for r, p in match["mapping"].items() if match["similarity"][r] >= threshold}


def relabel(labels: Sequence[int], mapping: dict[int, int]) -> np.ndarray:
    """Map raw k-means ids to paper cluster numbers; ids without a paper cluster are
    numbered 6, 7, ... in raw-id order."""
    raw = [int(l) for l in labels]
    new = {r: FIRST_NEW_CLUSTER + i for i, r in enumerate(sorted(set(raw) - set(mapping)))}
    return np.array([mapping.get(r, new.get(r)) for r in raw], dtype=int)


# A kept paper label is flagged ambiguous when another of our clusters reaches this share of
# its matched similarity to the same paper cluster (a near tie for the label).
AMBIGUOUS_TIE = 0.9
AMBIGUOUS_SUFFIX = " (ambiguous)"


def label_ambiguity(match: dict, raw: Sequence[int], labels: Sequence[int], authors: Sequence,
                    threshold: float = LABEL_THRESHOLD) -> dict[int, str]:
    """Reasons a kept paper label is weakly supported, by cluster number.

    A label is flagged when the cluster is more similar to another paper cluster than to the
    one it was matched to, when another of our clusters comes within AMBIGUOUS_TIE of its
    similarity to the matched paper cluster, or when matching on top-5 names
    (match_by_top5_names) gives the cluster a paper cluster whose top 5 it shares more of. The label is kept
    (the spec's rule); the flag is shown next to it. A near-tie note also says when the rival
    cluster's top 5 hold more of the paper cluster's named researchers."""
    S = np.asarray(match["similarity_matrix"], dtype=float)
    rows = list(match["our_clusters"])
    number = {int(r): int(c) for r, c in set(zip(np.asarray(raw).tolist(),
                                                  np.asarray(labels).tolist()))}
    alt = match_by_top5_names(authors, raw)
    M = np.asarray(alt["overlap_matrix"])
    # the top 5 as Table 2 shows them (full names), keyed like the paper's names
    tops = {c: {author_key_short(a) for a, _ in v}
            for c, v in top_authors_per_cluster(authors, raw, 5).items()}
    out = {}
    for r, p in sorted(paper_mapping(match, threshold).items()):
        i = rows.index(r)
        s = S[i, p - 1]
        notes = []
        best = int(np.argmax(S[i])) + 1
        if best != p:
            notes.append(f"closest to paper {PAPER_LABELS[best]} (similarity {S[i, best - 1]:.3f} "
                         f"vs {s:.3f} for paper {PAPER_LABELS[p]})")
        paper_top = set(next(t["authors"] for t in PAPER_TABLE2 if t["cluster"] == p))
        mine = tops.get(r, set()) & paper_top
        for j, other in enumerate(rows):
            if j != i and S[j, p - 1] >= AMBIGUOUS_TIE * s:
                note = (f"cluster {number[other]} is about as close or closer to paper "
                        f"{PAPER_LABELS[p]} ({S[j, p - 1]:.3f} vs {s:.3f})")
                # say where the paper cluster's named researchers went when the rival has more
                theirs = tops.get(other, set()) & paper_top
                if len(theirs) > len(mine):
                    note += (f", and its top 5 hold more of the paper's {PAPER_LABELS[p]} "
                             f"researchers ({', '.join(paper_key_display(k) for k in sorted(theirs))}"
                             f"; this cluster's top 5 hold {len(mine)})")
                notes.append(note)
        q = alt["mapping"].get(r)
        if q is not None and q != p and M[i, q - 1] > M[i, p - 1]:
            notes.append(f"its top 5 hold {M[i, q - 1]} of paper {PAPER_LABELS[q]}'s top 5 "
                         f"and {M[i, p - 1]} of paper {PAPER_LABELS[p]}'s")
        if notes:
            out[number[r]] = "; ".join(notes)
    return out


def display_labels(res: dict) -> dict[int, str]:
    """Cluster labels for figures, tables and maps: ambiguous paper labels are marked."""
    amb = res.get("label_ambiguous", {})
    return {int(c): cluster_label(res, c) + (AMBIGUOUS_SUFFIX if int(c) in amb else "")
            for c in res["sizes"]}


# --------------------------------------------------------------------------- shares

def share_by_cluster(groups: Sequence[str], labels: Sequence[int]) -> dict[int, dict[str, float]]:
    """Fraction of each group (e.g. AF / arXiv) within each cluster."""
    tab = pd.crosstab(np.asarray(labels), np.asarray(groups), normalize="index")
    return {int(c): {str(g): float(v) for g, v in row.items()} for c, row in tab.iterrows()}


# --------------------------------------------------------------------------- classifier

def train_classifier(level0: np.ndarray, level1: np.ndarray, test_size: float = 0.2,
                     random_state: int = SEED) -> dict:
    """LogisticRegression(max_iter=1000), level-0 positive vs level-1 negative, 80/20 split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split

    X = np.vstack([level0, level1]).astype(np.float32)
    y = np.r_[np.ones(len(level0), int), np.zeros(len(level1), int)]
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=random_state)
    model = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    s = model.predict_proba(X[te])[:, 1]
    fpr, tpr, _ = roc_curve(y[te], s)
    return {"model": model, "auc": float(roc_auc_score(y[te], s)), "roc": (fpr, tpr),
            "train_idx": tr, "test_idx": te, "test_scores": s, "test_labels": y[te]}


def score(model, X: np.ndarray) -> np.ndarray:
    """Probability of being alignment research (level-0)."""
    if len(X) == 0:
        return np.zeros(0)
    return model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]


def admit(scores: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Paper's filter: score >= 0.75."""
    return np.asarray(scores) >= threshold


# --------------------------------------------------------------------------- groups

GROUP_ORDER = ["AF", "LW", "EAF", "arXiv", "other"]


def _is_true(value) -> bool:
    """True for Python and numpy True only (None, NA and NaN are not true)."""
    return isinstance(value, (bool, np.bool_)) and bool(value)


def source_group(source, af=None) -> str:
    """Coarse source group used for colouring: AF, LW, EAF, arXiv or other.

    ``af`` may be a Python or numpy bool (Parquet ``boolean`` columns read as
    numpy bools), None or NA; only a true value makes a forum post AF.
    """
    s = str(source or "").lower().replace(" ", "").replace("_", "")
    if "arxiv" in s:
        return "arXiv"
    if _is_true(af) or "alignmentforum" in s:
        return "AF"
    if "lesswrong" in s:
        return "LW"
    if "eaforum" in s or "effectivealtruism" in s:
        return "EAF"
    return "other"


def groups_for(df: pd.DataFrame) -> np.ndarray:
    """source_group for each row of a canonical frame."""
    af = df["af"].astype(object) if "af" in df else pd.Series([None] * len(df), index=df.index)
    return np.array([source_group(s, a) for s, a in zip(df["source"], af)])


# --------------------------------------------------------------------------- 2022 sets

def v1_main_parts(v1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three parts of the 2022 main analysis set (PAPER_SPEC section 2), each with
    admission_route: every v1 AF post that is not an event, the v1 level-0 papers and
    the v1 classifier-added papers reviewed alignment_text == "pos"."""
    event = v1["is_event"].fillna(False).astype(bool)
    af = v1[(v1["source"] == "alignmentforum") & ~event].assign(admission_route="v1_af")
    level0 = v1[v1["paper_set"] == "arxiv_level0"].assign(admission_route="v1_level0")
    cls = v1[(v1["paper_set"] == "csai_filtered") & (v1["alignment_text"] == "pos")]
    return {"af": af, "level0": level0, "cls": cls.assign(admission_route="v1_classifier_pos")}


def v1_main_set(v1: pd.DataFrame) -> pd.DataFrame:
    """The 2022 main analysis set, deduplicated by doc_id and sorted."""
    df = pd.concat(list(v1_main_parts(v1).values())).drop_duplicates("doc_id")
    return df.sort_values("doc_id").reset_index(drop=True)


# --------------------------------------------------------------------------- full analysis

STABILITY_SEEDS = tuple(range(42, 52))


class StepCache:
    """Per-step result cache under <out_dir>/cache, keyed by a data fingerprint."""

    def __init__(self, directory, fingerprint: str):
        from pathlib import Path

        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fp = fingerprint

    def array(self, name: str, fn):
        """Load <name>.npy for this fingerprint or compute and save it."""
        path = self.dir / f"{name}_{self.fp}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        value = np.asarray(fn())
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, value)
        tmp.replace(path)
        return value

    def number(self, name: str, fn) -> float:
        """Scalar variant of array()."""
        return float(self.array(name, lambda: np.array([fn()]))[0])


def fingerprint(doc_ids: Sequence[str], X: np.ndarray) -> str:
    """Short hash of the document set and embedding values."""
    import hashlib

    h = hashlib.sha1("\n".join(map(str, doc_ids)).encode("utf-8"))
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    return h.hexdigest()[:12]


def decimal_years(dates) -> np.ndarray:
    """UTC timestamps as decimal years."""
    d = pd.to_datetime(pd.Series(dates), utc=True, errors="coerce")
    year = d.dt.year.to_numpy(dtype=float, na_value=np.nan)
    doy = d.dt.day_of_year.to_numpy(dtype=float, na_value=np.nan)
    return year + (doy - 1) / 365.25


TWO_STEP_UMAP_MIN_DOCS = 20000


def headline_umap(X: np.ndarray, cache: "StepCache", n_neighbors: int, seed: int, log) -> np.ndarray:
    """Seeded UMAP; above 20k docs the k-NN graph and the layout are cached as separate steps.

    Seeded umap-learn runs single-threaded (measured 219 s at 20k docs), so for
    large corpora the neighbour search and the layout are split to keep each
    resumable step short.
    """
    name = f"umap_s{seed}_n{n_neighbors}"
    if len(X) < TWO_STEP_UMAP_MIN_DOCS:
        return cache.array(name, lambda: run_umap(X, n_neighbors, seed))
    log("k-NN graph step")
    idx = cache.array(f"knn_idx_s{seed}_n{n_neighbors}",
                      lambda: _knn_cached(X, cache, n_neighbors, seed)[0])
    dist = cache.array(f"knn_dist_s{seed}_n{n_neighbors}",
                       lambda: _knn_cached(X, cache, n_neighbors, seed)[1])
    log("layout step")
    return cache.array(f"{name}_2step", lambda: run_umap(X, n_neighbors, seed, knn=(idx, dist)))


_KNN_MEMO: dict = {}


def _knn_cached(X, cache, n_neighbors, seed):
    """Compute the k-NN graph once per process for both cached halves."""
    key = (cache.fp, n_neighbors, seed)
    if key not in _KNN_MEMO:
        _KNN_MEMO[key] = umap_knn(X, n_neighbors, seed)
    return _KNN_MEMO[key]


def run_analysis(df: pd.DataFrame, X: np.ndarray, cache_dir, k: int = K_CLUSTERS,
                 n_neighbors: int = UMAP_NEIGHBORS, seed: int = SEED,
                 ks: Sequence[int] = ELBOW_KS, stability_seeds: Sequence[int] = STABILITY_SEEDS,
                 umap_stability_max_docs: int | None = None, log=print,
                 label_threshold: float = LABEL_THRESHOLD) -> dict:
    """The paper's full pipeline on one analysis set: UMAP, elbow, k-means, Gini, matching.

    Clusters whose top-author match to the paper reaches ``label_threshold`` take that
    paper cluster's number and label; the others are numbered from 6 and labelled
    'unnamed cluster N' until armap.naming.apply_names() names them.
    """
    log = log or (lambda *_: None)
    doc_ids = df["doc_id"].astype(str).tolist()
    cache = StepCache(cache_dir, fingerprint(doc_ids, X))
    authors = list(df["authors"])
    groups = groups_for(df)

    log(f"UMAP (n_neighbors={n_neighbors}, seed={seed}) on {len(X)} docs")
    coords = headline_umap(X, cache, n_neighbors, seed, log)
    log(f"k-means elbow k={min(ks)}..{max(ks)}")
    inertia = {int(kk): cache.number(f"inertia_k{kk}_s{seed}",
                                     lambda kk=kk: kmeans(X, kk, seed).inertia_) for kk in ks}
    log(f"k-means k={k}")
    raw = cache.array(f"kmeans_k{k}_s{seed}", lambda: kmeans(X, k, seed).labels_).astype(int)
    match = match_clusters_to_paper(authors, raw)
    labels = relabel(raw, paper_mapping(match, label_threshold))
    paper_labels = {int(p): PAPER_LABELS[p] for p in paper_mapping(match, label_threshold).values()}
    ambiguous = label_ambiguity(match, raw, labels, authors, label_threshold)

    stability = {}
    if stability_seeds and len(stability_seeds) > 1:
        stability = _stability(X, cache, k, n_neighbors, list(stability_seeds),
                               umap_stability_max_docs, seed, log)

    return {
        "doc_ids": doc_ids, "coords": coords, "inertia": inertia, "knee": elbow_knee(inertia),
        "k": k, "raw_labels": raw, "labels": labels, "match": match, "groups": groups,
        "label_threshold": label_threshold, "paper_labels": paper_labels,
        "label_ambiguous": ambiguous,
        "cluster_labels": {int(c): paper_labels.get(int(c), f"unnamed cluster {int(c)}")
                           for c in np.unique(labels)},
        "label_source": {int(c): "paper" if int(c) in paper_labels else "unnamed"
                         for c in np.unique(labels)},
        "assignment_hash": _assignment_hash(doc_ids, labels),
        "years": pd.to_datetime(df["date_published"], utc=True).dt.year.to_numpy(),
        "dec_years": decimal_years(df["date_published"]),
        "sizes": {int(c): int(n) for c, n in zip(*np.unique(labels, return_counts=True))},
        "gini": gini_per_cluster(authors, labels),
        "shares": share_by_cluster(groups, labels),
        "top_authors": top_authors_per_cluster(authors, labels, 5),
        "per_researcher": articles_per_researcher(authors),
        "names": display_names(authors),
        "n_authors": researchers_per_article(authors),
        "stability": stability,
    }


def _assignment_hash(doc_ids, labels) -> str:
    from armap.naming import assignment_hash

    return assignment_hash(doc_ids, labels)


def cluster_label(res: dict, c: int) -> str:
    """Display label of cluster c in an analysis result."""
    return res.get("cluster_labels", {}).get(int(c)) or PAPER_LABELS.get(int(c), f"unnamed cluster {int(c)}")


def _stability(X, cache, k, n_neighbors, seeds, max_docs, seed, log) -> dict:
    """k-means ARI and UMAP neighbour overlap across seeds (cached per seed)."""
    from sklearn.metrics import adjusted_rand_score

    log(f"k-means stability over {len(seeds)} seeds")
    labs = {s: cache.array(f"kmeans_k{k}_s{s}", lambda s=s: kmeans(X, k, s).labels_)
            for s in seeds}
    ari = [adjusted_rand_score(labs[a], labs[b]) for a, b in itertools.combinations(seeds, 2)]
    out = {"kmeans_ari": {"metric": "adjusted Rand index (pairwise)", "seeds": seeds,
                          "mean": float(np.mean(ari)), "min": float(np.min(ari))}}
    idx = np.arange(len(X))
    tag = ""
    if max_docs and len(X) > max_docs:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), max_docs, replace=False))
        tag = f"_sub{max_docs}"
    log(f"UMAP stability over {len(seeds)} seeds on {len(idx)} docs")
    embs = {s: cache.array(f"umap_s{s}_n{n_neighbors}{tag}",
                           lambda s=s: run_umap(X[idx], n_neighbors, s)) for s in seeds}
    um = umap_stability(X[idx], seeds, embeddings=embs, n_neighbors=n_neighbors)
    um["n_docs"] = int(len(idx))
    out["umap_neighbor_overlap"] = um
    return out


def metrics_json(res: dict, extra: dict | None = None) -> dict:
    """JSON-ready summary of an analysis result."""
    m = res["match"]
    per = res["per_researcher"]
    over60 = per[per > 60]
    out = {
        "n_docs": len(res["doc_ids"]),
        "n_by_group": {str(g): int(n) for g, n in zip(*np.unique(res["groups"], return_counts=True))},
        "year_range": [int(np.nanmin(res["years"])), int(np.nanmax(res["years"]))],
        "elbow_inertia": {str(k): v for k, v in res["inertia"].items()},
        "elbow_knee_max_chord_distance": res["knee"],
        "k": res["k"],
        "cluster_sizes": {str(c): n for c, n in res["sizes"].items()},
        "cluster_labels": {str(c): cluster_label(res, c) for c in res["sizes"]},
        "cluster_label_source": {str(c): res.get("label_source", {}).get(c, "paper")
                                 for c in res["sizes"]},
        "label_threshold": res.get("label_threshold", LABEL_THRESHOLD),
        "cluster_label_ambiguous": {str(c): v for c, v in res.get("label_ambiguous", {}).items()},
        "paper_labels_kept": len(res.get("paper_labels", res["sizes"])),
        "assignment_hash": res.get("assignment_hash"),
        "kmeans_to_paper_mapping": {str(a): b for a, b in m["mapping"].items()},
        "kmeans_to_cluster": {str(int(r)): int(c) for r, c in
                              sorted(set(zip(res["raw_labels"].tolist(), res["labels"].tolist())))},
        "mapping_similarity": {str(a): round(b, 4) for a, b in m["similarity"].items()},
        "mapping_similarity_matrix": m["similarity_matrix"],
        "gini": {str(c): round(g, 4) for c, g in res["gini"].items()},
        "source_share": {str(c): {g: round(v, 4) for g, v in s.items()}
                         for c, s in res["shares"].items()},
        "top_authors": {str(c): v for c, v in res["top_authors"].items()},
        "n_researchers": int(len(per)),
        "researchers_over_60": {res["names"].get(a, a): int(v) for a, v in over60.items()},
        "researchers_per_article": _summary(res["n_authors"], res["groups"]),
        "stability": res["stability"],
        "paper_agreement": paper_agreement(res),
    }
    out["paper_agreement"]["score"] = round(agreement_score(out["paper_agreement"]), 4)
    if extra:
        out.update(extra)
    return out


def _summary(n_authors: np.ndarray, groups: np.ndarray) -> dict:
    """Median / max researchers per article by group."""
    out = {}
    for g in sorted(set(groups.tolist())):
        v = n_authors[groups == g]
        out[g] = {"median": float(np.median(v)), "max": int(v.max()),
                  "share_1_to_4": round(float(np.mean((v >= 1) & (v < 5))), 4),
                  "n_over_60": int((v > 60).sum())}
    return out


def compare_to_paper(res: dict) -> pd.DataFrame:
    """Side-by-side table of the paper's reported numbers and ours."""
    t = PAPER_TARGETS
    n = dict(zip(*np.unique(res["groups"], return_counts=True)))
    rows = [
        ("N AF posts", t["n_af"], int(n.get("AF", 0)), ""),
        ("N arXiv level-0", t["n_arxiv_level0"], int(n.get("arXiv", 0)), ""),
        ("chosen k", t["k"], res["k"], f"max-chord knee of our elbow = {res['knee']}"),
        ("sum of cluster sizes", t["table2_total"], int(sum(res["sizes"].values())),
         "paper Table 2 sums to 3,201 vs 2,845 docs (unexplained in the paper)"),
    ]
    for row in PAPER_TABLE2:
        c, lab = row["cluster"], row["label"]
        if c not in res["sizes"]:
            rows.append((f"cluster {c} ({lab})", f"N {row['n']}", "no cluster matched",
                         unmatched_note(res, c)))
            continue
        rows.append((f"cluster {c} ({lab}) N", row["n"], res["sizes"].get(c), ""))
        rows.append((f"cluster {c} ({lab}) Gini", t["gini_readoff"][lab],
                     round(res["gini"].get(c, float("nan")), 3), "paper value read off Fig 3e"))
        share = res["shares"].get(c, {}).get("arXiv")
        expect = "mostly arXiv" if lab in t["mostly_arxiv"] else "mostly AF"
        rows.append((f"cluster {c} ({lab}) arXiv share", expect,
                     None if share is None else round(share, 3), "Fig 3d"))
        ours = [a for a, _ in res["top_authors"].get(c, [])]
        hit = len({author_key_short(a) for a in ours} & set(row["authors"]))
        rows.append((f"cluster {c} ({lab}) top-5 overlap", 5, hit,
                     "paper top-5 researchers found in our top-5"))
    per = res["per_researcher"]
    over60 = {author_key_short(res["names"].get(a, a)) for a in per[per > 60].index}
    rows.append(("researchers with >60 articles (paper's six found)", 6,
                 len(over60 & set(t["researchers_over_60"])), f"we have {len(over60)} over 60"))
    frame = pd.DataFrame([(m, _fmt(p), _fmt(o), note) for m, p, o, note in rows],
                         columns=["metric", "paper", "ours", "note"])
    return frame


def unmatched_note(res: dict, c: int) -> str:
    """Why paper cluster ``c`` has no counterpart: the similarity of its Hungarian partner
    (below the label threshold) and the cluster(s) that took its slot."""
    m = res.get("match") or {}
    thr = res.get("label_threshold", LABEL_THRESHOLD)
    partner = [r for r, p in m.get("mapping", {}).items() if p == c]
    sim = (f"its one-to-one partner has similarity {m['similarity'][partner[0]]:.2f}, below "
           f"{thr}; " if partner else "")
    new = [f"cluster {k} {cluster_label(res, k)}" for k in sorted(res["sizes"])
           if k >= FIRST_NEW_CLUSTER]
    return sim + ("its slot went to " + ", ".join(new) if new else "no new cluster")


def paper_agreement(res: dict) -> dict:
    """How closely one analysis result matches the paper's Table 2 / Fig 3d / Fig 3e.

    sizes: per-cluster N against 567/988/593/383/670; top-5: paper researchers
    (first initial + surname) found in our top 5 per cluster; Gini: whether
    foundations is highest and value alignment second (the paper's ordering),
    plus Spearman rho against the values read off Fig 3e; shares: arXiv share
    per cluster and whether it is on the paper's side of 0.5 (agent and tool
    alignment mostly arXiv, the other three mostly AF).
    """
    from scipy.stats import spearmanr

    t = PAPER_TARGETS
    sizes, top5, share, side = {}, {}, {}, {}
    for row in PAPER_TABLE2:
        c, lab = row["cluster"], row["label"]
        sizes[c] = {"paper": row["n"], "ours": int(res["sizes"].get(c, 0)),
                    "diff": int(res["sizes"].get(c, 0)) - row["n"]}
        ours = {author_key_short(a) for a, _ in res["top_authors"].get(c, [])}
        top5[c] = sorted(ours & set(row["authors"]))
        if c not in res["sizes"]:
            continue  # no cluster kept this paper label: no share and no Fig 3d side match
        s = float(res["shares"].get(c, {}).get("arXiv", 0.0))
        share[c] = round(s, 4)
        side[c] = bool(s > 0.5) if lab in t["mostly_arxiv"] else bool(s < 0.5)
    g = {c: float(res["gini"].get(c, np.nan)) for c in PAPER_LABELS}
    present = sorted(c for c in g if np.isfinite(g[c]))
    order = sorted(present, key=lambda c: -g[c])
    rho = (spearmanr([t["gini_readoff"][PAPER_LABELS[c]] for c in present],
                     [g[c] for c in present]).statistic if len(present) >= 3 else np.nan)
    abs_err = [abs(v["diff"]) for v in sizes.values()]
    return {
        "sizes": {str(c): v for c, v in sizes.items()},
        "size_mean_abs_error": float(np.mean(abs_err)),
        "size_mean_abs_pct_error": float(np.mean([abs(v["diff"]) / v["paper"] for v in sizes.values()])),
        "top5_overlap": {str(c): v for c, v in top5.items()},
        "top5_overlap_total": int(sum(len(v) for v in top5.values())),
        "gini": {str(c): round(v, 4) for c, v in g.items()},
        "gini_order": [int(c) for c in order],
        "gini_foundations_highest": bool(order) and order[0] == 2,
        "gini_foundations_then_value": order[:2] == [2, 5],
        "gini_spearman_vs_paper": round(float(rho), 4),
        "arxiv_share": {str(c): v for c, v in share.items()},
        "share_side_matches": {str(c): v for c, v in side.items()},
        "share_side_matches_n": int(sum(side.values())),
        "unmatched_paper_clusters": [c for c in PAPER_LABELS if c not in res["sizes"]],
    }


def agreement_score(a: dict) -> float:
    """One number for ranking variants (higher is closer to the paper).

    Equal weights on four [0, 1] parts: top-5 overlap (of 25), Fig 3d sides
    matched (of 5), Gini ordering (foundations first 0.5, then value 0.5), and
    1 - mean absolute percentage error of the cluster sizes (floored at 0).
    """
    gini_part = 0.5 * a["gini_foundations_highest"] + 0.5 * a["gini_foundations_then_value"]
    return float(np.mean([a["top5_overlap_total"] / 25, a["share_side_matches_n"] / 5, gini_part,
                          max(0.0, 1 - a["size_mean_abs_pct_error"])]))


def _fmt(value) -> str:
    """Render ints without decimals, floats to 3 places, None as ''."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}".rstrip("0").rstrip(".")
    return str(value)


def frame_to_markdown(frame: pd.DataFrame) -> str:
    """Minimal GitHub markdown table (no tabulate dependency)."""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- outputs

def assignments_frame(df: pd.DataFrame, res: dict) -> pd.DataFrame:
    """Per-document UMAP coordinates and cluster assignment."""
    out = pd.DataFrame({
        "doc_id": res["doc_ids"],
        "umap_x": res["coords"][:, 0], "umap_y": res["coords"][:, 1],
        "cluster": res["labels"], "raw_cluster": res["raw_labels"],
        "cluster_label": [cluster_label(res, c) for c in res["labels"]],
        "group": res["groups"], "year": res["years"],
    })
    for col in ("source", "corpus", "admission_route", "paper_set", "in_v1"):
        if col in df:
            out[col] = df[col].to_numpy()
    return out


def write_outputs(df: pd.DataFrame, res: dict, out_dir, extra: dict | None = None,
                  comparison: bool = True) -> dict:
    """Write assignments.parquet, metrics.json and comparison.{csv,md}; return metrics."""
    import json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assignments_frame(df, res).to_parquet(out / "assignments.parquet", index=False)
    metrics = metrics_json(res, extra)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default),
                                      encoding="utf-8")
    if not comparison:
        return metrics
    table = compare_to_paper(res)
    table.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(frame_to_markdown(table), encoding="utf-8")
    return metrics


def repo_relative(path) -> str:
    """Repo-relative POSIX path for files inside the repository (absolute POSIX otherwise),
    so written outputs carry no machine-specific prefix."""
    p = Path(path)
    for base, cand in ((ROOT, p), (ROOT.resolve(), p.resolve())):
        try:
            return cand.relative_to(base).as_posix()
        except ValueError:
            continue
    return p.as_posix()


def _json_default(value):
    """numpy scalars/arrays to JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def crosstab_share(values: Sequence, labels: Sequence[int]) -> dict:
    """Per-cluster fraction of each value (e.g. admission_route or corpus)."""
    tab = pd.crosstab(np.asarray(labels), pd.Series(values).fillna("none").astype(str).to_numpy(),
                      normalize="index")
    return {str(int(c)): {str(k): round(float(v), 4) for k, v in row.items() if v > 0}
            for c, row in tab.iterrows()}


def run_pipeline(df: pd.DataFrame, X: np.ndarray, texts: Sequence[str], out_dir, k: int = K_CLUSTERS,
                 n_neighbors: int = UMAP_NEIGHBORS, n_stability_seeds: int = 10,
                 umap_stability_max_docs: int | None = None, year_max: int | None = None,
                 extra: dict | None = None, extra_fn=None, log=print,
                 year_min: int | None = None, fig3_years: tuple[int, int] | None = None,
                 run: str | None = None, names_path=None) -> tuple[dict, dict]:
    """Analysis + every figure + outputs for one analysis set; returns (result, metrics).

    ``extra_fn(result) -> dict`` adds result-dependent entries to metrics.json.
    ``year_min`` / ``year_max`` bound the year axes; ``fig3_years`` = (lo, hi)
    overrides them for Fig 3b/c only (the paper plots 2015-2021 there). ``run`` is the
    key of this run in the cluster names file (armap.naming); cluster_evidence.{json,md}
    is written next to the figures.
    """
    from armap import figures, naming

    out = Path(out_dir)
    seeds = [SEED + i for i in range(n_stability_seeds)] if n_stability_seeds > 1 else []
    res = run_analysis(df, X, out / "cache", k=k, n_neighbors=n_neighbors,
                       stability_seeds=seeds, umap_stability_max_docs=umap_stability_max_docs,
                       log=log)
    naming.apply_names(res, run, names_path or naming.NAMES_PATH)
    naming.write_evidence(df, X, texts, res, out)
    figures.render_analysis(res, texts, out, year_min=year_min, year_max=year_max,
                            fig3_years=fig3_years)
    params = {"k": k, "n_neighbors": n_neighbors, "seed": SEED, "kmeans_n_init": KMEANS_N_INIT,
              "stability_seeds": seeds, "umap_stability_max_docs": umap_stability_max_docs}
    more = extra_fn(res) if extra_fn else {}
    metrics = write_outputs(df, res, out, {"params": params, **(extra or {}), **more})
    return res, metrics
