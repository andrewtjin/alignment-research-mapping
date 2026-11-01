"""Topic spread per year in the paper's representation (768-d SPECTER + k=5 k-means).

Three per-year measures:
  (i)   normalized entropy of the k-means cluster distribution, H / ln(k), and
        the number of clusters holding at least 5% of the year's documents
  (ii)  mean cosine distance of each document to that year's centroid
  (iii) mean pairwise cosine distance on a fixed-size random sample per year
        (the same n every year; repeated draws give a mean and an sd)

Each measure is computed on all documents of a year and within source groups
(AF, other forums = LW + EA Forum, arXiv), and on composition-fixed samples
(the same number of documents from each source group every year), which
separates a change within sources from a shift in the source mix.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

SPREAD_GROUPS = {"AF": "AF", "LW": "LW+EA", "EAF": "LW+EA", "arXiv": "arXiv"}
GROUP_ORDER = ["AF", "LW+EA", "arXiv"]
MIN_GROUP_N = 30  # smallest group-year sample used for per-group / fixed-mix distances
MIN_CLUSTER_SHARE = 0.05  # a cluster "holds" a year when it has at least this share of it


def unit_rows(X: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm (float32)."""
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def normalized_entropy(labels: Sequence[int], k: int) -> float:
    """Shannon entropy of the label distribution divided by ln(k) (1 = uniform over k)."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return float("nan")
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(k))


def clusters_holding(labels: Sequence[int], min_share: float = MIN_CLUSTER_SHARE) -> int:
    """Number of clusters with at least ``min_share`` of the documents."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0
    _, counts = np.unique(labels, return_counts=True)
    return int((counts / counts.sum() >= min_share - 1e-12).sum())


def partition_by_year(labels: Sequence[int], years: Sequence[int], year_range: Sequence[int],
                      k: int, min_share: float = MIN_CLUSTER_SHARE) -> dict[int, dict]:
    """Normalized entropy and clusters holding >= min_share, per year, for one partition."""
    labels, years = np.asarray(labels), np.asarray(years)
    return {int(y): {"entropy": normalized_entropy(labels[years == y], k),
                     "clusters_ge_5pct": clusters_holding(labels[years == y], min_share)}
            for y in year_range}


def entropy_of(p: np.ndarray, k: int) -> float:
    """Normalized entropy of a probability vector."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(k))


def centroid_distance(X: np.ndarray) -> float:
    """Mean cosine distance of rows of X to the (raw-vector) centroid of X."""
    if len(X) == 0:
        return float("nan")
    c = np.asarray(X, dtype=np.float64).mean(axis=0)
    c /= max(np.linalg.norm(c), 1e-12)
    return float(np.mean(1.0 - unit_rows(X).astype(np.float64) @ c))


def pairwise_distance(Xu: np.ndarray) -> float:
    """Mean pairwise cosine distance among unit rows (off-diagonal)."""
    n = len(Xu)
    if n < 2:
        return float("nan")
    S = Xu.astype(np.float64) @ Xu.T.astype(np.float64)
    return float(1.0 - (S.sum() - np.trace(S)) / (n * (n - 1)))


def _draws(rng, idx: np.ndarray, n: int, reps: int) -> list[np.ndarray]:
    return [rng.choice(idx, n, replace=False) for _ in range(reps)]


def per_year(X: np.ndarray, labels: np.ndarray, years: np.ndarray, groups: np.ndarray,
             year_range: Sequence[int], k: int = 5, n_pair: int | None = None,
             n_per_group: int | None = None, reps: int = 50, seed: int = 42) -> dict:
    """All three measures per year: overall, per source group, and composition-fixed.

    ``n_pair`` defaults to the smallest yearly document count in ``year_range``;
    ``n_per_group`` to the smallest yearly count of any source group among counts of at
    least ``MIN_GROUP_N``. Group-years with fewer documents than ``n_per_group`` get NaN
    for the sampled distances (per group and composition-fixed).
    """
    rng = np.random.default_rng(seed)
    Xu = unit_rows(X)
    years = np.asarray(years)
    groups = np.asarray([SPREAD_GROUPS.get(g, g) for g in groups])
    labels = np.asarray(labels)
    yr = list(year_range)
    year_n = {y: int((years == y).sum()) for y in yr}
    grp_n = {(y, g): int(((years == y) & (groups == g)).sum()) for y in yr for g in GROUP_ORDER}
    n_pair = n_pair or min(year_n.values())
    n_per_group = n_per_group or min(v for v in grp_n.values() if v >= MIN_GROUP_N)
    pooled = np.array([np.mean(groups[np.isin(years, yr)] == g) for g in GROUP_ORDER])

    rows = []
    for y in yr:
        m = years == y
        idx = np.flatnonzero(m)
        row = {"year": y, "n": year_n[y],
               "entropy": normalized_entropy(labels[m], k),
               "clusters_ge_5pct": clusters_holding(labels[m]),
               "centroid_distance": centroid_distance(X[m])}
        pw = [pairwise_distance(Xu[d]) for d in _draws(rng, idx, n_pair, reps)]
        row["pairwise_distance"], row["pairwise_distance_sd"] = float(np.mean(pw)), float(np.std(pw))
        row["cluster_shares"] = {str(int(c)): round(float(np.mean(labels[m] == c)), 4)
                                 for c in sorted(set(labels.tolist()))}
        row["group_shares"] = {g: round(grp_n[(y, g)] / max(year_n[y], 1), 4) for g in GROUP_ORDER}
        # per source group
        for g in GROUP_ORDER:
            mg = m & (groups == g)
            ig = np.flatnonzero(mg)
            row[f"{g}:n"] = int(mg.sum())
            row[f"{g}:entropy"] = normalized_entropy(labels[mg], k)
            row[f"{g}:centroid_distance"] = (centroid_distance(X[mg]) if mg.sum() >= MIN_GROUP_N
                                             else float("nan"))
            if len(ig) >= n_per_group:
                pw = [pairwise_distance(Xu[d]) for d in _draws(rng, ig, n_per_group, reps)]
                row[f"{g}:pairwise_distance"] = float(np.mean(pw))
            else:
                row[f"{g}:pairwise_distance"] = float("nan")
        # composition-fixed: the year's per-group cluster distributions mixed with pooled weights,
        # and samples with n_per_group documents from every group
        dist = []
        for g in GROUP_ORDER:
            lg = labels[m & (groups == g)]
            dist.append(np.array([np.mean(lg == c) for c in sorted(set(labels.tolist()))]))
        row["fixedmix:entropy"] = entropy_of(np.sum([w * d for w, d in zip(pooled, dist)], axis=0), k)
        cd, pw = [], []
        full = all(grp_n[(y, g)] >= n_per_group for g in GROUP_ORDER)
        for _ in range(reps if full else 0):
            pick = np.concatenate([rng.choice(np.flatnonzero(m & (groups == g)), n_per_group,
                                              replace=False) for g in GROUP_ORDER])
            cd.append(centroid_distance(X[pick]))
            pw.append(pairwise_distance(Xu[pick]))
        nan = float("nan")
        row["fixedmix:centroid_distance"] = float(np.mean(cd)) if cd else nan
        row["fixedmix:pairwise_distance"] = float(np.mean(pw)) if pw else nan
        row["fixedmix:pairwise_distance_sd"] = float(np.std(pw)) if pw else nan
        rows.append(row)
    return {"rows": rows, "n_pair": int(n_pair), "n_per_group": int(n_per_group), "reps": reps,
            "pooled_group_weights": dict(zip(GROUP_ORDER, np.round(pooled, 4).tolist())),
            "groups": GROUP_ORDER}


def trend(rows: list[dict], key: str, a: Sequence[int], b: Sequence[int]) -> dict:
    """Mean of a measure over years a vs years b, and the change."""
    va = [r[key] for r in rows if r["year"] in a and np.isfinite(r[key])]
    vb = [r[key] for r in rows if r["year"] in b and np.isfinite(r[key])]
    if not va or not vb:
        return {}
    return {"before": round(float(np.mean(va)), 4), "after": round(float(np.mean(vb)), 4),
            "change": round(float(np.mean(vb) - np.mean(va)), 4)}


def spread_figure(result: Mapping, elbows: Mapping[str, Mapping[int, float]],
                  knees: Mapping[str, int], out_base, elbow_k: int | None = None) -> list:
    """Four panels: entropy, centroid distance, pairwise distance (all / per source /
    composition-fixed) and the source mix; plus the split elbow curves. With
    ``elbow_k``, panel (i) adds the entropy of the elbow-k partition (rows'
    ``elbow_k:entropy``)."""
    import matplotlib.pyplot as plt

    from armap import figures as G

    G.set_style()
    rows = result["rows"]
    yrs = [r["year"] for r in rows]
    colors = {"AF": G.AF_PURPLE, "LW+EA": G.GROUP_COLORS["LW"], "arXiv": G.ARXIV_GREEN}
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.6))
    panels = [("entropy", "(i) cluster entropy / ln k"),
              ("centroid_distance", "(ii) mean cos. distance to year centroid"),
              ("pairwise_distance", f"(iii) mean pairwise cos. distance\n(n={result['n_pair']} "
                                    f"per year, groups n={result['n_per_group']})")]
    for ax, (key, title) in zip(axes, panels):
        ax.plot(yrs, [r[key] for r in rows], "-o", color="k", ms=2.5, lw=1.4, label="all")
        for g in result["groups"]:
            ax.plot(yrs, [r[f"{g}:{key}"] for r in rows], "-", color=colors[g], lw=1, label=g)
        ax.plot(yrs, [r[f"fixedmix:{key}"] for r in rows], "--", color="#555555", lw=1,
                label="fixed source mix")
        if key == "entropy" and elbow_k and "elbow_k:entropy" in rows[0]:
            ax.plot(yrs, [r["elbow_k:entropy"] for r in rows], ":", color="k", lw=1.2,
                    label=f"all, k={elbow_k} (elbow) / ln {elbow_k}")
        if key == "pairwise_distance":
            lo = [r[key] - r[f"{key}_sd"] for r in rows]
            hi = [r[key] + r[f"{key}_sd"] for r in rows]
            ax.fill_between(yrs, lo, hi, color="k", alpha=0.12, lw=0)
        ax.set_title(title)
        ax.set_xlabel("year")
        G._year_ticks(ax, min(yrs), max(yrs))
    axes[0].legend(frameon=False, fontsize=5)
    ax = axes[3]
    bottom = np.zeros(len(rows))
    for g in result["groups"]:
        v = np.array([r["group_shares"][g] for r in rows])
        ax.bar(yrs, v, bottom=bottom, color=colors[g], label=g, width=0.8)
        bottom += v
    ax.set_title("source mix of the analysis set")
    ax.set_ylabel("share of documents")
    ax.set_xlabel("year")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    G._year_ticks(ax, min(yrs), max(yrs))
    ax.legend(frameon=False, fontsize=5, ncol=3, loc="upper center")
    ax = axes[4]
    styles = {"<=2022": ("#4C72B0", "-"), ">=2023": ("#DD8452", "-"),
              ">=2023 subsample": ("#DD8452", ":"), "all": ("k", "--")}
    for name, inertia in elbows.items():
        ks = sorted(inertia)
        v = np.array([inertia[k] for k in ks])
        col, ls = styles.get(name, ("grey", "-"))
        ax.plot(ks, v / v[0], ls, color=col, lw=1.1, label=f"{name} (knee k={knees[name]})")
    ax.set_title("k-means elbow, inertia / inertia(k=1)")
    ax.set_xlabel("# clusters k")
    ax.legend(frameon=False, fontsize=5)
    fig.tight_layout()
    return G.save(fig, out_base)
