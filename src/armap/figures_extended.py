"""Panels of the extended run that figures.py cannot draw legibly at this scale.

- Fig 1c: arXiv now includes model reports with >3,000 authors (Gemini 2.5:
  3,435), so linear one-author bins leave the histogram as a sliver at x=0.
  Here the bins are log-spaced on a log x axis.
- Fig 2c: a handful of cs.AI papers from the 1990s stretch a linear colour
  scale so that every post-2015 document is the same yellow. Here the colour
  scale runs from ``year_min`` (earlier documents take the lowest colour).

Plus the extended run's Fig 4f counterpart (``fig4f_recluster``): how the 2022
documents are re-clustered inside the extended run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from armap import figures as G


def fig1c_log(n_authors: Sequence[int], groups: Sequence[str], out_base) -> list[Path]:
    """Researchers per article by source; log-spaced bins on log-log axes."""
    import matplotlib.pyplot as plt

    G.set_style()
    n_authors = np.asarray(n_authors, dtype=int)
    groups = np.asarray(groups)
    top = max(int(n_authors.max()), 2)
    edges = np.unique(np.r_[np.arange(0.5, 10.5, 1.0),
                            np.logspace(np.log10(10.5), np.log10(top + 1), 25)])
    fig, ax = plt.subplots(figsize=G.PANEL)
    for g in G._present(groups):
        ax.hist(n_authors[groups == g], bins=edges, log=True, histtype="step", lw=1.2,
                color=G.GROUP_COLORS.get(g, "k"), label=G.GROUP_NAMES.get(g, g))
    ax.set_xscale("log")
    ax.set_xlabel("# researchers per article")
    ax.set_ylabel("# articles")
    ax.legend(frameon=False)
    return G.save(fig, out_base)


def fig2c_clipped(coords: np.ndarray, dates: Sequence[float], out_base, groups=None,
                  year_min: int = 2015, year_max: int | None = None) -> list[Path]:
    """UMAP coloured by date with the colour scale clipped to [year_min, year_max]."""
    import matplotlib.pyplot as plt

    G.set_style()
    dates = np.asarray(dates, dtype=float)
    hi = year_max + 1 if year_max is not None else float(np.nanmax(dates))
    fig, ax = plt.subplots(figsize=(2.9, 2.6))
    order = np.argsort(dates)
    sc = ax.scatter(coords[order, 0], coords[order, 1], c=np.clip(dates[order], year_min, hi),
                    cmap="plasma", vmin=year_min, vmax=hi, s=G._point_size(len(coords)), lw=0,
                    rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    if groups is not None:
        G._time_arrows(ax, coords, dates, np.asarray(groups))
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_ticks([year_min, (year_min + int(hi)) // 2, int(hi) - 1 if year_max else int(hi)])
    cb.set_ticklabels([f"<={year_min}", str((year_min + int(hi)) // 2),
                       str(year_max if year_max else int(hi))])
    cb.set_label("time")
    return G.save(fig, out_base)


def fig4f_recluster(coords: np.ndarray, base_labels: Sequence[int], ext_labels: Sequence[int],
                    out_base, base_names: dict | None = None, ext_names: dict | None = None,
                    ari: float | None = None, same: float | None = None,
                    n_baseline: int | None = None) -> list[Path]:
    """Fig 4f counterpart: the 2022 documents inside the extended run.

    Left: the extended UMAP with every 2022 document in its 2022 cluster colour and the
    added documents in grey. Right: where each 2022 cluster's documents went in the
    extended k-means (row fractions), titled with the ARI and same-label share.
    ``base_labels`` is -1 for documents not in the 2022 run; ``n_baseline`` (the 2022 run's
    size) adds how many of its documents the extended set does not hold.
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    G.set_style()
    base = np.asarray(base_labels)
    ext = np.asarray(ext_labels)
    shared = base >= 0
    fig, (ax, hm) = plt.subplots(1, 2, figsize=(6.4, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    s = G._point_size(len(coords))
    ax.scatter(coords[~shared, 0], coords[~shared, 1], c="#D0D0D0", s=s, lw=0, rasterized=True)
    ax.scatter(coords[shared, 0], coords[shared, 1], c=[G.cluster_color(c) for c in base[shared]],
               s=max(s, 1.0), lw=0, rasterized=True)
    for c in sorted(set(base[shared].tolist())):
        ax.scatter([], [], color=G.cluster_color(c), s=8, label=G.cluster_title(c, base_names))
    ax.scatter([], [], color="#D0D0D0", s=8, label=f"added after 2022 (n={int((~shared).sum()):,})")
    ax.legend(frameon=False, fontsize=5, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2)
    ax.set_xticks([])
    ax.set_yticks([])
    # keep the map's proportions; the long heatmap tick labels would otherwise flatten it
    ax.set_aspect("equal", adjustable="datalim")
    title = f"2022 documents (n={int(shared.sum()):,}) on the extended map"
    missing = (n_baseline or 0) - int(shared.sum())
    if missing > 0:
        title += (f"\n({missing:,} of the 2022 run's {n_baseline:,} "
                  f"{'is' if missing == 1 else 'are'} not in the extended set)")
    ax.set_title(title, fontsize=6)
    tab = pd.crosstab(base[shared], ext[shared], normalize="index")
    im = hm.imshow(tab.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if v >= 0.005:
                hm.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=5,
                        color="white" if v > 0.5 else "black")
    hm.set_yticks(range(tab.shape[0]))
    hm.set_yticklabels([G.cluster_title(c, base_names) for c in tab.index], fontsize=5)
    hm.set_xticks(range(tab.shape[1]))
    hm.set_xticklabels([G._two_lines(G.cluster_title(c, ext_names)) for c in tab.columns],
                       rotation=45, ha="right", rotation_mode="anchor", fontsize=5)
    hm.set_ylabel("2022 run cluster")
    hm.set_xlabel("extended run cluster")
    parts = [f"ARI {ari:.2f}" if ari is not None else "", f"same label {same:.0%}" if same is not None else ""]
    hm.set_title("re-clustering of the 2022 documents: " + ", ".join(p for p in parts if p), fontsize=6)
    fig.colorbar(im, ax=hm, fraction=0.04, pad=0.02, label="share of the 2022 cluster")
    fig.tight_layout()
    return G.save(fig, out_base)
