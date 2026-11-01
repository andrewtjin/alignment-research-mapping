"""Matplotlib/seaborn reproductions of the paper's figures and Table 2.

Every figure function takes plain arrays, writes ``<out_base>.png`` (dpi 200)
and ``<out_base>.svg``, and returns the list of written paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from armap.faithful import (AMBIGUOUS_SUFFIX, PAPER_LABELS, PAPER_TABLE2, THRESHOLD,  # noqa: E402
                            paper_key_display, paper_style_name)

DPI = 200
AF_PURPLE = "#A27DC6"
ARXIV_GREEN = "#8CCF7E"
LEVEL1_BLUE = "#6D9BD3"
QUANTUM_GREY = "#A6A6A6"
GROUP_COLORS = {"AF": AF_PURPLE, "arXiv": ARXIV_GREEN, "LW": "#E39B4B", "EAF": "#4FA3B8",
                "other": QUANTUM_GREY}
GROUP_NAMES = {"AF": "alignment forum", "arXiv": "arxiv", "LW": "lesswrong",
               "EAF": "EA forum", "other": "other"}
# Cluster colours read off the paper's Fig. 3 (clu. 1 pink ... clu. 5 blue).
CLUSTER_COLORS = {1: "#E8799A", 2: "#EDA27F", 3: "#F1DE57", 4: "#BCA98F", 5: "#6F9CC6"}
EXTRA_COLORS = ["#8C8C8C", "#5E8C61", "#B07AA1", "#9C755F", "#76B7B2"]
# Sup Fig 1: words removed because they were frequent in every cluster.
PAPER_STOPWORDS = ["will", "post", "problem", "example", "one", "SEP", "AI", "agent", "human",
                   "model", "models"]

PANEL = (2.6, 2.2)


def set_style() -> None:
    """Small, despined panels in the paper's style."""
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def save(fig, out_base: Path | str) -> list[Path]:
    """Write PNG (dpi 200) and SVG next to each other and close the figure."""
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = [base.with_suffix(".png"), base.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=DPI, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def cluster_color(c: int) -> str:
    """Paper colour for clusters 1-5, a neutral palette otherwise."""
    return CLUSTER_COLORS.get(int(c), EXTRA_COLORS[int(c) % len(EXTRA_COLORS)])


def cluster_name(c: int) -> str:
    """'clu. 3' style label used in the paper's legends (new clusters are numbered from 6)."""
    return f"clu. {int(c)}"


def cluster_title(c: int, labels: Mapping[int, str] | None = None) -> str:
    """'clu. 3: tool alignment' when a label is known, else 'clu. 3'."""
    label = (labels or {}).get(int(c))
    return f"{cluster_name(c)}: {label}" if label else cluster_name(c)


def _labels(labels: Mapping[int, str] | None, clusters) -> dict[int, str]:
    """Labels for the given clusters: the passed ones, else the paper's (by number)."""
    labels = labels or {}
    return {int(c): labels.get(int(c)) or PAPER_LABELS.get(int(c), "") for c in clusters}


def shown_labels(labels: Mapping | None, clusters, ambiguous: Mapping | None = None) -> dict[int, str]:
    """The cluster labels every per-cluster panel shows: ``_labels`` plus the
    ``(ambiguous)`` marker on the clusters in ``ambiguous`` (int or str keys, as in a result
    or its metrics.json)."""
    labels = {int(c): v for c, v in (labels or {}).items()}
    amb = {int(c) for c in (ambiguous or {})}
    return {c: v + (AMBIGUOUS_SUFFIX if c in amb else "") for c, v in _labels(labels, clusters).items()}


def _year_ticks(ax, lo: int, hi: int) -> None:
    """Integer year ticks spanning lo..hi."""
    step = max(1, int(np.ceil((hi - lo + 1) / 5)))
    ticks = list(range(hi, lo - 1, -step))[::-1]
    ax.set_xticks(ticks)
    ax.set_xlim(lo - 0.5, hi + 0.5)


def _present(groups: Sequence[str]) -> list[str]:
    """Groups in canonical order that occur in the data."""
    order = ["AF", "LW", "EAF", "arXiv", "other"]
    seen = set(groups)
    return [g for g in order if g in seen] + sorted(seen - set(order))


# --------------------------------------------------------------------------- Fig 1

def fig1a_articles_per_year(years: Sequence[int], groups: Sequence[str], out_base,
                            year_min: int | None = None, year_max: int | None = None,
                            title: str | None = None,
                            reference: tuple[Sequence[int], str] | None = None,
                            partial_last: str | None = None) -> list[Path]:
    """Articles published per year on AF (purple) and arXiv (green); also used for Fig 4e.

    ``reference`` = (years, label) adds a dashed green line (Fig 4e: arXiv before filtering).
    ``partial_last`` (e.g. "to Oct") marks the last year as incomplete: dotted last segment,
    open marker and the note under its tick label.
    """
    set_style()
    years = np.asarray(years, dtype=int)
    groups = np.asarray(groups)
    lo = year_min if year_min is not None else int(years.min())
    hi = year_max if year_max is not None else int(years.max())
    span = np.arange(lo, hi + 1)
    fig, ax = plt.subplots(figsize=PANEL)
    cut = len(span) - 1 if partial_last and len(span) > 1 else len(span)

    def line(counts, style, lw, color, label, marker=True):
        mk = dict(marker="o", ms=2.5) if marker else {}
        ax.plot(span[:cut], counts[:cut], style, lw=lw, color=color, label=label, **mk)
        if cut < len(span):
            ax.plot(span[cut - 1:], counts[cut - 1:], ":", lw=lw, color=color)
            if marker:
                ax.plot(span[-1:], counts[-1:], "o", ms=3, mfc="white", color=color)

    for g in _present(groups):
        counts = pd.Series(years[groups == g]).value_counts().reindex(span, fill_value=0)
        line(counts.values, "-", 1.2, GROUP_COLORS.get(g, "k"), GROUP_NAMES.get(g, g))
    if reference is not None:
        ref = pd.Series(np.asarray(reference[0], dtype=int)).value_counts().reindex(span, fill_value=0)
        line(ref.values, "--", 1.0, ARXIV_GREEN, reference[1], marker=False)
    _year_ticks(ax, lo, hi)
    if cut < len(span):
        ticks = list(ax.get_xticks())
        ax.set_xticks(ticks, [f"{int(t)}\n({partial_last})" if int(t) == hi else str(int(t))
                              for t in ticks])
    ax.set_xlabel("time (years)")
    ax.set_ylabel("# articles")
    ax.legend(frameon=False)
    if title:
        ax.set_title(title)
    return save(fig, out_base)


def fig1b_articles_per_researcher(counts: pd.Series, out_base, names: Mapping[str, str] | None = None,
                                  threshold: int = 60) -> list[Path]:
    """Histogram of articles per researcher (log y) with the >threshold names inset."""
    set_style()
    fig, ax = plt.subplots(figsize=PANEL)
    vals = np.asarray(counts.values, dtype=int)
    step = max(1, int(np.ceil(vals.max() / 60)))
    bins = np.arange(0.5, max(vals.max(), 2) + step + 0.5, step)  # last edge past the maximum
    ax.hist(vals, bins=bins, color="#7F7F7F", log=True)
    ax.set_xlabel("# articles per researcher")
    ax.set_ylabel("# researchers")
    top = counts[counts > threshold]
    if len(top):
        lines = [f"{paper_style_name((names or {}).get(k, k))} ({v})"
                 for k, v in top.head(12).items()]
        if len(top) > 12:
            lines.append(f"+{len(top) - 12} more > {threshold}")
        ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top",
                fontsize=5)
    return save(fig, out_base)


def fig1c_researchers_per_article(n_authors: Sequence[int], groups: Sequence[str], out_base
                                  ) -> list[Path]:
    """Histogram of researchers per article by source (log y)."""
    set_style()
    n_authors = np.asarray(n_authors, dtype=int)
    groups = np.asarray(groups)
    fig, ax = plt.subplots(figsize=PANEL)
    bins = np.arange(-0.5, max(n_authors.max(), 1) + 1.5, 1)
    for g in _present(groups):
        ax.hist(n_authors[groups == g], bins=bins, log=True, histtype="stepfilled", alpha=0.6,
                color=GROUP_COLORS.get(g, "k"), label=GROUP_NAMES.get(g, g))
    ax.set_xlabel("# researchers per article")
    ax.set_ylabel("# articles")
    ax.legend(frameon=False)
    return save(fig, out_base)


# --------------------------------------------------------------------------- Fig 2 / 3a

def _scatter(ax, coords, colors, s=2.0):
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=s, lw=0, alpha=0.8, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")


def _point_size(n: int) -> float:
    return float(np.clip(6000 / max(n, 1), 0.3, 4.0))


def fig2b_umap_source(coords: np.ndarray, groups: Sequence[str], out_base) -> list[Path]:
    """UMAP coloured by source (AF purple, arXiv green)."""
    set_style()
    groups = np.asarray(groups)
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    order = np.argsort([g == "arXiv" for g in groups], kind="stable")
    _scatter(ax, coords[order], [GROUP_COLORS.get(g, "k") for g in groups[order]],
             _point_size(len(coords)))
    for g in _present(groups):
        ax.scatter([], [], color=GROUP_COLORS.get(g, "k"), s=8, label=GROUP_NAMES.get(g, g))
    if len(_present(groups)) > 2:
        # a dense multi-source map has no empty corner: legend above the axes
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                  markerscale=1.5)
    else:
        ax.legend(frameon=False, loc="best", markerscale=1.5)
    return save(fig, out_base)


# Time arrows shorter than this share of the map's diagonal draw as bare arrowheads; skipped.
MIN_ARROW_FRAC = 0.03


def _time_arrows(ax, coords, dates, groups):
    """Arrow per source from the oldest-third centroid to the newest-third centroid
    (sources whose centroid moves less than MIN_ARROW_FRAC of the map get no arrow)."""
    diag = float(np.linalg.norm(np.ptp(coords, axis=0)))
    for g in _present(groups):
        m = groups == g
        if m.sum() < 9:
            continue
        d = dates[m]
        lo, hi = np.quantile(d, [1 / 3, 2 / 3])
        a = coords[m][d <= lo].mean(axis=0)
        b = coords[m][d >= hi].mean(axis=0)
        if np.linalg.norm(b - a) < MIN_ARROW_FRAC * diag:
            continue
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.2, color="k"))


def fig2c_umap_time(coords: np.ndarray, dates: Sequence[float], out_base,
                    groups: Sequence[str] | None = None) -> list[Path]:
    """UMAP coloured by publication date (decimal years) with temporal-direction arrows."""
    set_style()
    dates = np.asarray(dates, dtype=float)
    fig, ax = plt.subplots(figsize=(2.9, 2.6))
    order = np.argsort(dates)
    sc = ax.scatter(coords[order, 0], coords[order, 1], c=dates[order], cmap="plasma",
                    s=_point_size(len(coords)), lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    if groups is not None:
        _time_arrows(ax, coords, dates, np.asarray(groups))
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    lo, hi = int(np.ceil(np.nanmin(dates))), int(np.floor(np.nanmax(dates)))
    cb.set_ticks(sorted({lo, hi}))
    cb.set_label("time")
    return save(fig, out_base)


INSET_W, INSET_H, INSET_PAD = 0.3, 0.28, 0.03


def _inset_slot(ax, coords: np.ndarray | None) -> list[float]:
    """Axes-fraction rectangle for the elbow inset, in the lower-right corner as in the paper.

    The y range is always extended downward so that the inset sits in an empty band below
    every point. Checking corners for a gap instead lets a layout that fills the axis place
    the inset flush against the points (variant no_newsletter), so every run gets the band.
    """
    w, h, p = INSET_W, INSET_H, INSET_PAD
    slot = [1 - w - 0.02, 0.06, w, h]
    if coords is None or len(coords) == 0:
        return slot
    y0, y1 = ax.get_ylim()
    # points occupy [0, 1] of the old range; put them above the inset band
    band = h + 0.06 + p
    span = (y1 - y0) / (1 - band)
    ax.set_ylim(y1 - span, y1)
    return slot


def _elbow_inset(ax, inertia: Mapping[int, float], k: int, coords: np.ndarray | None = None):
    ins = ax.inset_axes(_inset_slot(ax, coords))
    ks = sorted(inertia)
    ins.plot(ks, [inertia[x] for x in ks], "-", color="k", lw=0.8)
    if k in inertia:
        ins.annotate("", xy=(k, inertia[k]), xytext=(k + 4, inertia[k] + 0.25 * (
            max(inertia.values()) - min(inertia.values()))),
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color="r"))
    ins.set_xticks([0, max(ks)])
    ins.set_yticks([])
    ins.set_xlabel("# comp.", fontsize=5, labelpad=0)
    ins.tick_params(labelsize=5, length=1.5)


def _two_lines(text: str) -> str:
    """Break a label at the space nearest its middle (one-word labels stay as they are)."""
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return text
    i = min(spaces, key=lambda j: abs(j - len(text) / 2))
    return text[:i] + "\n" + text[i + 1:]


def _separate_labels(fig, ax, texts, max_iter: int = 50) -> None:
    """Shift cluster labels vertically until their boxes no longer overlap (labels sit at
    cluster medians, which can be close when there are more than five clusters)."""
    if len(texts) < 2:
        return
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for _ in range(max_iter):
        moved = False
        boxes = [t.get_window_extent(renderer).expanded(1.05, 1.15) for t in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = boxes[i], boxes[j]
                if not a.overlaps(b):
                    continue
                # push the pair apart along y by half the overlap each
                up, down = (i, j) if a.y0 + a.y1 >= b.y0 + b.y1 else (j, i)
                dy = (min(a.y1, b.y1) - max(a.y0, b.y0)) / 2 + 1
                for idx, sign in ((up, 1), (down, -1)):
                    x, y = ax.transData.transform(texts[idx].get_position())
                    texts[idx].set_position(to_data.transform((x, y + sign * dy)))
                boxes = [t.get_window_extent(renderer).expanded(1.05, 1.15) for t in texts]
                moved = True
        if not moved:
            return


def fig2d_umap_clusters(coords: np.ndarray, labels: Sequence[int], out_base,
                        inertia: Mapping[int, float] | None = None, k: int = 5,
                        annotate: Mapping[int, str] | None = None) -> list[Path]:
    """UMAP coloured by k-means cluster with the elbow inset (also Fig 3a when annotated)."""
    set_style()
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    _scatter(ax, coords, [cluster_color(c) for c in labels], _point_size(len(coords)))
    texts = []
    for c in sorted(set(labels.tolist())):
        ax.scatter([], [], color=cluster_color(c), s=8, label=cluster_name(c))
        if annotate and c in annotate:
            cx, cy = np.median(coords[labels == c], axis=0)
            texts.append(ax.text(cx, cy, '"' + _two_lines(annotate[c]) + '"', fontsize=5.5,
                                 ha="center", va="center", style="italic", linespacing=0.9,
                                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                                           alpha=0.6)))
    _separate_labels(fig, ax, texts)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.15),
              columnspacing=0.8, handletextpad=0.2)
    if inertia:
        _elbow_inset(ax, inertia, k, np.asarray(coords))
    return save(fig, out_base)


def fig_elbow(inertia: Mapping[int, float], k: int, out_base) -> list[Path]:
    """Stand-alone elbow plot (inertia vs k)."""
    set_style()
    ks = sorted(inertia)
    fig, ax = plt.subplots(figsize=PANEL)
    ax.plot(ks, [inertia[x] for x in ks], "-o", ms=2.5, color="k", lw=1)
    if k in inertia:
        ax.plot([k], [inertia[k]], "o", color="r", ms=4)
    ax.set_xlabel("# clusters k")
    ax.set_ylabel("sum of squared residuals")
    return save(fig, out_base)


# --------------------------------------------------------------------------- Table 2

def table2(top_authors: Mapping[int, Sequence[tuple[str, int]]], sizes: Mapping[int, int],
           out_base, labels: Mapping[int, str] | None = None,
           ambiguous: Mapping[int, str] | None = None) -> list[Path]:
    """Table 2 (top researchers per cluster) as CSV and markdown, ours next to the paper's.

    Paper columns are filled only for clusters that carry a paper label. ``ambiguous`` maps
    clusters whose paper label is weakly supported to the reason (faithful.label_ambiguity);
    they are marked in both files and the reasons are listed under the markdown table."""
    ambiguous = dict(ambiguous or {})
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    labels = _labels(labels, sizes)
    paper = {r["cluster"]: r for r in PAPER_TABLE2 if labels.get(r["cluster"]) == r["label"]}
    rows = []
    for c in sorted(sizes):
        p = paper.get(c)
        ours = list(top_authors.get(c, []))
        p_auth = list(p["authors"].items()) if p else []
        for rank in range(max(len(ours), len(p_auth), 1)):
            rows.append({
                "cluster": c, "label": labels[c],
                "n": int(sizes[c]), "paper_n": p["n"] if p else None, "rank": rank + 1,
                "researcher": paper_style_name(ours[rank][0]) if rank < len(ours) else "",
                "articles": ours[rank][1] if rank < len(ours) else None,
                "paper_researcher": paper_key_display(p_auth[rank][0]) if rank < len(p_auth) else "",
                "paper_articles": p_auth[rank][1] if rank < len(p_auth) else None,
                "label_ambiguous": ambiguous.get(c, ""),
            })
    frame = pd.DataFrame(rows)
    csv = base.with_suffix(".csv")
    frame.to_csv(csv, index=False)
    md = base.with_suffix(".md")
    shown = {c: v + (AMBIGUOUS_SUFFIX if c in ambiguous else "") for c, v in labels.items()}
    text = _table2_markdown(top_authors, sizes, paper, shown)
    if ambiguous:
        text += "\n" + "\n".join(f"- cluster {c}, {labels[c]}{AMBIGUOUS_SUFFIX}: the paper's "
                                 f"label is kept by the matching rule, but {why}."
                                 for c, why in sorted(ambiguous.items())) + "\n"
    md.write_text(text, encoding="utf-8")
    return [csv, md]


def _table2_markdown(top_authors, sizes, paper, labels) -> str:
    """Paper-layout markdown: one column per cluster, five researcher rows."""
    cs = sorted(sizes)
    head = [f"cluster {c}: N = {sizes[c]} ({labels[c]}; paper N = "
            f"{paper[c]['n'] if c in paper else '-'})" for c in cs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(cs)]
    depth = max((len(top_authors.get(c, [])) for c in cs), default=0)
    for r in range(depth):
        cells = []
        for c in cs:
            ours = top_authors.get(c, [])
            cells.append(f"{paper_style_name(ours[r][0])} ({ours[r][1]})" if r < len(ours) else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Fig 3

def _cluster_year_table(years, labels, lo, hi) -> pd.DataFrame:
    tab = pd.crosstab(np.asarray(years, dtype=int), np.asarray(labels))
    return tab.reindex(range(lo, hi + 1), fill_value=0)


def fig3b_cluster_counts(years: Sequence[int], labels: Sequence[int], out_base,
                         year_min: int | None = None, year_max: int | None = None,
                         cumulative: bool = True, names: Mapping[int, str] | None = None
                         ) -> list[Path]:
    """Stacked articles by cluster over time (cumulative, matching the paper panel's scale)."""
    set_style()
    years = np.asarray(years, dtype=int)
    lo = year_min if year_min is not None else int(years.min())
    hi = year_max if year_max is not None else int(years.max())
    full = _cluster_year_table(years, labels, min(lo, int(years.min())), hi)
    tab = (full.cumsum() if cumulative else full).loc[lo:hi]
    fig, ax = plt.subplots(figsize=PANEL)
    order = sorted(tab.columns, reverse=True)
    ax.stackplot(tab.index, *[tab[c].values for c in order], step="mid",
                 colors=[cluster_color(c) for c in order],
                 labels=[cluster_title(c, names) for c in order], lw=0.3, edgecolor="k")
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labs[::-1], frameon=False, loc="upper left",
              fontsize=5 if names else 6)
    _year_ticks(ax, lo, hi)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("count (cumulative)" if cumulative else "count")
    return save(fig, out_base)


def fig3c_cluster_fraction(years: Sequence[int], labels: Sequence[int], out_base,
                           year_min: int | None = None, year_max: int | None = None,
                           names: Mapping[int, str] | None = None) -> list[Path]:
    """Fraction of each year's articles by cluster."""
    set_style()
    years = np.asarray(years, dtype=int)
    lo = year_min if year_min is not None else int(years.min())
    hi = year_max if year_max is not None else int(years.max())
    tab = _cluster_year_table(years, labels, lo, hi)
    frac = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=PANEL)
    order = sorted(frac.columns, reverse=True)
    ax.stackplot(frac.index, *[frac[c].values for c in order], step="mid",
                 colors=[cluster_color(c) for c in order], lw=0.3, edgecolor="k",
                 labels=[cluster_title(c, names) for c in order])
    if names:
        handles, labs = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labs[::-1], frameon=False, loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), fontsize=5)
    _year_ticks(ax, lo, hi)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time (years)")
    ax.set_ylabel("fraction")
    return save(fig, out_base)


def _bar_width(n: int) -> float:
    return max(1.6, 0.32 * n)


def _tick_names(cs, names) -> list[str]:
    return [f"{c}: {names[c]}" if names and names.get(c) else cluster_name(c) for c in cs]


def fig3d_source_share(shares: Mapping[int, Mapping[str, float]], out_base,
                       names: Mapping[int, str] | None = None) -> list[Path]:
    """Stacked fraction of AF / arXiv (and other sources) per cluster."""
    set_style()
    cs = sorted(shares)
    groups = _present([g for c in cs for g in shares[c]])
    fig, ax = plt.subplots(figsize=(_bar_width(len(cs)), 2.2))
    bottom = np.zeros(len(cs))
    x = np.arange(len(cs))
    for g in groups:
        vals = np.array([shares[c].get(g, 0.0) for c in cs])
        ax.bar(x, vals, bottom=bottom, color=GROUP_COLORS.get(g, "k"), width=0.8,
               label=GROUP_NAMES.get(g, g))
        bottom += vals
    for xi, c in zip(x, cs):
        ax.add_patch(plt.Rectangle((xi - 0.4, -0.07), 0.8, 0.04, color=cluster_color(c),
                                   clip_on=False, transform=ax.transData))
    ax.set_xticks(x)
    ax.set_xticklabels(_tick_names(cs, names), rotation=60, ha="right")
    ax.tick_params(axis="x", pad=9, length=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    return save(fig, out_base)


def fig3e_gini(ginis: Mapping[int, float], out_base,
               names: Mapping[int, str] | None = None) -> list[Path]:
    """Gini coefficient of articles per researcher per cluster."""
    set_style()
    cs = sorted(ginis)
    fig, ax = plt.subplots(figsize=(_bar_width(len(cs)), 2.2))
    ax.bar(np.arange(len(cs)), [ginis[c] for c in cs], color=[cluster_color(c) for c in cs],
           width=0.8)
    ax.set_xticks(np.arange(len(cs)))
    ax.set_xticklabels(_tick_names(cs, names), rotation=60, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("GINI coefficient")
    return save(fig, out_base)


# --------------------------------------------------------------------------- Fig 4

SCORE_COLORS = {"level-0": ARXIV_GREEN, "level-1": LEVEL1_BLUE, "quantum": QUANTUM_GREY,
                "cs.AI": QUANTUM_GREY, "AF": AF_PURPLE}


def _score_hist(ax, scores: Mapping[str, np.ndarray], bins: int = 20):
    edges = np.linspace(0, 1, bins + 1)
    for name, s in scores.items():
        s = np.asarray(s)
        if s.size == 0:
            continue
        w = np.full(s.size, 1.0 / s.size)
        if name == "quantum" and "cs.AI" in scores:
            # both are grey in the paper; with cs.AI shown, quantum is drawn as a dashed outline
            ax.hist(s, bins=edges, weights=w, histtype="step", lw=1, ls="--", color="#555555",
                    label=f"{name} (n={s.size})")
            continue
        ax.hist(s, bins=edges, weights=w, histtype="stepfilled", alpha=0.55, lw=1,
                color=SCORE_COLORS.get(name, "k"), edgecolor=SCORE_COLORS.get(name, "k"),
                label=f"{name} (n={s.size})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("classifier score")
    ax.set_ylabel("fraction of articles")


def fig4b_scores(scores: Mapping[str, np.ndarray], out_base, roc: tuple | None = None,
                 auc: float | None = None) -> list[Path]:
    """Score distributions for level-0, level-1 and quantum, with the ROC inset."""
    set_style()
    fig, ax = plt.subplots(figsize=PANEL)
    _score_hist(ax, scores)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    if roc is not None:
        ins = ax.inset_axes([0.4, 0.55, 0.25, 0.32])
        ins.plot(roc[0], roc[1], color="k", lw=0.8)
        ins.plot([0, 1], [0, 1], ":", color="grey", lw=0.6)
        ins.set_xticks([0, 1])
        ins.set_yticks([0, 1])
        ins.tick_params(labelsize=5, length=1.5)
        ins.set_xlabel("FPR", fontsize=5, labelpad=0)
        ins.set_ylabel("TPR", fontsize=5, labelpad=0)
        if auc is not None:
            ins.set_title(f"AUC = {auc:.2f}", fontsize=5, pad=1)
    return save(fig, out_base)


def fig4d_filter_scores(scores: Mapping[str, np.ndarray], out_base,
                        threshold: float = THRESHOLD) -> list[Path]:
    """Score distributions for cs.AI (grey) and AF (purple) with the 0.75 cutoff."""
    set_style()
    fig, ax = plt.subplots(figsize=PANEL)
    _score_hist(ax, scores)
    ax.axvline(threshold, ls="--", color="k", lw=0.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return save(fig, out_base)


def fig4f_filtered_umap(coords: np.ndarray, labels: Sequence[int], out_base,
                        orig_coords: np.ndarray | None = None,
                        orig_labels: Sequence[int] | None = None) -> list[Path]:
    """UMAP of original + filtered arXiv articles (grey, label -1) with the original as inset."""
    set_style()
    labels = np.asarray(labels)
    with_orig = orig_coords is not None and orig_labels is not None
    if with_orig:
        fig, (left, ax) = plt.subplots(1, 2, figsize=(3.6, 2.6),
                                       gridspec_kw={"width_ratios": [1, 2.4]})
    else:
        fig, ax = plt.subplots(figsize=(2.6, 2.6))
    new = labels < 0
    s = _point_size(len(coords))
    ax.scatter(coords[new, 0], coords[new, 1], c="#BDBDBD", s=s, lw=0, rasterized=True,
               label="filtered arXiv")
    ax.scatter(coords[~new, 0], coords[~new, 1], c=[cluster_color(c) for c in labels[~new]],
               s=s, lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(frameon=False, loc="lower right", markerscale=4)
    if with_orig:
        ol = np.asarray(orig_labels)
        left.scatter(orig_coords[:, 0], orig_coords[:, 1], c=[cluster_color(c) for c in ol],
                     s=0.3, lw=0, rasterized=True)
        left.set_xticks([])
        left.set_yticks([])
        for side in ("left", "bottom", "top", "right"):
            left.spines[side].set_visible(True)
            left.spines[side].set_linewidth(0.5)
            left.spines[side].set_color("#999999")
        left.set_title("original (Fig 2d)", fontsize=6, pad=2)
        left.set_box_aspect(1)
        left.set_anchor("N")
    return save(fig, out_base)


# --------------------------------------------------------------------------- Sup Fig 1

def stopwords() -> set[str]:
    """wordcloud's default stopwords plus the paper's removed words."""
    from wordcloud import STOPWORDS

    return set(STOPWORDS) | {w.lower() for w in PAPER_STOPWORDS} | set(PAPER_STOPWORDS)


def supfig1_wordclouds(texts: Sequence[str], labels: Sequence[int], out_base,
                       max_words: int = 100, names: Mapping[int, str] | None = None) -> list[Path]:
    """Word cloud of each cluster's SPECTER inputs (paper stopwords removed), one grid figure."""
    from matplotlib.colors import to_rgb
    from wordcloud import WordCloud

    set_style()
    labels = np.asarray(labels)
    cs = sorted(set(labels.tolist()))
    names = _labels(names, cs)
    fig, axes = plt.subplots(1, len(cs), figsize=(2.2 * len(cs), 1.9), squeeze=False)
    for ax, c in zip(axes[0], cs):
        body = " ".join(t for t, l in zip(texts, labels) if l == c)
        rgb = tuple(int(255 * v * 0.75) for v in to_rgb(cluster_color(c)))
        wc = WordCloud(width=600, height=500, background_color="white", stopwords=stopwords(),
                       max_words=max_words, random_state=42, min_word_length=2,
                       color_func=lambda *a, rgb=rgb, **k: "rgb(%d,%d,%d)" % rgb)
        try:
            ax.imshow(wc.generate(body), interpolation="bilinear")
        except ValueError:  # no words left after stopword removal
            pass
        ax.set_axis_off()
        title = cluster_title(c, names)
        # a title wider than its panel would run into the next one
        ax.set_title(_two_lines(title) if len(title) > 32 else title, fontsize=7)
    return save(fig, out_base)


# --------------------------------------------------------------------------- all panels

def render_analysis(res: dict, texts: Sequence[str], out_dir, year_min: int | None = None,
                    year_max: int | None = None, fig3_years: tuple[int, int] | None = None,
                    partial_last: str | None = None) -> list[Path]:
    """Write every analysis panel (Fig 1a-c, 2b-d, 3a-e, Table 2, Sup Fig 1) for one result."""
    out = Path(out_dir)
    years = np.asarray(res["years"], dtype=int)
    lo = year_min if year_min is not None else int(years.min())
    hi = year_max if year_max is not None else int(years.max())
    labels, groups, coords = res["labels"], res["groups"], res["coords"]
    paths = []
    paths += fig1a_articles_per_year(years, groups, out / "fig1a_articles_per_year", lo, hi,
                                     partial_last=partial_last)
    paths += fig1b_articles_per_researcher(res["per_researcher"], out / "fig1b_articles_per_researcher",
                                           res["names"])
    paths += fig1c_researchers_per_article(res["n_authors"], groups,
                                           out / "fig1c_researchers_per_article")
    paths += fig2b_umap_source(coords, groups, out / "fig2b_umap_source")
    paths += fig2c_umap_time(coords, res["dec_years"], out / "fig2c_umap_time", groups)
    paths += fig2d_umap_clusters(coords, labels, out / "fig2d_umap_clusters", res["inertia"],
                                 res["k"])
    paths += fig_elbow(res["inertia"], res["k"], out / "fig2d_elbow")
    paths += render_cluster_panels(res, texts, out, lo, hi, fig3_years)
    return paths


def render_cluster_panels(res: dict, texts: Sequence[str], out_dir, year_min: int, year_max: int,
                          fig3_years: tuple[int, int] | None = None) -> list[Path]:
    """The per-cluster panels (Fig 3a-e, Table 2, Sup Fig 1) with the result's cluster labels."""
    out = Path(out_dir)
    years = np.asarray(res["years"], dtype=int)
    labels, coords = res["labels"], res["coords"]
    plain = _labels(res.get("cluster_labels"), res["sizes"])
    amb = res.get("label_ambiguous", {})
    names = shown_labels(plain, res["sizes"], amb)
    paths = fig2d_umap_clusters(coords, labels, out / "fig3a_umap_labeled", annotate=names)
    paths += table2(res["top_authors"], res["sizes"], out / "table2", plain, amb)
    lo3, hi3 = fig3_years if fig3_years else (year_min, year_max)
    paths += fig3b_cluster_counts(years, labels, out / "fig3b_cluster_counts", lo3, hi3,
                                  names=names)
    paths += fig3c_cluster_fraction(years, labels, out / "fig3c_cluster_fraction", lo3, hi3,
                                    names=names)
    paths += fig3d_source_share(res["shares"], out / "fig3d_source_share", names)
    paths += fig3e_gini(res["gini"], out / "fig3e_gini", names)
    paths += supfig1_wordclouds(texts, labels, out / "supfig1_wordclouds", names=names)
    return paths
