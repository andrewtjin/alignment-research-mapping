"""The paper's analysis on the 2022 v1 data (PAPER_SPEC section 2).

Main set: every v1 Alignment Forum post that is not an event (2,127), the v1
arXiv level-0 papers (confidence_score == 1.0, 602) and the v1 classifier-added
arXiv papers later reviewed as alignment_text == "pos" (356). Sensitivity
variants: (a) AF posts dated <= 2022-03-21 (the earlier date rule);
(b) the main set without Alignment Newsletter digest posts; and, for reference,
(v0) the earlier headline set (AF <= 2022-03-21 + level-0 only).

Writes figures (Fig 1a-c, 2b-d, 3a-e, Sup Fig 1), Table 2, the interactive map
(Sup Fig 2), assignments.parquet, metrics.json, cluster_evidence.{json,md} and
comparison tables to outputs/faithful_2022/; variants go to
outputs/faithful_2022/variants/<name>/, with the agreement of every set with the
paper in variants_agreement.{md,csv,json}. The quantum row of table1_counts.csv
(written by 01_load_v1.py) is filled from the re-collected quantum baseline.
Clusters keep the paper's labels when their top-author match reaches
faithful.LABEL_THRESHOLD (armap.naming); the run reports any that do not.
UMAP layouts and k-means fits are cached under <out>/cache, so a rerun after an
interruption resumes and an unchanged rerun is fast.

Usage:
    python scripts/20_faithful_2022.py [--v1 data/interim/v1_docs.parquet]
        [--out outputs/faithful_2022] [--stability-seeds 10] [--fp16] [--no-embed]
        [--only main|variants|comparison]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from armap import faithful as F
from armap.embed import embed_frame, input_strings

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = pd.Timestamp("2022-03-21 23:59:59", tz="UTC")
# Alignment Newsletter digests on AF: "Alignment Newsletter #N", "The Alignment
# Newsletter #N: ...", "[AN #N]: ..." (173 posts in v1, all by Rohin Shah).
NEWSLETTER = re.compile(r"\[AN ?#|Alignment Newsletter|^AN #", re.IGNORECASE)
FIG3_YEARS = (2015, 2021)
VARIANTS = {
    "main": "AF all dates non-event + level-0 (score 1.0) + classifier-added pos",
    "af_le_2022_03_21": "(a) AF <= 2022-03-21 non-event + level-0 + classifier-added pos",
    "no_newsletter": "(b) main set minus Alignment Newsletter digest posts",
    "v0_af2022_level0": "reference: AF <= 2022-03-21 + level-0 only (earlier headline set)",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1", type=Path, default=ROOT / "data" / "interim" / "v1_docs.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "faithful_2022")
    ap.add_argument("--classifier", type=Path,
                    default=ROOT / "outputs" / "faithful_2022" / "classifier" / "metrics.json",
                    help="metrics.json of 30_classifier.py, read for comparison.md")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "data" / "interim" / "embeddings")
    ap.add_argument("--quantum", type=Path,
                    default=ROOT / "data" / "interim" / "quantum_baseline_2022.parquet")
    ap.add_argument("--fp16", action="store_true", help="use the fp16 embedding cache")
    ap.add_argument("--k", type=int, default=F.K_CLUSTERS)
    ap.add_argument("--n-neighbors", type=int, default=F.UMAP_NEIGHBORS)
    ap.add_argument("--stability-seeds", type=int, default=10, help="seeds 42.. ; <=1 skips")
    ap.add_argument("--umap-stability-max-docs", type=int, default=None)
    ap.add_argument("--no-embed", action="store_true", help="fail instead of embedding misses")
    ap.add_argument("--only", choices=["main", "variants", "comparison"], default=None,
                    help="run one stage (default: all)")
    return ap.parse_args()


# --------------------------------------------------------------------------- sets

def build_sets(v1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The main analysis set and the sensitivity variants, each with admission_route."""
    dates = pd.to_datetime(v1["date_published"], utc=True)
    parts = F.v1_main_parts(v1)
    af, level0, cls = parts["af"], parts["level0"], parts["cls"]
    af_snap = af[dates.loc[af.index] <= SNAPSHOT]
    digest = af["title"].fillna("").str.contains(NEWSLETTER)
    frames = {
        "main": [af, level0, cls],
        "af_le_2022_03_21": [af_snap, level0, cls],
        "no_newsletter": [af[~digest], level0, cls],
        "v0_af2022_level0": [af_snap, level0],
    }
    out = {}
    for name, parts in frames.items():
        df = pd.concat(parts).drop_duplicates("doc_id")
        out[name] = df.sort_values("doc_id").reset_index(drop=True)
    return out


def run_key(name: str) -> str:
    """Key of a set in config/cluster_names.json."""
    return "faithful_2022" if name == "main" else f"faithful_2022_{name}"


def route_counts(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in df["admission_route"].value_counts().items()}


# --------------------------------------------------------------------------- runs

def run_set(name: str, df: pd.DataFrame, out: Path, args, seeds: int) -> dict:
    """Full analysis + figures + metrics for one set; returns metrics."""
    print(f"[{name}] {len(df)} docs {route_counts(df)}")
    X = embed_frame(df, args.cache_root, args.fp16, embed_missing=not args.no_embed)
    texts = input_strings(df)
    res, metrics = F.run_pipeline(
        df, X, texts, out, k=args.k, n_neighbors=args.n_neighbors, n_stability_seeds=seeds,
        umap_stability_max_docs=args.umap_stability_max_docs, fig3_years=FIG3_YEARS,
        run=run_key(name),
        extra={"input": F.repo_relative(args.v1), "set": name, "set_rule": VARIANTS[name],
               "admission_route_counts": route_counts(df),
               "embedding_precision": "fp16" if args.fp16 else "fp32",
               "fig3_years": list(FIG3_YEARS)},
        extra_fn=lambda r: {"cluster_route_share": F.crosstab_share(df["admission_route"],
                                                                     r["labels"]),
                            "mapping_alternative_top5_names": alt_mapping(df, r)})
    if name == "main":
        interactive_map(df, res, out)
    lost = {c: s for c, s in metrics["cluster_label_source"].items() if s != "paper"}
    if lost:
        print(f"[{name}] WARNING: {len(lost)} cluster(s) fall below the label threshold "
              f"{metrics['label_threshold']} and lose the paper's label: {sorted(lost)} "
              f"(similarities {metrics['mapping_similarity']}); see cluster_evidence.md")
    a = metrics["paper_agreement"]
    print(f"[{name}] sizes {metrics['cluster_sizes']} agreement score {a['score']}")
    return metrics


def alt_mapping(df: pd.DataFrame, res: dict) -> dict:
    """The cluster->label mapping by top-5 name overlap, and what it would change."""
    alt = F.match_by_top5_names(list(df["authors"]), res["raw_labels"])
    alt["same_as_headline"] = alt["mapping"] == res["match"]["mapping"]
    sizes = pd.Series(F.relabel(res["raw_labels"], alt["mapping"])).value_counts()
    alt["cluster_sizes"] = {str(int(c)): int(n) for c, n in sorted(sizes.items())}
    alt["mapping"] = {str(k): v for k, v in alt["mapping"].items()}
    return alt


def interactive_map(df: pd.DataFrame, res: dict, out: Path) -> Path:
    """Sup Fig 2: self-contained plotly map of the main set (title etc. on hover)."""
    from armap.graph import build_interactive_map

    names = F.display_labels(res)
    # hover shows resolved names (paulfchristiano -> Paul Christiano), not raw AF usernames
    shown = df.assign(authors=[[F.canonical_author(a) for a in F.as_list(cell)]
                               for cell in df["authors"]])
    path = build_interactive_map(shown, res["coords"], res["labels"], out / "supfig2_map_2022.html",
                                 cluster_names=names,
                                 title="Alignment research map (2022 data, v1.0 dataset)")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def variant_dir(out: Path, name: str) -> Path:
    return out if name == "main" else out / "variants" / name


# --------------------------------------------------------------------------- agreement

def load_metrics(out: Path) -> dict[str, dict]:
    found = {}
    for name in VARIANTS:
        p = variant_dir(out, name) / "metrics.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            if m.get("set") == name:
                found[name] = m
    return found


def agreement_table(metrics: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, m in metrics.items():
        a = m["paper_agreement"]
        s = a["sizes"]
        rows.append({
            "set": name, "n_docs": m["n_docs"],
            "sizes_1to5": "/".join(str(s[str(c)]["ours"]) for c in range(1, 6)),
            "size_MAE": round(a["size_mean_abs_error"], 1),
            "size_MAPE": round(a["size_mean_abs_pct_error"], 3),
            "top5_overlap_by_cluster": "/".join(str(len(a["top5_overlap"][str(c)])) for c in range(1, 6)),
            "top5_overlap_of_25": a["top5_overlap_total"],
            "gini_1to5": "/".join(f"{a['gini'][str(c)]:.2f}" for c in range(1, 6)),
            "gini_order": ">".join(str(c) for c in a["gini_order"]),
            "gini_2_then_5": a["gini_foundations_then_value"],
            "gini_rho": a["gini_spearman_vs_paper"],
            "arxiv_share_1to5": "/".join(f"{a['arxiv_share'][str(c)]:.2f}" for c in range(1, 6)),
            "share_sides_of_5": a["share_side_matches_n"],
            "score": a["score"],
        })
    return pd.DataFrame(rows)


def write_agreement(out: Path, metrics: dict[str, dict]) -> pd.DataFrame:
    table = agreement_table(metrics)
    if table.empty:
        return table
    table.to_csv(out / "variants_agreement.csv", index=False)
    contenders = table[table["set"] != "v0_af2022_level0"]
    best = contenders.sort_values(["score", "top5_overlap_of_25"], ascending=False).iloc[0]["set"]
    lines = [
        "# Sensitivity variants against the paper", "",
        "Paper: sizes 567/988/593/383/670 (clusters 1-5: agent, foundations, tool, governance, "
        "value); Gini foundations > value > rest; agent and tool mostly arXiv, the rest mostly AF.",
        "Score = mean of top-5 overlap/25, Fig 3d sides matched/5, Gini order (foundations first "
        "0.5 + value second 0.5) and 1 - size MAPE.", "",
        *(f"- `{k}`: {v}" for k, v in VARIANTS.items() if k in metrics), "",
        F.frame_to_markdown(table), f"Best-matching set (excluding the v0 reference): `{best}`.", "",
    ]
    (out / "variants_agreement.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "variants_agreement.json").write_text(json.dumps(
        {"best": best, "rows": table.to_dict(orient="records"),
         "detail": {k: m["paper_agreement"] for k, m in metrics.items()}}, indent=2,
        default=F._json_default), encoding="utf-8")
    print(F.frame_to_markdown(table))
    print(f"best-matching set: {best}")
    return table


# --------------------------------------------------------------------------- comparison.md

# arXiv share per cluster read off the paper's Fig 3d bars (page 7, rendered at 400 dpi).
# Tool alignment reads just under half; the text calls it "tends to be published on arXiv".
FIG3D_ARXIV_READOFF = {1: 0.64, 2: 0.05, 3: 0.48, 4: 0.14, 5: 0.07}


def _shah_note(ours: list, paper: dict) -> str:
    """Flag R. Shah in our top 5 where the paper does not list him (Alignment Newsletter digests)."""
    keys = [F.author_key_short(n) for n, _ in ours]
    if "r shah" in keys and "r shah" not in paper:
        return f"; R. Shah ranks {keys.index('r shah') + 1} here (AN digests), not in the paper's list"
    return ""


def _verdict(ok: bool | None, partial: bool = False) -> str:
    if ok:
        return "reproduced"
    return "partially" if partial else "not reproduced"


def map_structure(out: Path, k: int = 15) -> dict:
    """Numbers behind Fig 1a, 2b, 2c and 3b/c, read from the main assignments.parquet."""
    from sklearn.neighbors import NearestNeighbors

    a = pd.read_parquet(out / "assignments.parquet")
    xy = a[["umap_x", "umap_y"]].to_numpy()
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    g = a["group"].to_numpy()
    same = float(np.mean(g[nn] == g[:, None]))
    base = float(sum((g == x).mean() ** 2 for x in np.unique(g)))
    yr = a["year"].to_numpy(dtype=float)
    year_corr = float(np.corrcoef(yr, yr[nn].mean(axis=1))[0, 1])
    early = a[a["year"] <= 2016]
    per_year = pd.crosstab(a["year"], a["group"])
    return {
        "same_source_15nn": same, "same_source_random": base, "year_vs_neighbour_year_r": year_corr,
        "foundations_share_to_2016": float((early["cluster"] == 2).mean()),
        "foundations_share_all": float((a["cluster"] == 2).mean()),
        "median_year_by_cluster": {int(c): float(v) for c, v in a.groupby("cluster")["year"].median().items()},
        "per_year": {str(gr): {int(y): int(n) for y, n in per_year[gr].items()} for gr in per_year},
    }


def comparison_rows(m: dict, clf: dict | None, variants: dict[str, dict],
                    struct: dict | None = None) -> list[dict]:
    """Paper claim vs our number with a verdict per row (main set unless stated)."""
    a = m["paper_agreement"]
    rows = []

    def add(claim, paper, ours, verdict, reason):
        rows.append({"claim": claim, "paper": paper, "ours": ours, "verdict": verdict,
                     "reason": reason})

    if struct:
        af, ax = struct["per_year"].get("AF", {}), struct["per_year"].get("arXiv", {})
        peak = max(ax, key=ax.get) if ax else None
        add("Fig 1a: AF rises to ~430/yr (2021); arXiv peaks ~150 (2019) then falls",
            "AF 2021 ~430; arXiv peak 2019", f"AF 2017 {af.get(2017, 0)}, 2021 {af.get(2021, 0)}; "
            f"arXiv peak {peak} ({ax.get(peak, 0)}), 2021 {ax.get(2021, 0)}",
            _verdict(False, af.get(2021, 0) > af.get(2017, 0) and ax.get(2021, 0) < ax.get(peak, 0)),
            "same shape (AF growth, arXiv drop-off after 2018-19); our AF 2021 count is higher")
        s, b = struct["same_source_15nn"], struct["same_source_random"]
        add("Fig 2b: AF and arXiv in different regions, smooth transition", "separate, smooth",
            f"same-source share of 15 UMAP neighbours {s:.2f} (random mixing {b:.2f})",
            _verdict(b + 0.1 < s < 0.97), "sources segregate well above chance without a hard border")
        r = struct["year_vs_neighbour_year_r"]
        add("Fig 2c: the map captures temporal evolution", "time gradient",
            f"r(year, mean year of 15 UMAP neighbours) = {r:.2f}", _verdict(r >= 0.3, r >= 0.15),
            "nearby documents share publication years")
        med = struct["median_year_by_cluster"]
        lo = min(med.values())
        oldest = sorted(c for c, v in med.items() if v == lo)
        others = [c for c in oldest if c != 2]
        add("Fig 3b/c: alignment foundations is the historical origin", "foundations dominates "
            "2015-16", f"foundations share to 2016 {struct['foundations_share_to_2016']:.2f} vs "
            f"{struct['foundations_share_all']:.2f} overall; oldest median year ({lo:.0f}): "
            f"cluster {', '.join(str(c) for c in oldest)}",
            _verdict(2 in oldest and struct["foundations_share_to_2016"] > 0.5,
                     struct["foundations_share_to_2016"] > struct["foundations_share_all"]),
            "foundations dominates 2015-16" + ("" if not others else
            f"; cluster {', '.join(str(c) for c in others)} "
            + ("ties" if 2 in oldest else "has") + f" the oldest median year ({lo:.0f})"))

    g = m["n_by_group"]
    rc = m["admission_route_counts"]
    # Table 1 counts the raw June 2022 release (2,138 AF records, 1 an exact duplicate); the
    # analysed set also drops event posts (tag, "[Event]" title or /events/ URL).
    n_af = g.get("AF", 0)
    add("Table 1: AF posts", "2,138", f"v1 raw 2,138; analysed {n_af:,} (1 duplicate and "
        f"{2137 - n_af} event posts dropped)", _verdict(True),
        f"raw v1 count is exactly 2,138; dedup and events remove {2138 - n_af}")
    add("Table 1: arXiv level-0", "707", f"{rc.get('v1_level0', 0)}",
        _verdict(False, True), "v1 release carries 602 curated (score 1.0) papers, 105 short")
    tot = sum(int(v) for v in m["cluster_sizes"].values())
    add("Table 2: total clustered", "3,201", f"{tot:,} = {rc.get('v1_af', 0)} AF + "
        f"{rc.get('v1_level0', 0)} + {rc.get('v1_classifier_pos', 0)}",
        _verdict(abs(tot - 3201) <= 32, abs(tot - 3201) <= 160),
        "2,138 + 707 + 356 = 3,201 in the paper's numbers; we miss the 105 level-0 papers")
    per = m.get("researchers_over_60", {})
    want = set(F.PAPER_TARGETS["researchers_over_60"])
    have = {F.author_key_short(k) for k in per}
    hit = len(have & want)
    add("Fig 1b: six researchers > 60 articles", "Armstrong, Garrabrant, Demski, Wentworth, "
        "Christiano, Levine", f"{hit}/6 found; ours: " + ", ".join(
            f"{F.paper_style_name(k)} {v}" for k, v in per.items()),
        _verdict(hit == 6 and len(have) <= 7, hit >= 4),
        ("Levine has fewer arXiv papers in v1 than in the paper" if "s levine" not in have
         else "same six researchers")
        + ("; R. Shah's 173 Alignment Newsletter digests put him over 60 (29 posts without them)"
           if "r shah" in have else ""))
    ra = m["researchers_per_article"]
    af_ok = ra.get("AF", {}).get("share_1_to_4", 0) > 0.95
    ax_over = ra.get("arXiv", {}).get("n_over_60", 0)
    add("Fig 1c: AF 1 to <5 researchers; arXiv long tail (>60 authors)", "AF mostly 1-4; 3 arXiv "
        "papers > 60", f"AF share 1-4 = {ra.get('AF', {}).get('share_1_to_4')}; arXiv max "
        f"{ra.get('arXiv', {}).get('max')}, {ax_over} > 60", _verdict(af_ok and ax_over >= 1, af_ok),
        "Brundage 2020 (59) and Chen 2021 (58) are in; Bommasani 2021 (114) is v1 'unlabeled', "
        "not in the set; v1 AF has one author per post")
    add("Fig 2d: elbow supports k = 5", "k = 5", f"k = 5 used; max-chord knee = "
        f"{m['elbow_knee_max_chord_distance']}", _verdict(m["elbow_knee_max_chord_distance"] == 5,
                                                          abs(m["elbow_knee_max_chord_distance"] - 5) <= 2),
        "the inertia curve has no sharp elbow; k = 5 is a judgement call in both")
    st = m.get("stability", {})
    if st:
        ari = st["kmeans_ari"]
        um = st["umap_neighbor_overlap"]
        add("UMAP n_neighbors=250 stable (paper: results unchanged)", "stable",
            f"k-means ARI over 10 seeds mean {ari['mean']:.3f} (min {ari['min']:.3f}); UMAP 15-NN "
            f"overlap mean {um['mean']:.3f}", _verdict(ari["mean"] > 0.8, ari["mean"] > 0.5),
            "stability across seeds measured here; the paper reports no number")
    for row in F.PAPER_TABLE2:
        c, lab = str(row["cluster"]), row["label"]
        s = a["sizes"][c]
        pct = abs(s["diff"]) / s["paper"]
        add(f"Table 2: cluster {c} ({lab}) N", f"{s['paper']}", f"{s['ours']} ({s['diff']:+d})",
            _verdict(pct <= 0.10, pct <= 0.30), f"{pct:.0%} off")
    for row in F.PAPER_TABLE2:
        c, lab = str(row["cluster"]), row["label"]
        ov = a["top5_overlap"][c]
        ours = ", ".join(f"{F.paper_style_name(n)} {k}" for n, k in m["top_authors"].get(c, []))
        add(f"Table 2: cluster {c} ({lab}) top-5", ", ".join(
            f"{F.paper_key_display(k)} {v}" for k, v in row["authors"].items()), ours,
            _verdict(len(ov) >= 4, len(ov) >= 2), f"{len(ov)}/5 of the paper's top 5 in ours"
            + _shah_note(m["top_authors"].get(c, []), row["authors"]))
    order = a["gini_order"]
    add("Fig 3e: Gini foundations highest (~0.65), value next (~0.55), rest ~0.3-0.4",
        "2 > 5 > {1,3,4}", "order " + " > ".join(str(c) for c in order) + "; " + ", ".join(
            f"{c}: {a['gini'][str(c)]:.2f}" for c in range(1, 6)),
        _verdict(a["gini_foundations_then_value"], a["gini_foundations_highest"]
                 or order[:2] == [5, 2]),
        f"paper bars read 2 > 5 > 4 > 1 > 3; ours {'matches exactly' if order == [2, 5, 4, 1, 3] else 'differs'}"
        f"; Spearman vs read-off values {a['gini_spearman_vs_paper']:.2f}")
    sides = a["share_side_matches"]
    diffs = {c: a["arxiv_share"][str(c)] - v for c, v in FIG3D_ARXIV_READOFF.items()}
    worst = max(diffs, key=lambda c: abs(diffs[c]))
    add("Fig 3d: agent and tool mostly arXiv; foundations, governance, value mostly AF",
        "text: 1, 3 mostly arXiv; bars read " + "/".join(
            f"{v:.2f}" for v in FIG3D_ARXIV_READOFF.values()), "arXiv share " + ", ".join(
            f"{c}: {a['arxiv_share'][str(c)]:.2f}" for c in range(1, 6)),
        _verdict(a["share_side_matches_n"] == 5 and abs(diffs[worst]) <= 0.15,
                 a["share_side_matches_n"] >= 3),
        f"{a['share_side_matches_n']}/5 on the text's side of 0.5"
        + ("" if all(sides.values()) else " (off: " + ",".join(k for k, v in sides.items() if not v) + ")")
        + f"; largest gap to the bars: cluster {worst} {diffs[worst]:+.2f}")
    alt = m.get("mapping_alternative_top5_names")
    if alt and not alt["same_as_headline"]:
        S = m["mapping_similarity_matrix"]
        head = m["kmeans_to_paper_mapping"]
        moved = [r for r in head if alt["mapping"][r] != head[r]]
        tot_head = sum(S[int(r)][head[r] - 1] for r in moved)
        tot_alt = sum(S[int(r)][alt["mapping"][r] - 1] for r in moved)
        add("Cluster naming (Hungarian on top-author overlap)", "labels by top researchers",
            f"share-weighted match: top-5 overlap {a['top5_overlap_total']}/25; top-5-name match "
            f"swaps governance/value: overlap {alt['overlap_total']}/25, N4/N5 = "
            f"{alt['cluster_sizes'].get('4')}/{alt['cluster_sizes'].get('5')}", "partially",
            f"governance vs value labels are ambiguous (summed similarity {tot_head:.2f} as "
            f"labelled vs {tot_alt:.2f} swapped; both are marked '(ambiguous)'); the swap fits "
            "Table 2 N and names better but breaks the Gini order")
    if clf:
        auc = clf["test_auc"]
        add("Fig 4b: classifier test AUC", "0.75", f"{auc:.3f} (n_test {clf['n_test']})",
            _verdict(abs(auc - 0.75) <= 0.03), "same model and split rule; 602 vs 707 positives")
        q = clf["scores"].get("quantum", {})
        af = clf["scores"].get("AF", {})
        add("Fig 4b/d: quantum near 0, AF near 1", "quantum ~0, AF ~1",
            f"quantum mean {q.get('mean', float('nan')):.2f}; AF median {af.get('median', float('nan')):.2f}, "
            f"{af.get('frac_admitted', float('nan')):.0%} >= 0.75",
            _verdict(q.get("mean", 1) < 0.15 and af.get("median", 0) > 0.75, q.get("mean", 1) < 0.15),
            "quantum baseline re-collected (v1 has none); AF never seen in training")
        fl = clf.get("filtering", {})
        if fl:
            n = fl["n_admitted"]
            add("Fig 4d: cs.AI papers admitted at >= 0.75", "4,621", f"{n:,} of {fl['n_csai']:,} "
                f"cs.AI to {fl['csai_until']}", _verdict(abs(n - 4621) / 4621 <= 0.1,
                                                         abs(n - 4621) / 4621 <= 0.35),
                f"{n / 4621 - 1:+.0%}; our cs.AI snapshot and a 602-positive model")
            ag = fl["agreement_with_v1_csai_filtered"]
            add("Fig 4d: admissions vs v1's own classifier-added set", "4,442 in v1",
                f"recall {ag['recall_of_v1']:.2f}, precision {ag['precision_vs_v1']:.2f}",
                _verdict(ag["recall_of_v1"] >= 0.8, ag["recall_of_v1"] >= 0.4),
                "the v1 release does not ship the paper's model; ours is retrained")
            agp = fl.get("agreement_with_v1_pos")
            if agp:
                add("Fig 4d: admissions vs v1 classifier-added papers reviewed pos", "356 in v1",
                    f"recall {agp['recall_of_v1']:.2f}, precision {agp['precision_vs_v1']:.3f}",
                    _verdict(agp["recall_of_v1"] >= 0.8, agp["recall_of_v1"] >= 0.4),
                    "precision is low by construction: only 356 of v1's 4,442 were reviewed pos")
            e = fl.get("fig4e")
            if e:
                add("Fig 4e: filtering removes the post-2019 arXiv drop-off", "arXiv rises after "
                    "filtering", "arXiv per year 2019/2020/2021: " + "/".join(
                        str(e["arxiv_per_year"].get(str(y), 0)) for y in (2019, 2020, 2021)),
                    _verdict(e["arxiv_per_year"].get("2021", 0) > e["arxiv_per_year"].get("2019", 0)),
                    "level-0 alone drops after 2018; with admitted cs.AI it keeps rising (2013 spike: "
                    f"{e['arxiv_per_year'].get('2013', 0)}, old UAI proceedings first posted in 2013)")
            f4 = fl.get("fig4f")
            if f4:
                add("Fig 4f: admitted papers do not disrupt the cluster structure", "not disrupted",
                    f"{f4['n_added']:,} added to {f4['n_original']:,}; original-doc k-means ARI "
                    f"with vs without added {f4.get('ari_original_docs', float('nan')):.2f}",
                    _verdict(f4.get("ari_original_docs", 0) >= 0.6, f4.get("ari_original_docs", 0) >= 0.3),
                    "ARI of the 5-cluster partition of the original docs, re-clustered with the added papers")
    if variants:
        best = max((k for k in variants if k != "v0_af2022_level0"),
                   key=lambda k: variants[k]["paper_agreement"]["score"])
        add("Sensitivity: best-matching variant", "-", f"{best} (score "
            f"{variants[best]['paper_agreement']['score']:.3f})", "-",
            "see variants_agreement.md")
    return rows


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def write_comparison(out: Path, args) -> None:
    metrics = load_metrics(out)
    if "main" not in metrics:
        print("main metrics missing; run the main stage first")
        return
    clf = json.loads(args.classifier.read_text(encoding="utf-8")) if args.classifier.exists() else None
    rows = comparison_rows(metrics["main"], clf, metrics, map_structure(out))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "comparison.csv", index=False)
    counts = frame["verdict"].value_counts().to_dict()
    head = [
        "# Kirchner et al. 2022 vs this replication (2022 data)", "",
        "Main set: v1 AF non-event (all dates) + v1 level-0 (score 1.0) + v1 classifier-added "
        "papers reviewed `pos` (PAPER_SPEC section 2). Classifier rows: "
        f"`{_rel(args.classifier)}`. Figures: `outputs/faithful_2022/` (Fig 1-3, Sup Fig 1, "
        "`supfig2_map_2022.html`) and `outputs/faithful_2022/classifier/` (Fig 4).",
        "Verdicts: " + ", ".join(f"{k} {v}" for k, v in counts.items()), "",
    ]
    md = F.frame_to_markdown(frame.astype(str).apply(lambda s: s.str.replace("|", "/")))
    (out / "comparison.md").write_text("\n".join(head) + md, encoding="utf-8")
    print(md)


# --------------------------------------------------------------------------- Table 1

QUANTUM_ROW = "arXiv.org/search/?query=quantum"


def table1_quantum(table1: Path, quantum: Path) -> None:
    """Fill the quantum row of table1_counts.csv from the re-collected baseline (01_load_v1.py
    writes the table from the v1 release alone, which ships no quantum papers)."""
    if not table1.exists() or not quantum.exists():
        return
    t = pd.read_csv(table1, dtype=str, keep_default_na=False)
    row = t["source"] == QUANTUM_ROW
    if not row.any():
        return
    q = pd.read_parquet(quantum, columns=["arxiv_id", "date_published"])
    n = int(q["arxiv_id"].astype(str).str.replace(r"v\d+$", "", regex=True).nunique())
    d = pd.to_datetime(q["date_published"], utc=True)
    paper = int(t.loc[row, "paper_count"].iloc[0])
    t.loc[row, "our_count"] = str(n)
    if "analysis_count" in t:
        t.loc[row, "analysis_count"] = str(n)
    t.loc[row, "diff"] = str(n - paper)
    t.loc[row, "note"] = (f"not shipped in v1.0; re-collected in {F.repo_relative(quantum)}: the "
                          f"{n:,} most recent primary quant-ph papers mentioning 'quantum' published "
                          f"before 2022-06-01 ({d.min():%Y-%m-%d} to {d.max():%Y-%m-%d})")
    t.to_csv(table1, index=False)


# --------------------------------------------------------------------------- main

def main() -> int:
    args = parse_args()
    out = args.out
    table1_quantum(out / "table1_counts.csv", args.quantum)
    if args.only in (None, "main", "variants"):
        v1 = pd.read_parquet(args.v1)
        sets = build_sets(v1)
        del v1
        names = ["main"] if args.only == "main" else (
            [n for n in VARIANTS if n != "main"] if args.only == "variants" else list(VARIANTS))
        for name in names:
            seeds = args.stability_seeds if name == "main" else 0
            run_set(name, sets[name], variant_dir(out, name), args, seeds)
    write_agreement(out, load_metrics(out))
    write_comparison(out, args)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
