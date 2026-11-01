"""Rerun the paper's full analysis on the extended (through 2026) analysis set.

Input: data/interim/analysis_extended.parquet from 35_build_corpus.py
(canonical schema with admission_route). Output: outputs/faithful_extended/
with the same figures, Table 2, metrics and comparison as 20_faithful_2022.py
(year axes to 2026), plus per-cluster admission-route and corpus shares, the
agreement (ARI) with the 2022 assignments on shared documents, and the spread
analysis (spread.json, spread.png): per-year cluster entropy and number of
clusters holding >= 5% of the year, distance to the year centroid and pairwise
distance in the 768-d SPECTER space, and k-means elbows refitted on documents
up to 2022 and from 2023 on.

k = 5 stays the headline (comparability with the paper). The paper chose its k
from the elbow, so the same rule is also applied to the new data: an "elbow k"
variant with k = the max-chord knee of the extended k=1..20 elbow (computed,
not fixed) goes to outputs/faithful_extended/elbow_k/ (Table 2, Gini, AF/arXiv
shares, cluster-by-year panels, word clouds, metrics, assignments).

Clusters keep the paper's labels only when their top-author match reaches
faithful.LABEL_THRESHOLD; the others take their names from
config/cluster_names.json (runs faithful_extended / faithful_extended_elbow,
see armap.naming), whose evidence is cluster_evidence.{json,md} in each output
directory. Stale names stop the run before any figure is drawn.

Also written: table1_counts.csv (routes x sources x corpus, the 2022 table's
layout) and the Fig 4 counterparts: fig4d_csai_scores (cs.AI scores to the
cutoff against the reference sets), fig4e_articles_per_year (arXiv per year
with and without the classifier routes) and fig4f_recluster_2022_docs (the
2022 documents re-clustered inside the extended run).

Every expensive step (UMAP, k-means fits per k and seed) is cached under
<out>/cache; an interrupted run resumes where it stopped.

Usage:
    uv run python scripts/40_extended.py [--input data/interim/analysis_extended.parquet]
        [--out outputs/faithful_extended] [--cutoff 2026-10-31] [--stability-seeds 10]
        [--umap-stability-max-docs 10000] [--names config/cluster_names.json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from armap import faithful as F
from armap import figures as G
from armap import figures_extended as GX
from armap import naming as N
from armap import spread as S
from armap.corpus import HybridEmbeddings
from armap.embed import input_strings

ROOT = Path(__file__).resolve().parents[1]
SPREAD_YEARS = range(2015, 2027)
RUN = "faithful_extended"
ELBOW_RUN = "faithful_extended_elbow"
ELBOW_DIR = "elbow_k"
CSAI_REPLICATION_UNTIL = "2022-06-04"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path,
                    default=ROOT / "data" / "interim" / "analysis_extended.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "faithful_extended")
    ap.add_argument("--baseline", type=Path,
                    default=ROOT / "outputs" / "faithful_2022" / "assignments.parquet")
    ap.add_argument("--cutoff", default="2026-10-31", help="drop documents published after")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "data" / "interim" / "embeddings")
    ap.add_argument("--scores-dir", type=Path, default=ROOT / "data" / "interim" / "scores",
                    help="classifier scores per pool written by 35_build_corpus.py")
    ap.add_argument("--classifier-dir", type=Path,
                    default=ROOT / "outputs" / "faithful_2022" / "classifier",
                    help="30_classifier.py output (quantum reference scores)")
    ap.add_argument("--names", type=Path, default=N.NAMES_PATH, help="cluster names file")
    ap.add_argument("--k", type=int, default=F.K_CLUSTERS)
    ap.add_argument("--n-neighbors", type=int, default=F.UMAP_NEIGHBORS)
    ap.add_argument("--stability-seeds", type=int, default=10, help="seeds 42.. ; <=1 skips")
    ap.add_argument("--umap-stability-max-docs", type=int, default=10000)
    ap.add_argument("--year-min", type=int, default=2008, help="first year on the year axes")
    return ap.parse_args()


def load_set(path: Path, cutoff: str) -> tuple[pd.DataFrame, dict]:
    """Read the analysis set, apply the cutoff and require admission_route."""
    df = pd.read_parquet(path)
    if "admission_route" not in df or df["admission_route"].isna().all():
        raise SystemExit(f"{path} has no admission_route values; run 35_build_corpus.py first")
    dates = pd.to_datetime(df["date_published"], utc=True)
    end = pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)
    keep = dates < end
    n_kept = int(keep.sum())
    df = df[keep].drop_duplicates("doc_id").sort_values("doc_id").reset_index(drop=True)
    info = {"input": F.repo_relative(path), "cutoff": cutoff,
            "dropped_after_cutoff": int((dates >= end).sum()),
            "dropped_no_date": int(dates.isna().sum()),
            "dropped_duplicate_doc_id": n_kept - len(df),
            "n_by_admission_route": {str(k): int(v) for k, v in
                                     df["admission_route"].fillna("none").value_counts().items()},
            "n_by_corpus": {str(k): int(v) for k, v in df["corpus"].value_counts().items()},
            "n_by_source": {str(k): int(v) for k, v in df["source"].value_counts().items()}}
    return df, info


def baseline_labels(res: dict, baseline: Path) -> np.ndarray | None:
    """2022 cluster per extended document (-1 where the document is not in the 2022 run)."""
    if not baseline.exists():
        return None
    base = pd.read_parquet(baseline, columns=["doc_id", "cluster"]).set_index("doc_id")["cluster"]
    return pd.Series(res["doc_ids"]).map(base).fillna(-1).astype(int).to_numpy()


def agreement_with_baseline(res: dict, baseline: Path) -> dict | None:
    """ARI and label agreement with the 2022 run on shared documents."""
    from sklearn.metrics import adjusted_rand_score

    b = baseline_labels(res, baseline)
    if b is None:
        return None
    shared = b >= 0
    if not shared.any():
        return {"n_shared": 0}
    a = np.asarray(res["labels"])[shared]
    return {"baseline": F.repo_relative(baseline),
            "n_baseline": int(len(pd.read_parquet(baseline, columns=["doc_id"]))),
            "n_shared": int(shared.sum()),
            "ari": float(adjusted_rand_score(b[shared], a)),
            "same_paper_label_fraction": float(np.mean(a == b[shared])),
            "crosstab_2022_to_extended": {str(int(r)): {str(int(c)): int(v) for c, v in row.items() if v}
                                          for r, row in pd.crosstab(b[shared], a).iterrows()}}


def elbow_on(X: np.ndarray, ids: list[str], cache_dir: Path, log) -> dict[int, float]:
    """Inertia for k = 1..20 on a document subset (each fit cached)."""
    cache = F.StepCache(cache_dir, F.fingerprint(ids, X))
    out = {}
    for kk in F.ELBOW_KS:
        t = time.time()
        out[int(kk)] = cache.number(f"inertia_k{kk}_s{F.SEED}",
                                    lambda kk=kk: F.kmeans(X, kk, F.SEED).inertia_)
        if time.time() - t > 5:
            log(f"  k={kk}: {time.time() - t:.0f} s")
    return out


def _nan_to_none(obj):
    """NaN floats to None (JSON null), recursively."""
    if isinstance(obj, float) and obj != obj:
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    return obj


def spread_analysis(df: pd.DataFrame, X: np.ndarray, res: dict, out: Path, log,
                    elbow: dict | None = None) -> dict:
    """Per-year spread measures, split elbows, spread.json and spread.png."""
    years = np.asarray(res["years"], dtype=int)
    ids = np.asarray(res["doc_ids"])
    early, late = years <= 2022, years >= 2023
    rng = np.random.default_rng(F.SEED)
    late_sub = np.sort(rng.choice(np.flatnonzero(late), int(early.sum()), replace=False))
    elbows = {"all": res["inertia"]}
    for name, idx in [("<=2022", np.flatnonzero(early)), (">=2023", np.flatnonzero(late)),
                      (">=2023 subsample", late_sub)]:
        log(f"elbow on {name} ({len(idx)} docs)")
        elbows[name] = elbow_on(X[idx], ids[idx].tolist(), out / "cache", log)
    knees = {k: F.elbow_knee(v) for k, v in elbows.items()}
    result = S.per_year(X, res["labels"], years, res["groups"], SPREAD_YEARS, k=res["k"])
    rows = result["rows"]
    ke = int(elbow["k"]) if elbow else None
    if elbow:
        part = S.partition_by_year(elbow["labels"], years, SPREAD_YEARS, ke)
        for r in rows:
            r["elbow_k:entropy"] = part[r["year"]]["entropy"]
            r["elbow_k:clusters_ge_5pct"] = part[r["year"]]["clusters_ge_5pct"]
    pre, post = range(2015, 2023), range(2023, 2027)
    summary = {}
    for key in ["entropy", "centroid_distance", "pairwise_distance"]:
        summary[key] = {
            "all": S.trend(rows, key, pre, post),
            "2022_vs_2026": S.trend(rows, key, [2022], [2026]),
            "fixed_source_mix": S.trend(rows, f"fixedmix:{key}", pre, post),
            **{g: S.trend(rows, f"{g}:{key}", pre, post) for g in result["groups"]},
        }
    summary["clusters_ge_5pct"] = {"all": S.trend(rows, "clusters_ge_5pct", pre, post),
                                   "2022_vs_2026": S.trend(rows, "clusters_ge_5pct", [2022], [2026])}
    if elbow:
        for key in ("entropy", "clusters_ge_5pct"):
            summary[f"elbow_k:{key}"] = {
                "all": S.trend(rows, f"elbow_k:{key}", pre, post),
                "2022_vs_2026": S.trend(rows, f"elbow_k:{key}", [2022], [2026])}
    k = res["k"]
    ent = [r["entropy"] for r in rows if r["year"] in post and np.isfinite(r["entropy"])]
    defs = {
        "entropy": f"Shannon entropy of the year's k={k} cluster distribution / ln({k})",
        "clusters_ge_5pct": f"number of the k={k} clusters holding at least "
                            f"{S.MIN_CLUSTER_SHARE:.0%} of the year's documents",
    }
    if elbow:
        defs["elbow_k:entropy"] = f"the same entropy for the k={ke} (elbow) partition / ln({ke})"
        defs["elbow_k:clusters_ge_5pct"] = (f"clusters of the k={ke} partition holding at least "
                                            f"{S.MIN_CLUSTER_SHARE:.0%} of the year's documents")
    defs.update({
        "centroid_distance": "mean of 1 - cos(x, mean of the year's raw vectors)",
        "pairwise_distance": f"mean pairwise 1 - cos over n={result['n_pair']} random docs "
                             f"per year (n = smallest yearly count), {result['reps']} draws",
        "per_group": f"same measures within AF, LW+EA and arXiv; pairwise on "
                     f"n={result['n_per_group']} per group-year (smallest group-year count "
                     f">= {S.MIN_GROUP_N}; group-years below n are left out)",
        "fixed_source_mix": "entropy of the year's per-group cluster distributions mixed with "
                            "pooled 2015-2026 group weights; distances on samples of "
                            f"{result['n_per_group']} docs from each group (years where a "
                            f"group has fewer are left out)",
    })
    payload = {
        "representation": f"768-d SPECTER embeddings; k={k} k-means labels of the extended fit "
                          f"(random_state=42, n_init=10)"
                          + (f"; also the elbow-k partition (k={ke}, the max-chord knee of the "
                             f"extended elbow)" if elbow else ""),
        "years": [min(SPREAD_YEARS), max(SPREAD_YEARS)],
        "definitions": defs,
        "entropy_ceiling_note": (
            f"Normalized entropy over k={k} clusters is already near its ceiling of 1 (all {k} "
            f"clusters equally large): it averages {np.mean(ent):.2f} over 2023-2026 (highest "
            f"year {max(r['entropy'] for r in rows):.2f}), so it can rise by at most "
            f"{1 - np.mean(ent):.2f} and shows little about whether topics spread further. The "
            f"number of clusters holding >= {S.MIN_CLUSTER_SHARE:.0%} of a year and the elbow-k "
            f"entropy are reported for that reason; the embedding distances do not depend on k."),
        "n_pair": result["n_pair"], "n_per_group": result["n_per_group"], "reps": result["reps"],
        "pooled_group_weights": result["pooled_group_weights"],
        "summary_2015_2022_vs_2023_2026": summary,
        "elbow_k": ke,
        "elbow_knees": knees,
        "elbow_n_docs": {"all": int(len(X)), "<=2022": int(early.sum()), ">=2023": int(late.sum()),
                         ">=2023 subsample": int(len(late_sub))},
        "elbow_inertia": {k: {str(kk): v for kk, v in e.items()} for k, e in elbows.items()},
        "per_year": rows,
    }
    (out / "spread.json").write_text(json.dumps(_nan_to_none(payload), indent=2, allow_nan=False),
                                     encoding="utf-8")
    S.spread_figure(result, elbows, knees, out / "spread", elbow_k=ke)
    return payload


def relabel_comparison(out: Path) -> None:
    """The shared comparison table labels the group counts as in the 2022 run; in the extended
    set the arXiv group is every admitted arXiv paper and AF includes scraped AF posts."""
    path = out / "comparison.csv"
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = {"N AF posts": ("N AF posts (paper) / AF members, v1 + scraped (ours)",
                            "AF group: v1_af + af_member_new"),
             "N arXiv level-0": ("N arXiv level-0 (paper) / all admitted arXiv (ours)",
                                 "arXiv group: level-0 + v1 classifier + StampyAI + cs.AI classifier")}
    for old, (new, note) in names.items():
        hit = table["metric"] == old
        table.loc[hit, "metric"] = new
        table.loc[hit, "note"] = note
    table.to_csv(path, index=False)
    (out / "comparison.md").write_text(F.frame_to_markdown(table), encoding="utf-8")


# --------------------------------------------------------------------------- elbow-k variant

def elbow_variant(df: pd.DataFrame, X: np.ndarray, res: dict, args, seeds: list[int]) -> dict:
    """The analysis again with k = the max-chord knee of the extended elbow (cached fits)."""
    k = int(res["knee"])
    print(f"elbow-k variant: k = {k} (max-chord knee of the k=1..20 elbow)")
    r = F.run_analysis(df, X, args.out / "cache", k=k, n_neighbors=args.n_neighbors,
                       stability_seeds=seeds, umap_stability_max_docs=args.umap_stability_max_docs)
    return N.apply_names(r, ELBOW_RUN, args.names)


def write_elbow_variant(df: pd.DataFrame, X: np.ndarray, texts, res: dict, r: dict, args,
                        year_max: int) -> dict:
    """Table 2, Gini, shares, Fig 3a-e, word clouds, evidence and metrics of the elbow-k run."""
    from sklearn.metrics import adjusted_rand_score

    out = args.out / ELBOW_DIR
    N.write_evidence(df, X, texts, r, out)
    G.fig2d_umap_clusters(r["coords"], r["labels"], out / "fig2d_umap_clusters", r["inertia"],
                          r["k"])
    G.render_cluster_panels(r, texts, out, args.year_min, year_max)
    extra = {
        "params": {"k": r["k"], "k_rule": "max-chord knee of the extended k=1..20 elbow "
                                          "(faithful.elbow_knee)", "headline_k": res["k"],
                   "n_neighbors": args.n_neighbors, "seed": F.SEED,
                   "kmeans_n_init": F.KMEANS_N_INIT,
                   "stability_seeds": r["stability"].get("kmeans_ari", {}).get("seeds", [])},
        "same_as_headline_k": r["k"] == res["k"],
        "ari_with_headline_k": float(adjusted_rand_score(res["labels"], r["labels"])),
        "headline_k_to_elbow_k": {str(int(a)): {str(int(b)): int(v) for b, v in row.items() if v}
                                  for a, row in pd.crosstab(res["labels"], r["labels"]).iterrows()},
        "admission_route_share": F.crosstab_share(df["admission_route"], r["labels"]),
        "corpus_share": F.crosstab_share(df["corpus"], r["labels"]),
        "agreement_with_2022": agreement_with_baseline(r, args.baseline),
    }
    return F.write_outputs(df, r, out, extra, comparison=False)


# --------------------------------------------------------------------------- Table 1, Fig 4

# admission route -> (Table 1 row as the paper names it, paper count, what the route admits)
TABLE1_ROUTES = {
    "v1_af": ("alignmentforum.org", 2138, "v1 AF posts, non-event"),
    "af_member_new": ("alignmentforum.org (new members)", None,
                      "AF posts not in v1 as AF posts (scraped AF, or v1 LessWrong records of "
                      "posts now on AF), non-event"),
    "v1_level0": ("arXiv AI alignment research (level-0)", 707, "v1 curated level-0 papers"),
    "v1_classifier": ("arXiv.org/list/cs.AI (filtered)", 4621,
                      "v1 classifier-added papers with confidence_score >= 0.75 (paper count: "
                      "every classifier-added paper)"),
    "stampy_curated": ("arXiv (StampyAI curated)", None, "StampyAI curated arXiv list (frozen 2023-11)"),
    "classifier_csai": ("arXiv.org/list/cs.AI (filtered, to the cutoff)", None,
                        "cs.AI papers to the cutoff, retrained paper classifier >= 0.75"),
    "classifier_forum": ("lesswrong.com + EA Forum (filtered)", None,
                         "AI-tagged LW (v1 + scraped) and EA Forum posts, not AF, classifier >= 0.75"),
}
TABLE1_SOURCES = ["alignmentforum", "lesswrong", "eaforum", "arxiv"]


def table1_extended(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """table1_counts.csv for the extended set in the 2022 table's layout without its
    analysis_count (source, paper_count, our_count, diff, note): one row per admission route,
    our count split by corpus and by record source."""
    rows = []
    routes = [r for r in TABLE1_ROUTES if r in set(df["admission_route"])]
    routes += sorted(set(df["admission_route"].dropna()) - set(routes))
    for route in routes + [None]:
        sub = df if route is None else df[df["admission_route"] == route]
        label, paper, note = (("total", 2138 + 707, "paper: 2,138 AF + 707 level-0 analysed "
                               "(3,201 clustered)") if route is None
                              else TABLE1_ROUTES.get(route, (route, None, "")))
        row = {"source": label, "admission_route": route or "all", "paper_count": paper,
               "our_count": int(len(sub)), "diff": None if paper is None else int(len(sub)) - paper}
        for corpus in ("v1_2022", "scrape_2026"):
            row[corpus] = int((sub["corpus"] == corpus).sum())
        for src in TABLE1_SOURCES:
            row[src] = int((sub["source"] == src).sum())
        row["note"] = note
        rows.append(row)
    t = pd.DataFrame(rows)
    for col in ("paper_count", "diff"):
        t[col] = t[col].astype("Int64")
    t.to_csv(out / "table1_counts.csv", index=False)
    return t


def partial_year(cutoff: str) -> str | None:
    """Tick note for the cutoff year when it ends before 31 December, e.g. "to Oct"."""
    end = pd.Timestamp(cutoff)
    return None if (end.month, end.day) == (12, 31) else f"to {end:%b}"


def fig4_extended(df: pd.DataFrame, res: dict, args) -> dict:
    """Fig 4d/e/f counterparts for the extended run; returns their numbers."""
    out = args.out
    info = {}
    sd = args.scores_dir
    if (sd / "csai.parquet").exists():
        csai = pd.read_parquet(sd / "csai.parquet", columns=["doc_id", "score", "year"])
        scores = {"cs.AI": csai["score"].to_numpy()}
        af = [pd.read_parquet(sd / f"{p}.parquet", columns=["doc_id", "score"])
              for p in ("v1_af", "af_member_new") if (sd / f"{p}.parquet").exists()]
        if af:
            # the AF group of the analysis set (after the LW/AF same-post merge), not the pools
            af_ids = set(df["doc_id"].to_numpy()[np.asarray(res["groups"]) == "AF"])
            af = pd.concat(af).drop_duplicates("doc_id")
            scores["AF"] = af.loc[af["doc_id"].isin(af_ids), "score"].to_numpy()
        if (sd / "v1_level0.parquet").exists():
            scores["level-0"] = pd.read_parquet(sd / "v1_level0.parquet",
                                                columns=["score"])["score"].to_numpy()
        q = args.classifier_dir / "scores_quantum.parquet"
        if q.exists():
            scores["quantum"] = pd.read_parquet(q, columns=["score"])["score"].to_numpy()
        G.fig4d_filter_scores(scores, out / "fig4d_csai_scores")
        until = pd.Timestamp(CSAI_REPLICATION_UNTIL).year
        early = csai["year"] < until
        info["fig4d"] = {
            "reference_sets": {k: {"n": int(len(v)), "median": round(float(np.median(v)), 4),
                                   "frac_admitted": round(float(np.mean(F.admit(v))), 4)}
                               for k, v in scores.items()},
            "csai_frac_admitted_by_period": {
                f"<={until - 1}": round(float(F.admit(csai.loc[early, "score"]).mean()), 4),
                f">={until}": round(float(F.admit(csai.loc[~early, "score"]).mean()), 4)},
            "scores_dir": F.repo_relative(sd)}
    years = np.asarray(res["years"], dtype=int)
    groups = np.asarray(res["groups"])
    route = df["admission_route"].to_numpy()
    keep = np.isin(groups, ["AF", "arXiv"])
    curated = (groups == "arXiv") & ~np.isin(route, ["classifier_csai", "v1_classifier"])
    hi = pd.Timestamp(args.cutoff).year
    G.fig1a_articles_per_year(years[keep], groups[keep], out / "fig4e_articles_per_year",
                              year_min=2010, year_max=hi,
                              reference=(years[curated], "arxiv without classifier routes"),
                              partial_last=partial_year(args.cutoff))

    def per_year(m):
        return {str(y): int(n) for y, n in sorted(pd.Series(years[m]).value_counts().items())
                if 2010 <= y <= hi}

    info["fig4e"] = {"arxiv_per_year": per_year(groups == "arXiv"),
                     "arxiv_without_classifier_routes_per_year": per_year(curated),
                     "af_per_year": per_year(groups == "AF"),
                     "classifier_routes": ["v1_classifier", "classifier_csai"]}
    base = baseline_labels(res, args.baseline)
    if base is not None and (base >= 0).any():
        ag = agreement_with_baseline(res, args.baseline)
        # both runs' labels as their Fig 3a-3e show them, '(ambiguous)' markers included
        bnames = {}
        bm = args.baseline.parent / "metrics.json"
        if bm.exists():
            m = json.loads(bm.read_text(encoding="utf-8"))
            bnames = G.shown_labels(m.get("cluster_labels"), m.get("cluster_sizes", {}),
                                    m.get("cluster_label_ambiguous"))
        GX.fig4f_recluster(res["coords"], base, res["labels"], out / "fig4f_recluster_2022_docs",
                           bnames or None,
                           G.shown_labels(res["cluster_labels"], res["sizes"],
                                          res.get("label_ambiguous")),
                           ag["ari"], ag["same_paper_label_fraction"], ag.get("n_baseline"))
        info["fig4f"] = {k: ag[k] for k in ("n_shared", "ari", "same_paper_label_fraction")}
    return info


# --------------------------------------------------------------------------- main

def main() -> int:
    args = parse_args()
    t0 = time.time()
    df, info = load_set(args.input, args.cutoff)
    print(f"{len(df)} docs; routes: {info['n_by_admission_route']}")
    emb = HybridEmbeddings(args.cache_root)
    emb.ensure(df, name="analysis set")
    X = emb.get(df)
    texts = input_strings(df)
    info["embedding_precision"] = emb.precision_counts(df)
    seeds = [F.SEED + i for i in range(args.stability_seeds)] if args.stability_seeds > 1 else []
    res = F.run_analysis(df, X, args.out / "cache", k=args.k, n_neighbors=args.n_neighbors,
                         stability_seeds=seeds,
                         umap_stability_max_docs=args.umap_stability_max_docs)
    N.apply_names(res, RUN, args.names)
    # the elbow-k fit and its names are checked before any figure is drawn
    elbow = elbow_variant(df, X, res, args, seeds)
    print(f"analysis done at {time.time() - t0:.0f} s; rendering figures")
    year_max = pd.Timestamp(args.cutoff).year
    N.write_evidence(df, X, texts, res, args.out)
    G.render_analysis(res, texts, args.out, year_min=args.year_min, year_max=year_max,
                      partial_last=partial_year(args.cutoff))
    # legible replacements for two panels at this scale (see armap.figures_extended)
    GX.fig1c_log(res["n_authors"], res["groups"], args.out / "fig1c_researchers_per_article")
    GX.fig2c_clipped(res["coords"], res["dec_years"], args.out / "fig2c_umap_time", res["groups"],
                     year_min=min(SPREAD_YEARS), year_max=year_max)
    elbow_metrics = write_elbow_variant(df, X, texts, res, elbow, args, year_max)
    spread = spread_analysis(df, X, res, args.out, print, elbow=elbow)
    table1_extended(df, args.out)
    fig4 = fig4_extended(df, res, args)
    params = {"k": args.k, "n_neighbors": args.n_neighbors, "seed": F.SEED,
              "kmeans_n_init": F.KMEANS_N_INIT, "stability_seeds": seeds,
              "umap_stability_max_docs": args.umap_stability_max_docs,
              "figure_year_axis": [args.year_min, year_max]}
    extra = {
        "params": params, **info,
        "admission_route_share": F.crosstab_share(df["admission_route"], res["labels"]),
        "corpus_share": F.crosstab_share(df["corpus"], res["labels"]),
        "agreement_with_2022": agreement_with_baseline(res, args.baseline),
        "spread_summary": spread["summary_2015_2022_vs_2023_2026"],
        "spread_elbow_knees": spread["elbow_knees"],
        "elbow_k_variant": {"dir": F.repo_relative(args.out / ELBOW_DIR), "k": elbow["k"],
                            **{k: elbow_metrics[k] for k in ("cluster_sizes", "cluster_labels",
                                                             "gini", "ari_with_headline_k")}},
        "fig4": fig4,
    }
    metrics = F.write_outputs(df, res, args.out, extra)
    relabel_comparison(args.out)
    print((args.out / "comparison.md").read_text(encoding="utf-8"))
    print(json.dumps({k: metrics[k] for k in ("cluster_sizes", "cluster_labels", "gini",
                                              "elbow_knee_max_chord_distance", "stability",
                                              "agreement_with_2022", "spread_elbow_knees",
                                              "elbow_k_variant")},
                     indent=1, default=str))
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
