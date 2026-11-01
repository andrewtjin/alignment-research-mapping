"""The paper's alignment-research classifier (Fig 4) and candidate scoring.

Trains LogisticRegression(max_iter=1000) on SPECTER embeddings of v1 arXiv
level-0 (positive) vs level-1 (negative) with an 80/20 split (random_state=42),
evaluates on the test split, the quantum-physics baseline and AF posts (every
v1 AF post that is not an event, the 2022 main set's AF part), and
saves the model and scores to outputs/faithful_2022/classifier/. With cs.AI metadata it
reproduces the filtering panels: Fig 4d (scores), 4e (articles per year with
admitted cs.AI papers) and 4f (UMAP with the admitted papers in grey).
Any other canonical parquet passed with --score gets a scores_<name>.parquet
(doc_id, score, admitted at >= 0.75).

Usage:
    uv run python scripts/30_classifier.py [--v1 ...] [--quantum ...] [--csai ...]
        [--csai-until 2022-06-04] [--score CANDIDATES.parquet ...]
        [--out outputs/faithful_2022/classifier]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from armap import faithful as F
from armap import figures as G
from armap.embed import embed_frame, ensure_doc_ids

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1", type=Path, default=INTERIM / "v1_docs.parquet")
    ap.add_argument("--quantum", type=Path, default=INTERIM / "quantum_baseline_2022.parquet")
    ap.add_argument("--csai", type=Path, default=INTERIM / "csai.parquet")
    ap.add_argument("--csai-until", default="2022-06-04",
                    help="cs.AI papers up to this date form the Fig 4d-f replication set")
    ap.add_argument("--baseline", type=Path,
                    default=ROOT / "outputs" / "faithful_2022" / "assignments.parquet",
                    help="2022 cluster assignments (main set), used for Fig 4f")
    ap.add_argument("--score", type=Path, nargs="*", default=[], help="candidate parquets to score")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "faithful_2022" / "classifier")
    ap.add_argument("--cache-root", type=Path, default=INTERIM / "embeddings")
    ap.add_argument("--fp16", action="store_true", help="use the fp16 embedding cache")
    ap.add_argument("--no-embed", action="store_true", help="fail instead of embedding misses")
    return ap.parse_args()


def embed(df: pd.DataFrame, args) -> np.ndarray:
    """Embeddings for a canonical frame through the shared cache."""
    if df.empty:
        return np.zeros((0, 768), np.float32)
    return embed_frame(df, args.cache_root, args.fp16, embed_missing=not args.no_embed)


def write_scores(df: pd.DataFrame, scores: np.ndarray, path: Path, extra: dict | None = None):
    """doc_id, score, admitted (>= 0.75) [+ extra columns] as parquet."""
    out = pd.DataFrame({"doc_id": df["doc_id"].to_numpy(), "score": scores,
                        "admitted": F.admit(scores)})
    for k, v in (extra or {}).items():
        out[k] = v
    out.to_parquet(path, index=False)


def summary(scores: np.ndarray) -> dict:
    """n, mean, median and admitted fraction of a score vector."""
    if len(scores) == 0:
        return {"n": 0}
    return {"n": int(len(scores)), "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "frac_admitted": float(np.mean(F.admit(scores)))}


def train(v1: pd.DataFrame, args) -> tuple[dict, dict]:
    """Fit on level-0 vs level-1 and return (fit, sets) with embedded eval sets."""
    sets = {name: v1[v1["paper_set"] == ps].sort_values("doc_id").reset_index(drop=True)
            for name, ps in [("level-0", "arxiv_level0"), ("level-1", "arxiv_level1")]}
    af = v1[(v1["source"] == "alignmentforum") & ~v1["is_event"].fillna(False).astype(bool)]
    sets["AF"] = af.sort_values("doc_id").reset_index(drop=True)
    if args.quantum.exists():
        sets["quantum"] = ensure_doc_ids(pd.read_parquet(args.quantum)).sort_values("doc_id").reset_index(drop=True)
    X = {k: embed(d, args) for k, d in sets.items()}
    fit = F.train_classifier(X["level-0"], X["level-1"])
    fit["X"] = X
    return fit, sets


def evaluate(fit: dict, sets: dict, args) -> dict:
    """Scores and metrics on the test split, quantum and AF; writes score files and Fig 4b."""
    model, X = fit["model"], fit["X"]
    n0 = len(X["level-0"])
    te, y = fit["test_idx"], fit["test_labels"]
    both = pd.concat([sets["level-0"], sets["level-1"]], ignore_index=True)
    write_scores(both.iloc[te], fit["test_scores"], args.out / "scores_test.parquet",
                 {"label": y})
    scores = {"level-0": fit["test_scores"][y == 1], "level-1": fit["test_scores"][y == 0]}
    for name in ("quantum", "AF"):
        if name in X:
            scores[name] = F.score(model, X[name])
            write_scores(sets[name], scores[name], args.out / f"scores_{name.lower()}.parquet")
    G.fig4b_scores({k: scores[k] for k in ("level-0", "level-1", "quantum") if k in scores},
                   args.out / "fig4b_classifier_scores", fit["roc"], fit["auc"])
    return {"test_auc": fit["auc"], "paper_test_auc": F.PAPER_TARGETS["classifier_test_auc"],
            "n_train": int(len(fit["train_idx"])), "n_test": int(len(te)),
            "n_level0": n0, "n_level1": int(len(X["level-1"])),
            "scores": {k: summary(v) for k, v in scores.items()}}


def filtering(fit: dict, sets: dict, v1: pd.DataFrame, args) -> dict:
    """Fig 4d-f on cs.AI papers up to --csai-until; compares with v1's own filtered set."""
    csai = ensure_doc_ids(pd.read_parquet(args.csai))
    dates = pd.to_datetime(csai["date_published"], utc=True)
    end = pd.Timestamp(args.csai_until, tz="UTC") + pd.Timedelta(days=1)
    csai = csai[dates < end].drop_duplicates("doc_id").sort_values("doc_id").reset_index(drop=True)
    s = F.score(fit["model"], embed(csai, args))
    write_scores(csai, s, args.out / "scores_csai_replication.parquet")
    af_scores = F.score(fit["model"], fit["X"]["AF"])
    G.fig4d_filter_scores({"cs.AI": s, "AF": af_scores}, args.out / "fig4d_csai_scores")
    admitted = csai[F.admit(s)]
    level0 = sets["level-0"]
    arxiv = pd.concat([level0, admitted[~admitted["doc_id"].isin(level0["doc_id"])]])
    years = pd.concat([pd.to_datetime(sets["AF"]["date_published"], utc=True).dt.year,
                       pd.to_datetime(arxiv["date_published"], utc=True).dt.year])
    groups = np.array(["AF"] * len(sets["AF"]) + ["arXiv"] * len(arxiv))
    years = years.to_numpy()
    lo = max(int(years.min()), FIG4E_YEAR_MIN)
    G.fig1a_articles_per_year(years, groups, args.out / "fig4e_articles_per_year", year_min=lo,
                              year_max=pd.Timestamp(args.csai_until).year,
                              reference=(pd.to_datetime(level0["date_published"], utc=True)
                                         .dt.year.to_numpy(), "arxiv level-0 only"))
    per_year = lambda y: {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}
    out = {"csai_until": args.csai_until, "n_csai": int(len(csai)),
           "n_admitted": int(len(admitted)),
           "paper_n_csai_filtered": F.PAPER_TARGETS["n_csai_filtered"],
           "csai_scores": summary(s),
           "fig4e": {"year_min": lo, "af_per_year": per_year(years[groups == "AF"]),
                     "arxiv_per_year": per_year(years[groups == "arXiv"]),
                     "level0_per_year": per_year(pd.to_datetime(level0["date_published"],
                                                                utc=True).dt.year)}}
    out["agreement_with_v1_csai_filtered"] = _agreement(admitted, csai, v1)
    pos = v1[(v1["paper_set"] == "csai_filtered") & (v1["alignment_text"] == "pos")]
    out["agreement_with_v1_pos"] = _agreement(admitted, csai, pos.assign(paper_set="csai_filtered"))
    if args.baseline.exists():
        out["fig4f"] = fig4f(admitted, sets, args)
    return out


FIG4E_YEAR_MIN = 2010


def _agreement(admitted: pd.DataFrame, csai: pd.DataFrame, v1: pd.DataFrame) -> dict:
    """Overlap of our admitted ids with the v1 dataset's classifier-added arXiv papers."""
    theirs = set(v1.loc[v1["paper_set"] == "csai_filtered", "doc_id"])
    scored = set(csai["doc_id"])
    ours = set(admitted["doc_id"])
    in_scope = theirs & scored
    return {"n_v1_csai_filtered": len(theirs), "n_v1_in_our_csai": len(in_scope),
            "n_ours_also_v1": len(ours & in_scope),
            "recall_of_v1": len(ours & in_scope) / len(in_scope) if in_scope else None,
            "precision_vs_v1": len(ours & in_scope) / len(ours) if ours else None}


def fig4f(admitted: pd.DataFrame, sets: dict, args) -> dict:
    """UMAP of the original analysis set plus admitted cs.AI papers (Fig 4f)."""
    from sklearn.metrics import adjusted_rand_score

    base = pd.read_parquet(args.baseline)
    v1 = pd.read_parquet(args.v1)
    orig = v1[v1["doc_id"].isin(base["doc_id"])].drop_duplicates("doc_id")
    orig = orig.merge(base[["doc_id", "cluster", "umap_x", "umap_y"]], on="doc_id")
    orig = orig.sort_values("doc_id").reset_index(drop=True)
    new = admitted[~admitted["doc_id"].isin(orig["doc_id"])].sort_values("doc_id")
    both = pd.concat([orig, new], ignore_index=True)
    X = embed(both, args)
    cache = F.StepCache(args.out / "cache", F.fingerprint(both["doc_id"].tolist(), X))
    coords = cache.array(f"umap_s{F.SEED}_n{F.UMAP_NEIGHBORS}", lambda: F.run_umap(X))
    labels = np.r_[orig["cluster"].to_numpy(), -np.ones(len(new), int)]
    G.fig4f_filtered_umap(coords, labels, args.out / "fig4f_umap_with_filtered",
                          orig[["umap_x", "umap_y"]].to_numpy(), orig["cluster"].to_numpy())
    # does adding the papers disrupt the clusters? re-cluster everything, compare on the originals
    km = cache.array(f"kmeans_k{F.K_CLUSTERS}_s{F.SEED}", lambda: F.kmeans(X).labels_)
    n0 = len(orig)
    ari = adjusted_rand_score(orig["cluster"].to_numpy(), km[:n0])
    added_share = {str(int(c)): round(float(np.mean(km[n0:] == c)), 4) for c in np.unique(km)}
    return {"n_original": int(n0), "n_added": int(len(new)), "baseline": F.repo_relative(args.baseline),
            "ari_original_docs": float(ari), "added_share_by_new_kmeans_cluster": added_share}


def score_candidates(model, paths: list[Path], args) -> dict:
    """Score arbitrary canonical parquets; writes scores_<stem>.parquet each."""
    out = {}
    for p in paths:
        df = ensure_doc_ids(pd.read_parquet(p)).drop_duplicates("doc_id").reset_index(drop=True)
        s = F.score(model, embed(df, args))
        write_scores(df, s, args.out / f"scores_{p.stem}.parquet")
        out[p.name] = summary(s)
        print(f"{p.name}: {out[p.name]}")
    return out


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    v1 = pd.read_parquet(args.v1)
    fit, sets = train(v1, args)
    joblib.dump(fit["model"], args.out / "model.joblib")
    metrics = evaluate(fit, sets, args)
    print(f"test AUC {metrics['test_auc']:.3f} (paper 0.75); scores {metrics['scores']}")
    if args.csai.exists():
        metrics["filtering"] = filtering(fit, sets, v1, args)
        print(f"filtering: {metrics['filtering']}")
    if args.score:
        metrics["candidates"] = score_candidates(fit["model"], args.score, args)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
