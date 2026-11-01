"""Build the extended (2022 + 2026) analysis set with admission routes (PAPER_SPEC section 3).

Scores every cs.AI paper to the cutoff and every AI-tagged, non-AF LessWrong
(v1 and scraped) and EA Forum post with the paper classifier trained by
scripts/30_classifier.py (outputs/faithful_2022/classifier/model.joblib), saves every score
to data/interim/scores/, admits at >= 0.75, deduplicates the seven routes in
priority order and writes data/interim/analysis_extended.parquet.

Embedding misses are computed in fp16 into the fp16 SPECTER cache, in
checkpoints of 4096. The run stops with exit code 3 when --budget seconds
are used up; rerun the same command to resume.

Usage:
    uv run python scripts/35_build_corpus.py [--budget 480] [--cutoff 2026-10-31]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from armap import corpus as C
from armap.faithful import THRESHOLD, repo_relative, score

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"

# Pools embedded (small first, cs.AI last) and pools scored.
EMBED_ORDER = ["v1_af", "af_member_new", "v1_level0", "v1_classifier", "v1_arxiv_all", "stampy",
               "v1_lw", "scrape_lw", "scrape_ea", "csai"]
SCORED = {  # pool -> used for admission?
    "csai": True, "v1_lw": True, "scrape_lw": True, "scrape_ea": True,
    "v1_af": False, "af_member_new": False, "v1_level0": False, "v1_classifier": False,
    "stampy": False,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=float, default=480, help="seconds of embedding per run")
    ap.add_argument("--cutoff", default=C.CUTOFF)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--model", type=Path,
                    default=ROOT / "outputs" / "faithful_2022" / "classifier" / "model.joblib")
    ap.add_argument("--cache-root", type=Path, default=INTERIM / "embeddings")
    ap.add_argument("--scores-dir", type=Path, default=INTERIM / "scores")
    ap.add_argument("--out", type=Path, default=INTERIM / "analysis_extended.parquet")
    ap.add_argument("--report", type=Path,
                    default=ROOT / "outputs" / "faithful_extended" / "corpus_report.json")
    return ap.parse_args()


def load_model(path: Path):
    """The classifier saved by 30_classifier.py (trained there if missing)."""
    if not path.exists():
        print(f"{path} missing; running scripts/30_classifier.py")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "30_classifier.py")], check=True,
                       cwd=ROOT)
    return joblib.load(path)


def score_frame(pool: str, df: pd.DataFrame, s: np.ndarray, threshold: float) -> pd.DataFrame:
    """doc_id, score, admitted + context columns for one pool."""
    out = pd.DataFrame({
        "doc_id": df["doc_id"].to_numpy(), "score": s.astype(np.float32),
        "admitted": s >= threshold, "pool": pool, "source": df["source"].to_numpy(),
        "year": pd.to_datetime(df["date_published"], utc=True).dt.year.to_numpy(),
        "in_v1": df["in_v1"].astype(bool).to_numpy(),
        "title": df["title"].to_numpy(),
    })
    if "crosspost_dup" in df:
        out["crosspost_dup"] = df["crosspost_dup"].astype(bool).to_numpy()
    return out


def admitted_by_year(sf: pd.DataFrame) -> dict:
    g = sf.groupby("year")["admitted"].agg(["size", "sum"])
    return {str(int(y)): {"n": int(r["size"]), "admitted": int(r["sum"])} for y, r in g.iterrows()}


def score_figure(scores: dict[str, pd.DataFrame], out_base: Path, threshold: float) -> None:
    """Histogram of classifier scores per pool (density), threshold marked."""
    from armap import figures as G

    G.set_style()
    import matplotlib.pyplot as plt

    names = [("csai", "cs.AI (all to 2026-10-31)"), ("v1_lw", "LW v1 (AI-tagged, non-AF)"),
             ("scrape_lw", "LW scraped (AI tag, non-AF)"), ("scrape_ea", "EA Forum (AI safety tag)"),
             ("v1_af", "AF v1 (reference)"), ("v1_level0", "level-0 (reference)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True)
    bins = np.linspace(0, 1, 21)
    for ax, (k, label) in zip(axes.ravel(), names):
        s = scores[k]["score"].to_numpy()
        ax.hist(s, bins=bins, color="#6F9CC6" if SCORED.get(k) else "#A6A6A6")
        ax.axvline(threshold, color="k", lw=0.8, ls="--")
        ax.set_title(f"{label}\nn={len(s):,}, admitted {np.mean(s >= threshold):.1%}")
        ax.set_xlabel("classifier score")
        ax.set_ylabel("# documents")
    fig.tight_layout()
    G.save(fig, out_base)


def main() -> int:
    args = parse_args()
    t0 = time.time()
    deadline = t0 + args.budget
    model = load_model(args.model)
    v1 = pd.read_parquet(INTERIM / "v1_docs.parquet")
    forums = pd.read_parquet(INTERIM / "forums_2026.parquet")
    csai = pd.read_parquet(INTERIM / "csai.parquet")
    stampy = C.stampy_records(pd.read_parquet(INTERIM / "stampy_arxiv_curated.parquet"),
                              INTERIM / "arxiv_meta.parquet")
    pools, info = C.candidate_pools(v1, forums, csai, stampy, args.cutoff)
    print("pools:", {k: len(v) for k, v in pools.items() if hasattr(v, "__len__")})
    print(f"loaded in {time.time() - t0:.0f} s")

    emb = C.HybridEmbeddings(args.cache_root)
    pending = {k: emb.missing(pools[k]) for k in EMBED_ORDER}
    print("to embed:", pending, "total", sum(pending.values()))
    try:
        for k in EMBED_ORDER:
            emb.ensure(pools[k], deadline, k)
    except C.BudgetExceeded as exc:
        left = {k: emb.missing(pools[k]) for k in EMBED_ORDER}
        print(f"{exc}; still to embed {sum(left.values())}: {left}. Rerun to resume.")
        return 3

    args.scores_dir.mkdir(parents=True, exist_ok=True)
    check_path = args.scores_dir / "fp16_check.json"
    if not check_path.exists():
        chk = C.fp16_check(emb, pools["csai"], model)
        check_path.write_text(json.dumps(chk, indent=2))
    fp16 = json.loads(check_path.read_text())
    print("fp16 check:", fp16)

    scores, summaries = {}, {}
    for pool, used in SCORED.items():
        df = pools[pool]
        s = score(model, emb.get(df))
        sf = score_frame(pool, df, s, args.threshold)
        sf.to_parquet(args.scores_dir / f"{pool}.parquet", index=False)
        scores[pool] = sf
        summaries[pool] = {**C.score_summary(s, args.threshold), "used_for_admission": used,
                           "embedding_precision": emb.precision_counts(df),
                           "by_year": admitted_by_year(sf)}
        print(f"{pool}: {C.score_summary(s, args.threshold)}")

    out, ainfo = C.assemble(pools, scores, args.threshold, args.cutoff)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    counts = C.counts_report(out)
    report = {"cutoff": args.cutoff, "threshold": args.threshold, "model": repo_relative(args.model),
              "pools": info, "assembly": ainfo, "counts": counts, "score_pools": summaries,
              "fp16_check": fp16, "embedding_precision_analysis_set": emb.precision_counts(out)}
    for path in (args.report, args.scores_dir / "build_report.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    score_figure(scores, args.report.parent / "corpus_scores", args.threshold)
    print(json.dumps({k: counts[k] for k in ("n", "by_route", "by_source", "by_corpus", "in_v1")},
                     indent=1))
    print(f"wrote {args.out} ({len(out)} docs) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
