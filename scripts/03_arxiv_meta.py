"""Step 03: arXiv metadata through the cutoff, plus cs.AI, quantum and StampyAI subsets.

Usage (stages are idempotent and resumable; re-run a stage until it exits 0):
    uv run python scripts/03_arxiv_meta.py snapshot   # download pinned HF snapshot
    uv run python scripts/03_arxiv_meta.py normalize  # snapshot shards -> schema
    uv run python scripts/03_arxiv_meta.py gap        # arXiv API harvest to the cutoff
    uv run python scripts/03_arxiv_meta.py build      # arxiv_meta + csai + quantum
    uv run python scripts/03_arxiv_meta.py stampy     # StampyAI curated arXiv list
    uv run python scripts/03_arxiv_meta.py report     # counts as JSON
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from armap import arxiv_meta as am

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "arxiv"
INTERIM = ROOT / "data" / "interim"
SNAP_DIR = RAW / "hf_snapshot"
NORM_DIR = RAW / "normalized"
GAP_DIR = RAW / "api_gap"
PIN = RAW / "snapshot_pin.json"
REPORT = RAW / "report.json"
GAP_MARGIN_DAYS = 3
GAP_UNTIL = "2026-10-31"


def pin() -> dict:
    """Read or create the snapshot revision pin."""
    if PIN.exists():
        return json.loads(PIN.read_text())
    sha, date = am.latest_revision()
    p = {"repo": am.HF_REPO, "revision": sha, "commit_date": date, "pinned_at": am.now_utc()}
    PIN.parent.mkdir(parents=True, exist_ok=True)
    PIN.write_text(json.dumps(p, indent=2))
    return p


def save_pin(p: dict) -> None:
    PIN.write_text(json.dumps(p, indent=2))


def raw_shards() -> list[Path]:
    return sorted((SNAP_DIR / "data").glob("train-*.parquet"))


def norm_shards() -> list[Path]:
    return sorted(NORM_DIR.glob("train-*.parquet"))


def col_max(paths: list[Path], col: str):
    """Max of one column over parquet files."""
    return max(pc.max(pq.read_table(p, columns=[col])[col]).as_py() for p in paths)


def cmd_snapshot(_):
    p = pin()
    files = am.download_snapshot(SNAP_DIR, p["revision"])
    print(f"snapshot done: {len(files)} shards at {p['revision']}")


def cmd_normalize(args):
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    srcs = raw_shards()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        ns = list(ex.map(am.normalize_shard, srcs, [NORM_DIR / s.name for s in srcs]))
    print(f"normalized {len(ns)} shards, {sum(ns)} rows")


def cmd_gap(args):
    p = pin()
    if "gap_from" not in p:
        mx = col_max(norm_shards(), "date_published")
        p["snapshot_max_date_published"] = mx.isoformat()
        p["snapshot_max_update_date"] = col_max(raw_shards(), "update_date").date().isoformat()
        p["gap_from"] = (mx - pd.Timedelta(days=GAP_MARGIN_DAYS)).date().isoformat()
        p["gap_until"] = GAP_UNTIL
        save_pin(p)
    done = am.harvest_api(GAP_DIR, p["gap_from"], p["gap_until"], args.budget)
    if done:
        cmd_sweep()
    print("gap done" if done else "gap incomplete: re-run")
    sys.exit(0 if done else 3)


def cmd_sweep():
    """Fill id holes in the yymm prefixes the gap touches (late-announced held papers)."""
    days = am.load_api_days(GAP_DIR)
    known = set(days["arxiv_id"])
    for sh in norm_shards():
        known.update(pq.read_table(sh, columns=["arxiv_id"])["arxiv_id"].to_pylist())
    prefixes = sorted({i[:4] for i in days["arxiv_id"] if re.match(r"^\d{4}\.\d{5}$", i)})
    n = am.sweep_ids(GAP_DIR, known, prefixes)
    print(f"id sweep: {n} papers over prefixes {prefixes}")


def cmd_build(_):
    p = pin()
    days = pd.date_range(p["gap_from"], p["gap_until"], freq="D")
    if any(not (GAP_DIR / f"day_{d:%Y-%m-%d}.jsonl").exists() for d in days):
        sys.exit("gap harvest incomplete; run the gap stage first")
    if not (GAP_DIR / am.SWEEP_FILE).exists():
        sys.exit("id sweep missing; run the gap stage first")
    INTERIM.mkdir(parents=True, exist_ok=True)
    gap = am.load_api_days(GAP_DIR)
    meta_p = INTERIM / "arxiv_meta.parquet"
    stats = am.build_meta(norm_shards(), gap, meta_p)
    (RAW / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"arxiv_meta: {stats}")
    meta = am.read_meta(meta_p)
    assert meta["arxiv_id"].is_unique, "duplicate arxiv ids"
    am.csai_subset(meta).to_parquet(INTERIM / "csai.parquet", index=False)
    am.quantum_baseline(meta).to_parquet(INTERIM / "quantum_baseline_2022.parquet", index=False)


def cmd_stampy(_):
    path = am.download_stampy(RAW / "stampy")
    df = am.load_stampy(path)
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(INTERIM / "stampy_arxiv_curated.parquet", index=False)
    print(f"stampy: {len(df)} rows, {df['arxiv_id'].notna().sum()} with ids")


def date_range(s: pd.Series) -> list[str]:
    return [str(s.min()), str(s.max())]


def cmd_report(_):
    meta = am.read_meta(INTERIM / "arxiv_meta.parquet",
                        columns=["arxiv_id", "abstract", "title", "date_published"])
    csai = pd.read_parquet(INTERIM / "csai.parquet", columns=["date_published"])
    q = pd.read_parquet(INTERIM / "quantum_baseline_2022.parquet", columns=["date_published"])
    st = pd.read_parquet(INTERIM / "stampy_arxiv_curated.parquet")
    st_ids = st["arxiv_id"].dropna()
    paper_era = pd.Timestamp("2022-06-05", tz="UTC")
    rep = {
        "snapshot": pin(),
        "meta_rows": len(meta),
        "meta_date_published_range": date_range(meta["date_published"]),
        "meta_null_date_published": int(meta["date_published"].isna().sum()),
        "meta_missing_abstract_rate": float(meta["abstract"].isna().mean()),
        "meta_missing_title": int(meta["title"].isna().sum()),
        "csai_rows": len(csai),
        "csai_upto_2022_06_04": int((csai["date_published"] < paper_era).sum()),
        "csai_per_year": {int(k): int(v) for k, v in
                          csai["date_published"].dt.year.value_counts().sort_index().items()},
        "quantum_rows": len(q),
        "quantum_date_range": date_range(q["date_published"]),
        "stampy_rows": len(st),
        "stampy_with_id": int(st_ids.size),
        "stampy_unique_ids": int(st_ids.nunique()),
        "stampy_ids_in_meta": int(st_ids.drop_duplicates().isin(set(meta["arxiv_id"])).sum()),
        "stampy_date_range": date_range(st["date_published"]),
    }
    REPORT.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


STAGES = {"snapshot": cmd_snapshot, "normalize": cmd_normalize, "gap": cmd_gap,
          "build": cmd_build, "stampy": cmd_stampy, "report": cmd_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--budget", type=float, default=460, help="seconds per gap chunk")
    ap.add_argument("--workers", type=int, default=6, help="processes for normalize")
    args = ap.parse_args()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
