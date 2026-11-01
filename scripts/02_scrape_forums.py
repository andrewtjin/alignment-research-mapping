"""Scrape AF, LessWrong (AI tag) and EA Forum (AI safety tag) and build data/interim/forums_2026.parquet.

Usage (rerun until it prints "all forums complete"; each run resumes from the checkpoints):
    uv run python scripts/02_scrape_forums.py [--forum NAME ...] [--budget SECONDS] [--refresh-last]
    uv run python scripts/02_scrape_forums.py --build-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

from armap.scrape_forums import FORUMS, build_frame, scrape_forum, to_table

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "forums"
OUT = ROOT / "data" / "interim" / "forums_2026.parquet"
AF_SNAPSHOT = "2022-03-21"


def summarize(df, stats: dict) -> dict:
    """Counts reported in docs/data_forums.md."""
    years = df["date_published"].dt.year
    text = df["text"].fillna("")
    af = df[df["source"] == "alignmentforum"]
    return {
        "filter_stats": stats,
        "posts_per_source": {s: int(n) for s, n in df["source"].value_counts().items()},
        "posts_per_source_year": {
            s: {int(y): int(n) for y, n in years[g.index].value_counts().sort_index().items()}
            for s, g in df.groupby("source")
        },
        "af_posts_through_2022_03_21": int((af["date_published"].dt.strftime("%Y-%m-%d") <= AF_SNAPSHOT).sum()),
        "latest_post": df.groupby("source")["date_published"].max().astype(str).to_dict(),
        "earliest_post": df.groupby("source")["date_published"].min().astype(str).to_dict(),
        "empty_body": {s: int((text[g.index].str.strip() == "").sum()) for s, g in df.groupby("source")},
        "empty_body_rate": {s: round(float((text[g.index].str.strip() == "").mean()), 4) for s, g in df.groupby("source")},
        "duplicate_doc_ids": int(df["doc_id"].duplicated().sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--forum", action="append", choices=sorted(FORUMS), help="forum(s) to scrape (default: all)")
    ap.add_argument("--budget", type=float, default=480, help="stop starting new windows after this many seconds")
    ap.add_argument("--refresh-last", action="store_true", help="re-fetch the most recent month window")
    ap.add_argument("--build-only", action="store_true", help="skip scraping; build the parquet from checkpoints")
    args = ap.parse_args()

    if not args.build_only:
        deadline, done = time.monotonic() + args.budget, True
        for name in args.forum or list(FORUMS):
            done = scrape_forum(FORUMS[name], RAW, deadline, args.refresh_last) and done
        if not done:
            print("incomplete; rerun to resume")
            return 3
        if args.forum and set(args.forum) != set(FORUMS):
            print("selected forums complete")
            return 0
        print("all forums complete")

    df, stats = build_frame(RAW)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(df), OUT)
    summary = summarize(df, stats)
    (RAW / "_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"wrote {OUT} ({len(df)} rows)")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
