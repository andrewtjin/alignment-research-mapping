"""Step 01: load the v1.0 alignment_texts.jsonl into the canonical schema and reproduce Table 1.

Usage: uv run python scripts/01_load_v1.py [--skip-sha]
Writes data/interim/v1_docs.parquet and outputs/faithful_2022/table1_counts.csv: the
paper's count per Table 1 row against the raw release count (our_count, diff), and the
deduplicated, non-event count the analysis uses (analysis_count).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from armap import data_v1 as dv  # noqa: E402

RAW = ROOT / "data" / "raw" / "v1_2022" / "alignment_texts.jsonl"
OUT = ROOT / "data" / "interim" / "v1_docs.parquet"
TABLE1 = ROOT / "outputs" / "faithful_2022" / "table1_counts.csv"
EXPECTED_SHA256 = "69ed8e90343b575c6452506d40b2f6d52eb722a62ac4d636314a573a1383cc20"


def check_raw(skip_sha: bool) -> None:
    """Fail unless the raw file is the complete, expected v1.0 download."""
    size = RAW.stat().st_size
    if size != dv.V1_BYTES:
        sys.exit(f"{RAW} is {size} bytes, expected {dv.V1_BYTES}; finish the download first")
    if not skip_sha and dv.file_sha256(RAW) != EXPECTED_SHA256:
        sys.exit(f"{RAW} sha256 mismatch")


def notes(df: pd.DataFrame, stats: dict) -> dict[str, str]:
    """Measured explanations for the Table 1 rows that differ or need context."""
    raw = stats["raw_by_source"]
    ev = dv.event_signals(df)
    af = df[df["source"] == "alignmentforum"]
    l0 = df[(df["source"] == "arxiv") & (df["citation_level"] == 0)]
    by_set = lambda s: l0.loc[l0["paper_set"] == s, "alignment_text"].value_counts(dropna=False).to_dict()
    n_set = lambda s: int((df["paper_set"] == s).sum())
    cs = l0.loc[l0["paper_set"] == "csai_filtered", "confidence_score"]
    return {
        "alignmentforum.org": f"our_count = raw v1 AF records; analysis_count = non-event after 1 exact duplicate "
                              f"(the 2022 main set's AF posts); "
                              f"af_2022 (<=2022-03-21, non-event) = {n_set('af_2022')}; "
                              f"{int((af['date_published'] >= dv.SNAPSHOT_END).sum())} AF posts dated after 2022-03-21; "
                              f"events: {ev['alignmentforum']}",
        "lesswrong.com": f"our_count = raw v1 LW records ({raw['lesswrong']}, 1 exact duplicate); "
                         f"analysis_count = lw_baseline (non-event); "
                         f"events: {ev['lesswrong']}; no AF post ids in LW",
        "arXiv AI alignment research (level-0)": f"citation_level=0 & confidence_score==1.0 (curated, unscored); "
                                                 f"alignment_text {by_set('arxiv_level0')}",
        "arXiv AI research (level-1)": "citation_level=1 (confidence_score=0, alignment_text=unlabeled); "
                                       "arXiv total 7010 (dedup) vs paper 707+1679+4621=7007",
        "arXiv.org/search/?query=quantum": "quantum baseline not shipped in v1.0; re-collected by 03_arxiv_meta.py, "
                                           "this row is filled by 20_faithful_2022.py",
        "arXiv.org/list/cs.AI (filtered)": f"citation_level=0 & 0<confidence_score<1 (classifier scores {cs.min():.4f}-{cs.max():.4f}, "
                                           f"{int((l0['confidence_score'] < 0.75).sum())} below 0.75); alignment_text {by_set('csai_filtered')}",
        "cold-takes.com": f"raw {raw.get('cold-takes.com')}; analysis_count without exact duplicates (blank title, same URL and text)",
        "alignment newsletter summaries": "no standalone records in v1.0; count = records carrying alignment_newsletter metadata",
        "pdf-only articles": "nonarxiv_papers + reports; 'manual' (1) would make 323",
        "lesswrong.com (Concepts Portal)": "records with no source field and greaterwrong.com URLs",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sha", action="store_true", help="skip the sha256 check (size is still checked)")
    args = ap.parse_args()
    check_raw(args.skip_sha)
    df, stats = dv.load_v1(RAW)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    t1 = dv.table1_counts(df, stats["raw_copies"])
    n = notes(df, stats)
    t1["note"] = [n.get(s, x if isinstance(x, str) else "") for s, x in zip(t1["source"], t1.get("note", [None] * len(t1)))]
    TABLE1.parent.mkdir(parents=True, exist_ok=True)
    t1[["source", "paper_count", "our_count", "diff", "analysis_count", "note"]].to_csv(TABLE1, index=False)
    stats["same_id_dropped_ids"] = stats.get("same_id_dropped_ids", [])[:12]
    stats["raw_copies"] = len(stats.get("raw_copies", {}))
    print(json.dumps(stats, indent=1, default=str))
    print(f"wrote {OUT} ({len(df)} rows) and {TABLE1}")


if __name__ == "__main__":
    main()
