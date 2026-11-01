"""Embed canonical parquet(s) with SPECTER into the disk cache.

Only documents whose (doc_id, sha1(input string)) is not cached are encoded.
A shard is written every --checkpoint docs, so an interrupted run resumes
where it stopped; rerun until it prints "all cached".

Usage:
    uv run python scripts/10_embed.py [PARQUET ...] [--paper-set af_2022 ...] [--fp16]
        [--batch-size 64] [--checkpoint 4096] [--max-docs N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from armap import embed as E

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
# arxiv_meta.parquet (all of arXiv, ~3.2M papers) is not a default: no step scores it.
DEFAULT_INPUTS = ["v1_docs.parquet", "forums_2026.parquet", "csai.parquet",
                  "quantum_baseline_2022.parquet"]
FP16_MIN_COSINE = 0.999


def load_inputs(paths: list[Path], paper_sets: list[str] | None) -> pd.DataFrame:
    """Concatenate the embedding-relevant columns of the given parquets."""
    cols = ["doc_id", "title", "abstract", "text"]
    frames = []
    for p in paths:
        df = E.ensure_doc_ids(pd.read_parquet(p))
        if paper_sets and "paper_set" in df:
            df = df[df["paper_set"].isin(paper_sets)]
        frames.append(df[[c for c in cols if c in df.columns]])
        print(f"{p.name}: {len(frames[-1])} docs")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def verify_fp16(df: pd.DataFrame, batch_size: int, n: int = 256) -> dict:
    """Cosine of fp16 vs fp32 embeddings on a fixed sample of real inputs."""
    sample = df.sample(min(n, len(df)), random_state=42)
    inputs = E.input_strings(sample)
    v32 = E.model_encoder(E.load_model("cuda", False), batch_size)(inputs)
    v16 = E.model_encoder(E.load_model("cuda", True), batch_size)(inputs)
    cos = E.cosine_rows(v32, v16)
    return {"n": len(inputs), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parquets", nargs="*", type=Path,
                    help="canonical parquet(s); default: every existing data/interim input")
    ap.add_argument("--paper-set", nargs="*", default=None, help="restrict v1 rows to these sets")
    ap.add_argument("--cache-root", type=Path, default=INTERIM / "embeddings")
    ap.add_argument("--fp16", action="store_true", help="half precision (verified vs fp32 first)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--checkpoint", type=int, default=4096)
    ap.add_argument("--max-docs", type=int, default=None, help="embed at most N new docs this run")
    args = ap.parse_args()

    paths = args.parquets or [INTERIM / n for n in DEFAULT_INPUTS if (INTERIM / n).exists()]
    if not paths:
        raise SystemExit("no input parquets found")
    df = load_inputs(paths, args.paper_set)
    cache = E.EmbeddingCache(E.cache_dir_for(args.cache_root, args.fp16))
    keys = E.cache_keys(df["doc_id"].astype(str).tolist(), E.input_strings(df))
    todo = df[[k not in cache for k in keys]]
    print(f"{len(df)} docs, {len(df) - len(todo)} cached, {len(todo)} to embed")
    if todo.empty:
        print("all cached")
        return 0
    if args.fp16:
        check_path = cache.dir / "fp16_check.json"
        if not check_path.exists():
            check = verify_fp16(df, args.batch_size)
            print(f"fp16 check: {check}")
            if check["min_cosine"] <= FP16_MIN_COSINE:
                raise SystemExit(f"fp16 rejected: min cosine {check['min_cosine']:.6f}")
            check_path.write_text(json.dumps(check, indent=2))
    if args.max_docs:
        todo = todo.iloc[: args.max_docs]
    E.embed_frame(todo, args.cache_root, args.fp16, args.batch_size,
                  checkpoint=args.checkpoint)
    fresh = E.EmbeddingCache(cache.dir)
    remaining = int(np.sum([k not in fresh for k in set(keys)]))
    print("all cached" if remaining == 0 else f"{remaining} docs still to embed; rerun")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
