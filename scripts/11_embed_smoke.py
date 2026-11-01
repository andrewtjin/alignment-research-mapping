"""GPU smoke test: embed synthetic docs end to end through a throwaway cache.

Measures throughput (docs/sec) at a given batch size, checks that a rerun hits
the cache, and compares fp16 against fp32 embeddings (cosine per document).

Usage:
    uv run python scripts/11_embed_smoke.py [--n 50] [--batch-size 64] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from armap import embed as E

WORDS = ("reward model agent policy alignment oversight interpretability corrigibility "
         "deceptive mesa optimizer value learning debate amplification safety robustness "
         "specification gaming inner outer objective preference human feedback").split()


def synthetic_docs(n: int, seed: int = 0) -> pd.DataFrame:
    """Canonical-schema frame of n random arXiv-like and forum-like docs."""
    rng = random.Random(seed)

    def sentence(k):
        return " ".join(rng.choice(WORDS) for _ in range(k)).capitalize() + "."

    rows = []
    for i in range(n):
        forum = i % 2 == 0
        body = "\n\n".join(" ".join(sentence(12) for _ in range(4)) for _ in range(6))
        rows.append({"doc_id": f"smoke:{i}", "title": sentence(8),
                     "abstract": None if forum else " ".join(sentence(15) for _ in range(10)),
                     "text": body if forum else None})
    return pd.DataFrame(rows)


def timed_encode(model, inputs, batch_size):
    """Encode once and return (vectors, seconds) with CUDA synchronised."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vecs = E.model_encoder(model, batch_size)(inputs)
    torch.cuda.synchronize()
    return vecs, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None, help="optional JSON result path")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    df = synthetic_docs(args.n)
    inputs = E.input_strings(df)
    ids = df["doc_id"].tolist()
    result = {"n_docs": args.n, "batch_size": args.batch_size,
              "gpu": torch.cuda.get_device_name(0)}
    with tempfile.TemporaryDirectory() as tmp:
        model = E.load_model("cuda", fp16=False)
        timed_encode(model, inputs[:8], args.batch_size)  # warm-up
        t0 = time.perf_counter()
        cache = E.EmbeddingCache(Path(tmp) / "fp32")
        v32 = E.embed_with_cache(ids, inputs, cache, E.model_encoder(model, args.batch_size))
        result["end_to_end_seconds"] = time.perf_counter() - t0
        result["end_to_end_docs_per_sec"] = args.n / result["end_to_end_seconds"]
        _, secs = timed_encode(model, inputs, args.batch_size)
        result["encode_only_docs_per_sec_fp32"] = args.n / secs

        reopened = E.EmbeddingCache(Path(tmp) / "fp32")
        t0 = time.perf_counter()
        again = E.embed_with_cache(ids, inputs, reopened, None)
        result["cache_rerun_seconds"] = time.perf_counter() - t0
        result["cache_rerun_identical"] = bool(np.array_equal(again, v32))

        model16 = E.load_model("cuda", fp16=True)
        timed_encode(model16, inputs[:8], args.batch_size)
        v16, secs16 = timed_encode(model16, inputs, args.batch_size)
        result["encode_only_docs_per_sec_fp16"] = args.n / secs16
        cos = E.cosine_rows(v32, v16)
        result["fp16_vs_fp32_cosine_min"] = float(cos.min())
        result["fp16_vs_fp32_cosine_mean"] = float(cos.mean())
        result["max_seq_length"] = int(model.max_seq_length)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
