"""SPECTER embeddings with an append-only disk cache.

Cache entries are keyed by ``doc_id`` plus the sha1 of the exact input string,
so a changed title/abstract re-embeds and a grown corpus embeds only new docs.
Each run appends shard files (``shard_*.npz``) written atomically every
``checkpoint`` documents, which makes long embedding jobs resumable.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from armap.text import doc_abstract, specter_input

MODEL_NAME = "sentence-transformers/allenai-specter"
SEP_TOKEN = "[SEP]"
DEFAULT_CACHE_ROOT = Path("data/interim/embeddings")
DIM = 768

Encoder = Callable[[list[str]], np.ndarray]


def input_strings(df: pd.DataFrame, sep_token: str = SEP_TOKEN) -> list[str]:
    """Build SPECTER inputs (title + sep + abstract-or-forum-rule) for a canonical frame."""
    abstracts = df["abstract"] if "abstract" in df else pd.Series([None] * len(df), index=df.index)
    texts = df["text"] if "text" in df else pd.Series([None] * len(df), index=df.index)
    return [
        specter_input(t, doc_abstract(a, x), sep_token)
        for t, a, x in zip(df["title"], abstracts, texts)
    ]


def ensure_doc_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical ``doc_id`` (and ``source``) to an arXiv metadata frame that lacks them.

    arXiv metadata parquets keyed only by ``arxiv_id`` get ``arxiv:<id-no-version>``
    (PAPER_SPEC section 4). Frames that already have ``doc_id`` are returned unchanged.
    """
    if "doc_id" in df.columns:
        return df
    if "arxiv_id" not in df.columns:
        raise KeyError("frame has neither doc_id nor arxiv_id")
    ids = df["arxiv_id"].astype(str).str.strip().str.replace(r"v\d+$", "", regex=True)
    out = df.assign(doc_id="arxiv:" + ids)
    if "source" not in out.columns:
        out = out.assign(source="arxiv")
    return out


def sha1(text: str) -> str:
    """Hex sha1 of a UTF-8 string."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def cache_keys(doc_ids: Sequence[str], inputs: Sequence[str]) -> list[str]:
    """Cache key per document: '<doc_id>|<sha1(input)>'."""
    return [f"{d}|{sha1(s)}" for d, s in zip(doc_ids, inputs)]


def cache_dir_for(root: Path | str = DEFAULT_CACHE_ROOT, fp16: bool = False) -> Path:
    """Per-model, per-precision cache directory."""
    tag = MODEL_NAME.split("/")[-1] + ("-fp16" if fp16 else "-fp32")
    return Path(root) / tag


class EmbeddingCache:
    """Append-only key -> vector store made of npz shards."""

    def __init__(self, directory: Path | str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, tuple[int, int]] = {}
        self._blocks: list[np.ndarray] = []
        self._load()

    def _load(self) -> None:
        for path in sorted(self.dir.glob("shard_*.npz")):
            with np.load(path, allow_pickle=False) as z:
                keys, vecs = z["keys"], z["vecs"].astype(np.float32)
            block = len(self._blocks)
            self._blocks.append(vecs)
            for row, key in enumerate(keys.tolist()):
                self._index[key] = (block, row)

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def get(self, keys: Sequence[str]) -> np.ndarray:
        """Stack cached vectors for keys (all must be present)."""
        out = np.empty((len(keys), self._dim()), dtype=np.float32)
        for i, key in enumerate(keys):
            block, row = self._index[key]
            out[i] = self._blocks[block][row]
        return out

    def _dim(self) -> int:
        return self._blocks[0].shape[1] if self._blocks else DIM

    def add(self, keys: Sequence[str], vecs: np.ndarray) -> Path:
        """Write one shard atomically and index it."""
        vecs = np.asarray(vecs, dtype=np.float32)
        name = f"shard_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}_{len(self._blocks):05d}.npz"
        final = self.dir / name
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, keys=np.asarray(list(keys), dtype=str), vecs=vecs)
        os.replace(tmp, final)
        block = len(self._blocks)
        self._blocks.append(vecs)
        for row, key in enumerate(keys):
            self._index[key] = (block, row)
        return final


def load_model(device: str = "cuda", fp16: bool = False, attn_implementation: str = "eager"):
    """Load SPECTER through sentence-transformers.

    Eager attention is the default: torch's SDPA dispatch probes cuDNN, and the
    cuDNN 9 dispatcher bundled with the Windows torch 2.11+cu128 wheel aborts the
    process ("Cannot load symbol cudnnGetVersion"). Eager attention is the same
    computation (cosine 1.0 against CPU SDPA on a probe batch).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device=device,
                                model_kwargs={"attn_implementation": attn_implementation})
    if fp16:
        model = model.half()
    return model


def model_encoder(model, batch_size: int = 64) -> Encoder:
    """Wrap a SentenceTransformer as a list[str] -> (n, 768) float32 function."""

    def encode(texts: list[str]) -> np.ndarray:
        vecs = model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    return encode


def embed_with_cache(
    doc_ids: Sequence[str],
    inputs: Sequence[str],
    cache: EmbeddingCache,
    encoder: Encoder | None,
    checkpoint: int = 4096,
    log: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Return vectors aligned with doc_ids, encoding only cache misses.

    With ``encoder=None`` a miss raises KeyError instead of encoding.
    """
    keys = cache_keys(doc_ids, inputs)
    missing = sorted({k: i for i, k in enumerate(keys) if k not in cache}.values())
    if missing and encoder is None:
        raise KeyError(f"{len(missing)} documents are not in the embedding cache")
    for start in range(0, len(missing), checkpoint):
        idx = missing[start : start + checkpoint]
        vecs = encoder([inputs[i] for i in idx])
        cache.add([keys[i] for i in idx], vecs)
        if log:
            log(f"embedded {min(start + checkpoint, len(missing))}/{len(missing)} new docs")
    return cache.get(keys)


def embed_frame(
    df: pd.DataFrame,
    cache_root: Path | str = DEFAULT_CACHE_ROOT,
    fp16: bool = False,
    batch_size: int = 64,
    device: str = "cuda",
    checkpoint: int = 4096,
    embed_missing: bool = True,
    log: Callable[[str], None] | None = print,
) -> np.ndarray:
    """Embed a canonical frame through the cache; loads the model only on misses."""
    inputs = input_strings(df)
    doc_ids = df["doc_id"].astype(str).tolist()
    cache = EmbeddingCache(cache_dir_for(cache_root, fp16))
    keys = cache_keys(doc_ids, inputs)
    n_missing = sum(k not in cache for k in set(keys))
    encoder = None
    if n_missing and embed_missing:
        if log:
            log(f"{n_missing} of {len(set(keys))} unique docs need embedding")
        encoder = model_encoder(load_model(device, fp16), batch_size)
        write_meta(cache.dir, fp16, batch_size)
    return embed_with_cache(doc_ids, inputs, cache, encoder, checkpoint, log)


def write_meta(directory: Path, fp16: bool, batch_size: int) -> None:
    """Record model and library versions next to the cache (first writer wins)."""
    path = Path(directory) / "meta.json"
    if path.exists():
        return
    import sentence_transformers
    import torch

    meta = {
        "model": MODEL_NAME,
        "precision": "fp16" if fp16 else "fp32",
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "batch_size": batch_size,
        "input": "title + [SEP] + (abstract or forum_abstract(text))",
    }
    path.write_text(json.dumps(meta, indent=2))


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two equally shaped matrices."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    num = (a * b).sum(axis=1)
    return num / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
