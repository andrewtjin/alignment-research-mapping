"""Combined 2022 + 2026 analysis set (PAPER_SPEC section 3).

The extended analysis set is the union of seven admission routes, deduplicated
in priority order:

    v1_af            v1 AF posts, non-event
    af_member_new    scraped AF posts not in v1 as AF posts, non-event
    v1_level0        the 602 v1 level-0 papers
    v1_classifier    v1 classifier-added papers with confidence_score >= 0.75
    stampy_curated   the StampyAI curated arXiv list
    classifier_csai  paper classifier, score >= 0.75, over all cs.AI papers to the cutoff
    classifier_forum AI-tagged LW (v1 and scraped) and EA posts, not AF, non-event, score >= 0.75

Documents are identified by forum post id (LW and AF share ids) and
version-stripped arXiv id. Where a v1 record exists it is the record kept
(``in_v1=True``, ``corpus='v1_2022'``), whichever route admitted it.
EA Forum crossposts of a LessWrong/AF post in the candidate pool are dropped
in favour of the LW/AF copy. A crosspost is linked by ForumMagnum
(``crosspost_foreign_id``) or a manual one: the same normalized title as an
LW/AF pool post and either published within 7 days of it or with the same
text (``text_match``) at any distance in time.

Same-post records within LessWrong/AF (the v1 release holds some posts twice,
once under their LessWrong 2.0 id and once under the 24-hex id of the 2018
import of the old LessWrong / agent-foundations posts; a few posts were also
submitted twice) are reduced to one record by ``same_post``: equal normalized
titles, the same text (or a missing text and a shared author), and either
published within 14 days or a legacy-id record with a shared author; or equal
titles and a shared author within one day, whatever the texts. The
record kept is the one of the higher-priority route (then the v1 record).
Distinct posts that share a title (recurring threads, reposted calls) are
kept. Scraped posts whose author deleted them (title and text both the
"deleted" placeholder) carry no content and are dropped from the pools.

Embeddings: the fp32 SPECTER cache is used where it already has a document,
otherwise the fp16 cache (fp16 vs fp32 cosine > 0.999998); misses are
embedded in fp16.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from armap.embed import (EmbeddingCache, cache_dir_for, cache_keys, input_strings, load_model,
                         model_encoder, write_meta)
from armap.data_v1 import EVENT_TITLE
from armap.faithful import THRESHOLD

CUTOFF = "2026-10-31"
ROUTES = ["v1_af", "af_member_new", "v1_level0", "v1_classifier", "stampy_curated",
          "classifier_csai", "classifier_forum"]
CANONICAL = ["doc_id", "source", "corpus", "title", "abstract", "text", "authors",
             "date_published", "url", "arxiv_id", "categories", "citation_level", "tags", "af",
             "in_v1", "admission_route"]
EXTRA = ["admission_score", "paper_set", "confidence_score", "crosspost_foreign_id", "post_id"]
FORUM_SOURCES = ("alignmentforum", "lesswrong", "eaforum")
CROSSPOST_MAX_DAYS = 7
SAME_POST_MAX_DAYS = 14
# Same title and a shared author within a day: one post submitted twice, whatever the texts
# (the agent-foundations import holds "Desiderata for Normalizers" as two drafts 13 h apart).
RESUBMIT_MAX_DAYS = 1
# text_match: share of the shorter text's word 5-grams found in the longer one, and the
# 5-gram Jaccard index. Measured on the 2026 build: same-post pairs score >= 0.9 / >= 0.6;
# templated recurring threads and edited re-posts fall below one of the two.
TEXT_CONTAIN_MIN = 0.9
TEXT_JACCARD_MIN = 0.6
SHINGLE_N = 5
LEGACY_POST_ID = r"^[0-9a-f]{24}$"
DELETED_PLACEHOLDER = r"(?i)^\s*\[?deleted\]?\s*$"


def deleted_placeholder(df: pd.DataFrame) -> pd.Series:
    """Posts deleted by their author: the scrape keeps a "deleted" title, a "deleted" or
    empty text and nothing else."""
    title = df["title"].fillna("").str.match(DELETED_PLACEHOLDER)
    text = df["text"].fillna("")
    return title & (text.str.match(DELETED_PLACEHOLDER) | (text.str.strip() == ""))


def norm_title(title) -> str:
    """Title key for crosspost matching: NFKC, lowercase, letters and digits only.

    Punctuation and whitespace are dropped, so "AISN #64" / "AISN#64", "human level" /
    "human-level" and a title with or without a trailing "?" share a key."""
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", "" if title is None else str(title)).lower()
    return re.sub(r"[\W_]+", "", text)


def shingles(text, n: int = SHINGLE_N) -> set:
    """Word n-grams (lowercased) of a text; empty for missing or very short texts."""
    import re

    if not isinstance(text, str):
        return set()
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def text_match(a, b) -> bool | None:
    """True when two texts are the same piece (see TEXT_CONTAIN_MIN / TEXT_JACCARD_MIN);
    None when either has no word 5-grams to compare."""
    sa, sb = (a if isinstance(a, set) else shingles(a)), (b if isinstance(b, set) else shingles(b))
    if not sa or not sb:
        return None
    inter = len(sa & sb)
    return (inter / min(len(sa), len(sb)) >= TEXT_CONTAIN_MIN
            and inter / len(sa | sb) >= TEXT_JACCARD_MIN)


def _author_keys(cell) -> set:
    from armap.faithful import as_list, normalize_author

    return {normalize_author(a) for a in as_list(cell)} - {""}


def same_post(a, b, max_days: float = SAME_POST_MAX_DAYS) -> bool:
    """Whether two forum records (title, text, authors, date_published, post_id) are one post."""
    import re

    t = norm_title(a["title"])
    if not t or t != norm_title(b["title"]):
        return False
    shared = bool(_author_keys(a["authors"]) & _author_keys(b["authors"]))
    days = abs((pd.Timestamp(a["date_published"]) - pd.Timestamp(b["date_published"]))
               / pd.Timedelta(days=1))
    if shared and days <= RESUBMIT_MAX_DAYS:
        return True  # the author submitted the post twice in a day (texts may be two drafts)
    m = text_match(a["text"], b["text"])
    if not (shared if m is None else m):
        return False
    legacy = any(re.match(LEGACY_POST_ID, str(r["post_id"] or "")) for r in (a, b))
    return days <= max_days or (legacy and shared)


def same_post_duplicates(df: pd.DataFrame) -> list[str]:
    """doc_ids of LW/AF records that repeat a higher-ranked record of the same post.

    Rows are ranked by their order in ``df`` (callers sort by route priority first)."""
    forum = df[df["source"].isin(["alignmentforum", "lesswrong"])]
    t = forum["title"].map(norm_title)
    multi = forum[t.duplicated(keep=False) & (t != "")]
    drop = []
    for _, g in multi.groupby(t[multi.index], sort=False):
        kept = []
        for _, row in g.iterrows():
            if any(same_post(k, row) for k in kept):
                drop.append(row["doc_id"])
            else:
                kept.append(row)
    return drop


def text_crossposts(ea: pd.DataFrame, lwaf: pd.DataFrame) -> set:
    """Post ids of EA rows whose normalized title and text equal those of an LW/AF row,
    however far apart in time (manual crossposts published more than a week apart)."""
    a = pd.DataFrame({"post_id": ea["post_id"].to_numpy(), "t": ea["title"].map(norm_title),
                      "x": ea["text"].to_numpy()})
    b = pd.DataFrame({"t": lwaf["title"].map(norm_title), "x2": lwaf["text"].to_numpy()})
    a, b = a[a["t"] != ""], b[b["t"] != ""]
    m = a.merge(b, on="t")
    hit = [bool(text_match(x, y)) for x, y in zip(m["x"], m["x2"])]
    return set(m.loc[hit, "post_id"])


def title_crossposts(ea: pd.DataFrame, lwaf: pd.DataFrame,
                     max_days: float = CROSSPOST_MAX_DAYS) -> set:
    """Post ids of EA rows whose normalized title equals that of an LW/AF row published
    within ``max_days`` of it (crossposts without a ForumMagnum crosspost link)."""
    a = pd.DataFrame({"post_id": ea["post_id"].to_numpy(), "t": ea["title"].map(norm_title),
                      "d": pd.to_datetime(ea["date_published"], utc=True).to_numpy()})
    b = pd.DataFrame({"t": lwaf["title"].map(norm_title),
                      "d2": pd.to_datetime(lwaf["date_published"], utc=True).to_numpy()})
    a, b = a[a["t"] != ""], b[b["t"] != ""]
    m = a.merge(b, on="t")
    close = (m["d"] - m["d2"]).abs() <= pd.Timedelta(days=max_days)
    return set(m.loc[close, "post_id"])


def cutoff_end(cutoff: str = CUTOFF) -> pd.Timestamp:
    """Exclusive end of the cutoff day (UTC)."""
    return pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)


def strip_version(arxiv_id) -> str:
    """Version-stripped arXiv id."""
    return pd.Series([arxiv_id]).astype(str).str.strip().str.replace(r"v\d+$", "", regex=True)[0]


def post_id(doc_id: pd.Series) -> pd.Series:
    """Forum post id from 'af:<id>' / 'lw:<id>' / 'eaf:<id>'."""
    return doc_id.astype(str).str.split(":", n=1).str[1]


def has_tag(tags, name: str) -> bool:
    """True when a tag list contains ``name`` (whitespace-insensitive)."""
    if tags is None or (isinstance(tags, float) and tags != tags):
        return False
    return any(str(t).strip() == name for t in tags)


# --------------------------------------------------------------------------- arXiv records

def arxiv_records(meta: pd.DataFrame, corpus: str = "scrape_2026",
                  url: pd.Series | None = None) -> pd.DataFrame:
    """Canonical rows from arXiv metadata (csai / arxiv_meta columns)."""
    ids = meta["arxiv_id"].astype(str).str.strip().str.replace(r"v\d+$", "", regex=True)
    out = pd.DataFrame({
        "doc_id": "arxiv:" + ids,
        "source": "arxiv",
        "corpus": corpus,
        "title": meta["title"].to_numpy(),
        "abstract": meta["abstract"].to_numpy(),
        "text": None,
        "authors": meta["authors"].to_numpy(),
        "date_published": pd.to_datetime(meta["date_published"], utc=True).to_numpy(),
        "url": (url.to_numpy() if url is not None else ("https://arxiv.org/abs/" + ids).to_numpy()),
        "arxiv_id": ids.to_numpy(),
        "categories": meta["categories"].to_numpy(),
        "citation_level": pd.array([pd.NA] * len(meta), dtype="Int64"),
        "tags": None,
        "af": pd.array([pd.NA] * len(meta), dtype="boolean"),
        "in_v1": False,
        "admission_route": None,
    })
    out["date_published"] = pd.to_datetime(out["date_published"], utc=True)
    return out.reset_index(drop=True)


def stampy_records(stampy: pd.DataFrame, arxiv_meta_path: Path) -> pd.DataFrame:
    """StampyAI curated ids with title/abstract/authors/date from arxiv_meta."""
    import pyarrow.dataset as ds

    ids = stampy["arxiv_id"].astype(str).str.replace(r"v\d+$", "", regex=True)
    table = ds.dataset(arxiv_meta_path).to_table(
        columns=["arxiv_id", "title", "abstract", "authors", "categories", "date_published"],
        filter=ds.field("arxiv_id").isin(sorted(set(ids))))
    meta = table.to_pandas().drop_duplicates("arxiv_id").set_index("arxiv_id")
    missing = sorted(set(ids) - set(meta.index))
    if missing:
        raise ValueError(f"{len(missing)} StampyAI ids are not in arxiv_meta: {missing[:5]}")
    meta = meta.loc[ids.to_numpy()].reset_index()
    return arxiv_records(meta, url=stampy["url"].reset_index(drop=True))


# --------------------------------------------------------------------------- candidate pools

def _canon(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical + extra columns (missing ones filled with nulls), in a fixed order."""
    out = df.copy()
    for col in CANONICAL + EXTRA:
        if col not in out:
            out[col] = None
    out = out[CANONICAL + EXTRA]
    out["citation_level"] = pd.array(out["citation_level"], dtype="Int64")
    out["af"] = pd.array(out["af"], dtype="boolean")
    out["in_v1"] = out["in_v1"].astype(bool)
    out["admission_score"] = pd.to_numeric(out["admission_score"], errors="coerce")
    out["confidence_score"] = pd.to_numeric(out["confidence_score"], errors="coerce")
    out["date_published"] = pd.to_datetime(out["date_published"], utc=True)
    for col in ("doc_id", "source", "corpus", "title", "abstract", "text", "url", "arxiv_id",
                "admission_route", "paper_set", "crosspost_foreign_id", "post_id"):
        out[col] = out[col].astype(object).where(out[col].notna(), None)
    return out.reset_index(drop=True)


def candidate_pools(v1: pd.DataFrame, forums: pd.DataFrame, csai: pd.DataFrame,
                    stampy: pd.DataFrame, cutoff: str = CUTOFF) -> tuple[dict, dict]:
    """Every candidate record per pool, plus bookkeeping counts.

    Pools (canonical frames, one row per record):
      v1_af, scrape_af_new, v1_level0, v1_classifier, stampy, csai,
      v1_lw (AI-tagged, non-AF, non-event v1 LW), scrape_lw (all scraped LW),
      scrape_ea (all scraped EA), v1_arxiv_all (every v1 arXiv record, for the
      "v1 record wins" rule), af_v1_now_lw / lw_v1_now_af bookkeeping sets.
    """
    end = cutoff_end(cutoff)
    v1 = v1.copy()
    v1["post_id"] = np.where(v1["source"].isin(FORUM_SOURCES), post_id(v1["doc_id"]), None)
    # Events: v1's is_event (tag, title prefix or a forum URL under /events/; data_v1.is_event).
    v1["is_event"] = v1["is_event"].astype(bool)
    forums = forums.copy()
    forums["post_id"] = post_id(forums["doc_id"])
    forums = forums[pd.to_datetime(forums["date_published"], utc=True) < end]
    # Scraped events: the scrape drops isEvent / event-tagged posts; v1's title-prefix rule
    # ("[Event]", "[Weekly Event]") is applied here too.
    title_event = forums["title"].fillna("").str.match(EVENT_TITLE)
    n_title_event = int(title_event.sum())
    forums = forums[~title_event]
    deleted = deleted_placeholder(forums)
    n_deleted = int(deleted.sum())
    forums = forums[~deleted]

    v1_af_all = v1[v1["source"] == "alignmentforum"]
    v1_lw_all = v1[v1["source"] == "lesswrong"]
    s_af = forums[forums["source"] == "alignmentforum"]
    s_lw = forums[forums["source"] == "lesswrong"]
    s_ea = forums[forums["source"] == "eaforum"]

    v1_af_ids = set(v1_af_all["post_id"])
    v1_lw_ids = set(v1_lw_all["post_id"])
    s_af_ids = set(s_af["post_id"])
    s_lw_ids = set(s_lw["post_id"])

    # AF membership: v1 AF, or AF in the 2026 scrape. v1 LW posts that are AF posts in the
    # scrape are AF members; their v1 record is kept (and marked af=True).
    v1_af = v1_af_all[~v1_af_all["is_event"]].assign(af=True)
    v1_lw_now_af = v1_lw_all[v1_lw_all["post_id"].isin(s_af_ids) & ~v1_lw_all["is_event"]]
    af_new_scraped = s_af[~s_af["post_id"].isin(v1_af_ids | v1_lw_ids)]
    af_member_new = pd.concat([v1_lw_now_af.assign(af=True), af_new_scraped], ignore_index=True)

    is_af = v1_af_ids | s_af_ids
    # AI tag prefilter for v1 LW: the v1 tag list, or the post is in the scraped AI-tagged LW set.
    v1_lw_tag = v1_lw_all["tags"].apply(lambda t: has_tag(t, "AI"))
    v1_lw_inscrape = v1_lw_all["post_id"].isin(s_lw_ids)
    v1_lw = v1_lw_all[(v1_lw_tag | v1_lw_inscrape) & ~v1_lw_all["is_event"]
                      & ~v1_lw_all["post_id"].isin(is_af)]
    scrape_lw = s_lw[~s_lw["post_id"].isin(is_af)]

    # EA crossposts of an LW/AF post that is in the candidate pool keep the LW/AF copy.
    lwaf_pool_ids = set(v1_af["post_id"]) | set(af_member_new["post_id"]) | set(v1_lw["post_id"]) \
        | set(scrape_lw["post_id"])
    lwaf_rows = pd.concat([s_af, s_lw])
    ea_ids_named_by_lwaf = set(lwaf_rows.loc[lwaf_rows["post_id"].isin(lwaf_pool_ids),
                                             "crosspost_foreign_id"].dropna())
    ea_dup_linked = (s_ea["crosspost_foreign_id"].isin(lwaf_pool_ids)
                     | s_ea["post_id"].isin(ea_ids_named_by_lwaf))
    # Manual crossposts (the author posted the same piece on both forums, so ForumMagnum
    # records no crosspost link): same normalized title as an LW/AF pool post, published
    # within CROSSPOST_MAX_DAYS of it or with the same text.
    lwaf_pool = pd.concat([f[["post_id", "title", "text", "date_published"]]
                           for f in (v1_af, af_member_new, v1_lw, scrape_lw)], ignore_index=True)
    ea_dup_title = s_ea["post_id"].isin(title_crossposts(s_ea, lwaf_pool))
    ea_dup_text = s_ea["post_id"].isin(text_crossposts(s_ea, lwaf_pool))
    ea_dup = ea_dup_linked | ea_dup_title | ea_dup_text

    arx = v1[v1["source"] == "arxiv"]
    level0 = arx[arx["paper_set"] == "arxiv_level0"]
    v1_cls = arx[(arx["citation_level"] == 0) & (arx["paper_set"] != "arxiv_level0")
                 & (arx["confidence_score"] >= THRESHOLD)]
    csai_rec = arxiv_records(csai[pd.to_datetime(csai["date_published"], utc=True) < end])
    csai_rec = csai_rec.drop_duplicates("doc_id")

    pools = {
        "v1_af": v1_af, "af_member_new": af_member_new,
        "v1_level0": level0, "v1_classifier": v1_cls, "stampy": stampy, "csai": csai_rec,
        "v1_lw": v1_lw, "scrape_lw": scrape_lw, "scrape_ea": s_ea.assign(crosspost_dup=ea_dup.to_numpy()),
        "v1_arxiv_all": arx, "v1_forum_ids": v1_af_ids | v1_lw_ids,
    }
    info = {
        "v1_af_all": int(len(v1_af_all)), "v1_af_events": int(v1_af_all["is_event"].sum()),
        "scraped_af": int(len(s_af)), "scraped_af_in_v1_af": int(s_af["post_id"].isin(v1_af_ids).sum()),
        "scraped_af_in_v1_lw": int(s_af["post_id"].isin(v1_lw_ids).sum()),
        "v1_lw_now_af_kept_v1_record": int(len(v1_lw_now_af)),
        "af_member_new_scraped_records": int(len(af_new_scraped)),
        "v1_lw_ai_tag_v1": int(v1_lw_tag.sum()), "v1_lw_in_scraped_ai_set": int(v1_lw_inscrape.sum()),
        "v1_lw_ai_candidates": int(len(v1_lw)),
        "scraped_lw": int(len(s_lw)), "scraped_lw_in_v1_lw": int(s_lw["post_id"].isin(v1_lw_ids).sum()),
        "scraped_lw_in_v1_af": int(s_lw["post_id"].isin(v1_af_ids).sum()),
        "scraped_ea": int(len(s_ea)), "scraped_ea_crosspost_dup_of_lwaf": int(ea_dup.sum()),
        "scraped_ea_crosspost_dup_linked": int(ea_dup_linked.sum()),
        "scraped_ea_crosspost_dup_title_only": int((ea_dup_title & ~ea_dup_linked).sum()),
        "scraped_ea_crosspost_dup_text_only": int((ea_dup_text & ~ea_dup_title & ~ea_dup_linked).sum()),
        "scraped_forum_events_by_title_prefix": n_title_event,
        "scraped_forum_deleted_placeholders": n_deleted,
        "v1_level0": int(len(level0)), "v1_classifier_ge_075": int(len(v1_cls)),
        "v1_classifier_below_075": int(((arx["citation_level"] == 0) & (arx["paper_set"] != "arxiv_level0")
                                        & (arx["confidence_score"] < THRESHOLD)).sum()),
        "csai_to_cutoff": int(len(csai_rec)), "stampy": int(len(stampy)),
    }
    return pools, info


# --------------------------------------------------------------------------- embeddings

class BudgetExceeded(RuntimeError):
    """Raised when an embedding run hits its time budget (rerun to resume)."""


class HybridEmbeddings:
    """fp32 cache first, fp16 cache second; misses are embedded in fp16."""

    def __init__(self, cache_root: Path | str, batch_size: int = 64, checkpoint: int = 4096,
                 log: Callable[[str], None] | None = print):
        self.c32 = EmbeddingCache(cache_dir_for(cache_root, fp16=False))
        self.c16 = EmbeddingCache(cache_dir_for(cache_root, fp16=True))
        self.batch_size, self.checkpoint, self.log = batch_size, checkpoint, log or (lambda *_: None)
        self._encoder = None

    def keys(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        inputs = input_strings(df)
        return cache_keys(df["doc_id"].astype(str).tolist(), inputs), inputs

    def missing(self, df: pd.DataFrame) -> int:
        keys, _ = self.keys(df)
        return sum(1 for k in set(keys) if k not in self.c32 and k not in self.c16)

    def encoder(self):
        if self._encoder is None:
            self._encoder = model_encoder(load_model("cuda", fp16=True), self.batch_size)
            write_meta(self.c16.dir, True, self.batch_size)
        return self._encoder

    def ensure(self, df: pd.DataFrame, deadline: float | None = None, name: str = "") -> None:
        """Embed every miss of ``df`` into the fp16 cache, checkpointing; raises on deadline."""
        keys, inputs = self.keys(df)
        first = {}
        for i, k in enumerate(keys):
            if k not in self.c32 and k not in self.c16 and k not in first:
                first[k] = i
        todo = sorted(first.values())
        if not todo:
            return
        self.log(f"[{name}] {len(todo)} docs to embed (fp16)")
        t0 = time.time()
        for start in range(0, len(todo), self.checkpoint):
            if deadline is not None and time.time() > deadline:
                raise BudgetExceeded(f"[{name}] budget reached after {start} of {len(todo)}")
            idx = todo[start:start + self.checkpoint]
            vecs = self.encoder()([inputs[i] for i in idx])
            self.c16.add([keys[i] for i in idx], vecs)
            done = min(start + self.checkpoint, len(todo))
            self.log(f"[{name}] embedded {done}/{len(todo)} ({done / (time.time() - t0):.0f} docs/s)")

    def get(self, df: pd.DataFrame) -> np.ndarray:
        """Vectors aligned with df rows (fp32 where cached, else fp16-computed)."""
        keys, _ = self.keys(df)
        out = np.empty((len(keys), 768), dtype=np.float32)
        in32 = np.array([k in self.c32 for k in keys], dtype=bool)
        if in32.any():
            out[in32] = self.c32.get([k for k, m in zip(keys, in32) if m])
        if (~in32).any():
            out[~in32] = self.c16.get([k for k, m in zip(keys, in32) if not m])
        return out

    def precision_counts(self, df: pd.DataFrame) -> dict:
        keys, _ = self.keys(df)
        n32 = sum(k in self.c32 for k in keys)
        return {"fp32": int(n32), "fp16": int(len(keys) - n32)}


def fp16_check(emb: HybridEmbeddings, df: pd.DataFrame, model, n: int = 256,
               seed: int = 42) -> dict:
    """Cosine and classifier-score difference between fp16 and cached fp32 on n docs."""
    from armap.embed import cosine_rows
    from armap.faithful import score

    keys, inputs = emb.keys(df)
    have = [i for i, k in enumerate(keys) if k in emb.c32]
    if not have:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(have, min(n, len(have)), replace=False).tolist())
    v32 = emb.c32.get([keys[i] for i in idx])
    v16 = emb.encoder()([inputs[i] for i in idx])
    cos = cosine_rows(v32, v16)
    ds = np.abs(score(model, v32) - score(model, v16))
    return {"n": len(idx), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean()),
            "max_abs_score_diff": float(ds.max()), "mean_abs_score_diff": float(ds.mean())}


# --------------------------------------------------------------------------- assembly

def _route_rows(frame: pd.DataFrame, route: str, key: pd.Series) -> pd.DataFrame:
    return frame.assign(admission_route=route, _key=key.to_numpy())


def _forum_key(df: pd.DataFrame) -> pd.Series:
    return "post:" + df["post_id"].astype(str)


def _arxiv_key(df: pd.DataFrame) -> pd.Series:
    ids = df["arxiv_id"].astype(str).str.replace(r"v\d+$", "", regex=True)
    return "arxiv:" + ids


def assemble(pools: dict, scores: dict[str, pd.DataFrame], threshold: float = THRESHOLD,
             cutoff: str = CUTOFF) -> tuple[pd.DataFrame, dict]:
    """Admit by route in priority order, dedup by post id / arXiv id, keep v1 records.

    ``scores[pool]`` has doc_id and score for pools csai, v1_lw, scrape_lw, scrape_ea.
    """
    def scored(pool):
        s = scores[pool].set_index("doc_id")["score"]
        df = pools[pool].copy()
        df["admission_score"] = df["doc_id"].map(s).to_numpy()
        return df

    csai = scored("csai")
    csai_adm = csai[csai["admission_score"] >= threshold]
    lw1 = scored("v1_lw")
    lw2 = scored("scrape_lw")
    ea = scored("scrape_ea")
    # v1 records win: a scraped LW post whose id is in v1 (as LW or AF) is represented by the
    # v1 record (in v1_lw if it qualifies there, otherwise not admitted through this route).
    lw2_new = lw2[~lw2["post_id"].isin(pools["v1_forum_ids"])]
    forum = pd.concat([lw1, lw2_new, ea[~ea["crosspost_dup"].astype(bool)]], ignore_index=True)
    forum_adm = forum[forum["admission_score"] >= threshold]

    stampy = pools["stampy"]
    ordered = [
        _route_rows(pools["v1_af"], "v1_af", _forum_key(pools["v1_af"])),
        _route_rows(pools["af_member_new"], "af_member_new", _forum_key(pools["af_member_new"])),
        _route_rows(pools["v1_level0"], "v1_level0", _arxiv_key(pools["v1_level0"])),
        _route_rows(pools["v1_classifier"], "v1_classifier", _arxiv_key(pools["v1_classifier"])),
        _route_rows(stampy, "stampy_curated", _arxiv_key(stampy)),
        _route_rows(csai_adm, "classifier_csai", _arxiv_key(csai_adm)),
        _route_rows(forum_adm, "classifier_forum", _forum_key(forum_adm)),
    ]
    raw_counts = {r: int(len(f)) for r, f in zip(ROUTES, ordered)}
    allrows = pd.concat(ordered, ignore_index=True)
    allrows["_prio"] = allrows["admission_route"].map({r: i for i, r in enumerate(ROUTES)})
    allrows = allrows.sort_values(["_prio"], kind="stable")
    kept = allrows.drop_duplicates("_key", keep="first")

    # v1 records win: arXiv documents admitted by a non-v1 route but present in v1 take the v1 record.
    v1_arx = pools["v1_arxiv_all"].copy()
    v1_arx["_key"] = _arxiv_key(v1_arx).to_numpy()
    v1_arx = v1_arx.drop_duplicates("_key").set_index("_key")
    swap = kept["_key"].isin(v1_arx.index) & ~kept["in_v1"].astype(bool)
    swapped = []
    for _, row in kept[swap].iterrows():
        rec = v1_arx.loc[row["_key"]].copy()
        rec["admission_route"] = row["admission_route"]
        rec["admission_score"] = row["admission_score"]
        rec["_key"] = row["_key"]
        rec["_prio"] = row["_prio"]
        swapped.append(rec)
    if swapped:
        kept = pd.concat([kept[~swap], pd.DataFrame(swapped)], ignore_index=True)
    # one record per post within LW/AF: higher-priority route first, then the v1 record
    kept = kept.assign(_v1=~kept["in_v1"].astype(bool)).sort_values(["_prio", "_v1", "doc_id"],
                                                                    kind="stable")
    same = same_post_duplicates(kept)
    same_routes = kept.loc[kept["doc_id"].isin(same), "admission_route"].value_counts()
    kept = kept[~kept["doc_id"].isin(same)].drop(columns="_v1")
    end = cutoff_end(cutoff)
    dates = pd.to_datetime(kept["date_published"], utc=True)
    n_after = int((dates >= end).sum())
    n_nodate = int(dates.isna().sum())
    kept = kept[dates < end]
    kept = kept.sort_values(["_prio", "doc_id"], kind="stable")
    if kept["doc_id"].duplicated().any():
        raise AssertionError("duplicate doc_id after dedup")
    out = _canon(kept)
    info = {"route_candidates_before_dedup": raw_counts,
            "arxiv_swapped_to_v1_record": int(swap.sum()),
            "lwaf_same_post_records_dropped": int(len(same)),
            "lwaf_same_post_dropped_by_route": {str(k): int(v) for k, v in same_routes.items()},
            "dropped_after_cutoff": n_after, "dropped_no_date": n_nodate,
            "classifier_forum_candidates": {
                "v1_lw": int(len(lw1)), "scrape_lw_not_in_v1": int(len(lw2_new)),
                "scrape_ea_not_crosspost": int((~ea["crosspost_dup"].astype(bool)).sum())},
            "ea_crosspost_dups_scoring_ge_threshold": int(
                (ea["crosspost_dup"].astype(bool) & (ea["admission_score"] >= threshold)).sum())}
    return out, info


def score_summary(scores: Sequence[float], threshold: float = THRESHOLD) -> dict:
    """n, mean, quartiles, admitted fraction and a 10-bin histogram of a score vector."""
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return {"n": 0}
    hist, _ = np.histogram(s, bins=np.linspace(0, 1, 11))
    return {"n": int(s.size), "mean": round(float(s.mean()), 4),
            "q25": round(float(np.quantile(s, 0.25)), 4), "median": round(float(np.median(s)), 4),
            "q75": round(float(np.quantile(s, 0.75)), 4),
            "n_admitted": int((s >= threshold).sum()),
            "frac_admitted": round(float((s >= threshold).mean()), 4),
            "hist_10bins": hist.astype(int).tolist()}


def counts_report(df: pd.DataFrame) -> dict:
    """Counts per route, source, corpus and year (and route x year) of the analysis set."""
    years = pd.to_datetime(df["date_published"], utc=True).dt.year
    def vc(s):
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}
    route_year = pd.crosstab(df["admission_route"], years)
    source_year = pd.crosstab(df["source"], years)
    return {
        "n": int(len(df)),
        "by_route": {r: int((df["admission_route"] == r).sum()) for r in ROUTES},
        "by_source": vc(df["source"]), "by_corpus": vc(df["corpus"]),
        "in_v1": int(df["in_v1"].sum()),
        "by_year": vc(years),
        "route_by_year": {r: {str(int(y)): int(v) for y, v in row.items() if v}
                          for r, row in route_year.iterrows()},
        "source_by_year": {s: {str(int(y)): int(v) for y, v in row.items() if v}
                           for s, row in source_year.iterrows()},
    }
