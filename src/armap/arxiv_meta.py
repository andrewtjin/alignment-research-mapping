"""arXiv metadata: snapshot download, API gap harvest, normalization and subsets.

Route: the Hugging Face mirror of the Cornell/Kaggle arXiv metadata snapshot
(`librarian-bots/arxiv-metadata-snapshot`, weekly parquet), pinned to one commit,
plus a per-day arXiv API harvest by v1 submission date, from a few days before the
snapshot's newest record to the cutoff (OAI-PMH ListRecords was too slow; see
docs/data_arxiv.md), plus an id sweep that fetches papers announced after the
snapshot whose v1 predates the gap window (moderation holds).
"""

from __future__ import annotations

import ast
import email.utils
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

USER_AGENT = "armap-replication/0.1 (research replication; github.com/andrewtjin)"
HF_REPO = "librarian-bots/arxiv-metadata-snapshot"
API_URL = "https://export.arxiv.org/api/query"
STAMPY_REPO = "StampyAI/alignment-research-dataset"
STAMPY_REVISION = "f49f467a16f5126e984a53967203e94b82d1bd70"  # pinned main, 2023-11
CUTOFF = pd.Timestamp("2026-10-31 23:59:59", tz="UTC")
QUANTUM_BEFORE = pd.Timestamp("2022-06-01", tz="UTC")
QUANTUM_N = 1000

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "ax": "http://arxiv.org/schemas/atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
}

SCHEMA = pa.schema(
    [
        ("arxiv_id", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("categories", pa.list_(pa.string())),
        ("primary_category", pa.string()),
        ("date_published", pa.timestamp("us", tz="UTC")),
        ("date_updated", pa.timestamp("us", tz="UTC")),
        ("doi", pa.string()),
        ("journal_ref", pa.string()),
    ]
)

_VERSION_RE = re.compile(r"v\d+$")
_OLD_ID_RE = re.compile(r"^([a-z\-]+)(\.[A-Za-z\-]+)?/(\d{7})$")
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------- normalization


def normalize_id(raw: str | None) -> str | None:
    """Version-stripped canonical arXiv id; old-style ids drop the subject class."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = re.sub(r"^(arxiv:|https?://arxiv\.org/(abs|pdf)/)", "", s, flags=re.I)
    s = s.removesuffix(".pdf")
    s = _VERSION_RE.sub("", s)
    m = _OLD_ID_RE.match(s)
    if m:
        return f"{m.group(1)}/{m.group(3)}"
    return s or None


def clean_text(s: str | None) -> str | None:
    """Collapse whitespace (arXiv metadata hard-wraps lines); empty, None or NaN -> None."""
    if s is None or (not isinstance(s, str) and pd.isna(s)):
        return None
    s = _WS_RE.sub(" ", str(s)).strip()
    return s or None


def person_name(parts) -> str:
    """Join a parsed author [last, first, suffix] as 'First Last Suffix'."""
    last, first, suffix = (list(parts) + ["", "", ""])[:3]
    return " ".join(p.strip() for p in (first, last, suffix) if p and p.strip())


def parse_rfc2822(s: pd.Series) -> pd.Series:
    """Parse 'Mon, 2 Apr 2007 19:18:42 GMT' strings to UTC timestamps (vectorized)."""
    fast = pd.to_datetime(s, format="%a, %d %b %Y %H:%M:%S GMT", utc=True, errors="coerce")
    bad = fast.isna() & s.notna()
    if bad.any():
        fast[bad] = pd.to_datetime(
            s[bad].map(lambda x: email.utils.parsedate_to_datetime(x)), utc=True)
    return fast


def split_categories(s: str | None) -> list[str]:
    """Space-separated category string to a list; first entry is the primary."""
    return [c for c in (s or "").split() if c]


# ---------------------------------------------------------------- snapshot


def snapshot_files(revision: str) -> list[str]:
    """Parquet shard paths of the HF snapshot at a revision."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(HF_REPO, repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.endswith(".parquet"))


def latest_revision() -> tuple[str, str]:
    """(commit sha, commit date ISO) of the newest snapshot commit."""
    from huggingface_hub import HfApi

    c = HfApi().list_repo_commits(HF_REPO, repo_type="dataset")[0]
    return c.commit_id, c.created_at.isoformat()


def download_snapshot(dest: Path, revision: str) -> list[Path]:
    """Download (resumably) all snapshot shards at a pinned revision."""
    from huggingface_hub import hf_hub_download

    out = []
    for f in snapshot_files(revision):
        p = hf_hub_download(
            HF_REPO, f, repo_type="dataset", revision=revision, local_dir=dest
        )
        out.append(Path(p))
    return out


def normalize_snapshot_table(tbl: pa.Table) -> pd.DataFrame:
    """Kaggle-format snapshot rows to the arxiv_meta schema."""
    df = tbl.select(
        ["id", "title", "abstract", "authors_parsed", "categories", "versions",
         "update_date", "doi", "journal-ref"]
    ).to_pandas()
    cats = df["categories"].map(split_categories)
    first_created = df["versions"].map(
        lambda v: v[0]["created"] if v is not None and len(v) else None
    )
    out = pd.DataFrame(
        {
            "arxiv_id": df["id"].map(normalize_id),
            "title": df["title"].map(clean_text),
            "abstract": df["abstract"].map(clean_text),
            "authors": df["authors_parsed"].map(
                lambda a: [person_name(p) for p in a] if a is not None else []
            ),
            "categories": cats,
            "primary_category": cats.map(lambda c: c[0] if c else None),
            "date_published": parse_rfc2822(first_created),
            "date_updated": pd.to_datetime(df["update_date"]).dt.tz_localize("UTC"),
            "doi": df["doi"].map(clean_text),
            "journal_ref": df["journal-ref"].map(clean_text),
        }
    )
    return out


# ---------------------------------------------------------------- arXiv API gap fill


RETRYABLE = (requests.ConnectionError, requests.Timeout)
API_PAGE = 500
API_SLEEP_S = 3.1


def api_get(session: requests.Session, params: dict, max_tries: int = 8) -> str:
    """One arXiv API request with backoff on 429/5xx and timeouts."""
    delay = 10.0
    for _ in range(max_tries):
        try:
            r = session.get(API_URL, params=params, timeout=120)
        except RETRYABLE:
            r = None
        if r is not None and r.status_code == 200:
            return r.text
        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
        ra = r.headers.get("Retry-After", "") if r is not None else ""
        time.sleep(float(ra) if ra.isdigit() else delay)
        delay = min(delay * 2, 300)
    raise RuntimeError(f"arXiv API failed after {max_tries} tries: {params}")


def _txt(el, path: str) -> str | None:
    node = el.find(path, NS)
    return node.text if node is not None and node.text else None


def parse_api_entry(e) -> dict:
    """One Atom <entry> to an arxiv_meta-shaped dict."""
    cats = [c.get("term") for c in e.findall("atom:category", NS) if c.get("term")]
    prim = e.find("ax:primary_category", NS)
    primary = prim.get("term") if prim is not None else (cats[0] if cats else None)
    cats = [primary] + [c for c in cats if c != primary] if primary else cats
    return {
        "arxiv_id": normalize_id(_txt(e, "atom:id")),
        "title": clean_text(_txt(e, "atom:title")),
        "abstract": clean_text(_txt(e, "atom:summary")),
        "authors": [clean_text(_txt(a, "atom:name")) for a in e.findall("atom:author", NS)],
        "categories": cats,
        "primary_category": primary,
        "date_published": _txt(e, "atom:published"),
        "date_updated": _txt(e, "atom:updated"),
        "doi": clean_text(_txt(e, "ax:doi")),
        "journal_ref": clean_text(_txt(e, "ax:journal_ref")),
    }


def parse_api_page(xml_text: str) -> tuple[int, list[dict]]:
    """(totalResults, entries) from one API response."""
    root = ET.fromstring(xml_text)
    total = int(_txt(root, "os:totalResults") or 0)
    return total, [parse_api_entry(e) for e in root.findall("atom:entry", NS)]


def fetch_api_day(session: requests.Session, day: pd.Timestamp, max_passes: int = 5) -> list[dict]:
    """All papers whose v1 was submitted on one UTC day, checked against totalResults."""
    q = f"submittedDate:[{day:%Y%m%d}0000 TO {day:%Y%m%d}2359]"
    for _ in range(max_passes):
        rows, total, start = {}, None, 0
        while total is None or start < total:
            params = {"search_query": q, "start": start, "max_results": API_PAGE,
                      "sortBy": "submittedDate", "sortOrder": "ascending"}
            t, entries = parse_api_page(api_get(session, params))
            time.sleep(API_SLEEP_S)
            total = t if total is None else total
            if not entries and start < total:
                break  # transient empty page: redo the day
            rows.update((r["arxiv_id"], r) for r in entries)
            start += API_PAGE
        if total is not None and len(rows) >= total:
            return list(rows.values())
        print(f"{day:%Y-%m-%d}: got {len(rows)}/{total}, retrying", flush=True)
    raise RuntimeError(f"incomplete day {day:%Y-%m-%d}")


def harvest_api(out_dir: Path, from_date: str, until_date: str, budget_s: float) -> bool:
    """Resumable per-day harvest into day_YYYY-MM-DD.jsonl; True when every day is done."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    t0 = time.time()
    for day in pd.date_range(from_date, until_date, freq="D"):
        p = out_dir / f"day_{day:%Y-%m-%d}.jsonl"
        if p.exists() and p.stat().st_size > 0:
            continue  # empty days (not yet announced) are re-queried
        if time.time() - t0 > budget_s:
            return False
        rows = fetch_api_day(s, day)
        tmp = p.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(p)
        print(f"{day:%Y-%m-%d}: {len(rows)} papers", flush=True)
    return True


SWEEP_FILE = "idsweep.jsonl"
ID_CHUNK = 100
SWEEP_TAIL = 100


def id_holes(ids, prefix: str, tail: int = SWEEP_TAIL) -> list[str]:
    """Absent new-style ids under one yymm prefix: gaps up to its max, plus `tail` after it."""
    ns = {int(i[5:]) for i in ids if i.startswith(prefix + ".")}
    top = max(ns, default=0)
    return [f"{prefix}.{n:05d}" for n in range(1, top + tail + 1) if n not in ns]


def fetch_ids(session: requests.Session, ids: list[str]) -> list[dict]:
    """Records for explicit ids via id_list; ids that do not exist are skipped."""
    want, rows = set(ids), []
    for i in range(0, len(ids), ID_CHUNK):
        part = ids[i:i + ID_CHUNK]
        params = {"id_list": ",".join(part), "max_results": len(part)}
        _, entries = parse_api_page(api_get(session, params))
        time.sleep(API_SLEEP_S)
        rows += [r for r in entries if r["arxiv_id"] in want and r["title"]]
    return rows


def sweep_ids(out_dir: Path, known_ids: set[str], prefixes: list[str]) -> int:
    """Fetch ids missing from snapshot + day harvest (papers held in moderation and
    announced after the snapshot have an older submittedDate). Rewrites idsweep.jsonl."""
    p = out_dir / SWEEP_FILE
    old = []
    if p.exists():
        with p.open(encoding="utf-8") as f:
            old = [json.loads(line) for line in f]
    have = known_ids | {r["arxiv_id"] for r in old}
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    new = []
    for prefix in prefixes:
        new += fetch_ids(s, id_holes(have, prefix))
    new = [r for r in new if pd.Timestamp(r["date_published"]) <= CUTOFF]
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in old + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)
    return len(old) + len(new)


def load_api_days(out_dir: Path) -> pd.DataFrame:
    """Harvested gap papers (day files, then the id sweep) in the arxiv_meta schema."""
    rows = []
    for p in sorted(out_dir.glob("day_*.jsonl")) + sorted(out_dir.glob(SWEEP_FILE)):
        with p.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f)
    df = pd.DataFrame(rows).drop_duplicates("arxiv_id", keep="last")
    for c in ("date_published", "date_updated"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- merge + subsets


def to_table(df: pd.DataFrame) -> pa.Table:
    """DataFrame in arxiv_meta column order to a typed Arrow table."""
    return pa.Table.from_pandas(df[SCHEMA.names], schema=SCHEMA, preserve_index=False)


def normalize_shard(src: Path, dest: Path) -> int:
    """Normalize one snapshot shard to dest (skipped when dest exists)."""
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        pq.write_table(to_table(normalize_snapshot_table(pq.read_table(src))), tmp,
                       compression="zstd")
        tmp.replace(dest)
    return pq.read_metadata(dest).num_rows


def build_meta(norm_shards: list[Path], gap: pd.DataFrame, out: Path) -> dict:
    """Concatenate normalized shards (first copy of a duplicated id wins), replace ids
    re-fetched in the gap, append gap rows. Returns row counts."""
    seen = set(gap["arxiv_id"])
    tmp = out.with_suffix(".tmp")
    stats = {"snapshot_rows": 0, "snapshot_dup_dropped": 0, "replaced_by_gap": 0}
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as w:
        for sh in norm_shards:
            df = pq.read_table(sh).to_pandas()
            stats["snapshot_rows"] += len(df)
            in_gap = df["arxiv_id"].isin(set(gap["arxiv_id"]))
            dup = df["arxiv_id"].duplicated() | (df["arxiv_id"].isin(seen) & ~in_gap)
            stats["replaced_by_gap"] += int(in_gap.sum())
            stats["snapshot_dup_dropped"] += int((dup & ~in_gap).sum())
            df = df[~dup & ~in_gap]
            seen.update(df["arxiv_id"])
            w.write_table(to_table(df))
        w.write_table(to_table(gap))
    tmp.replace(out)
    stats["gap_rows"] = len(gap)
    stats["total_rows"] = pq.read_metadata(out).num_rows
    return stats


def read_meta(path: Path, filters=None, columns=None) -> pd.DataFrame:
    """Read arxiv_meta.parquet with optional pyarrow filters."""
    return pq.read_table(path, filters=filters, columns=columns).to_pandas()


def csai_subset(meta: pd.DataFrame) -> pd.DataFrame:
    """Papers with cs.AI among categories, published on or before the cutoff."""
    m = meta["categories"].map(lambda c: "cs.AI" in c) & (meta["date_published"] <= CUTOFF)
    return meta[m].sort_values("date_published").reset_index(drop=True)


def quantum_baseline(meta: pd.DataFrame) -> pd.DataFrame:
    """1,000 most recent primary quant-ph papers before 2022-06-01 mentioning 'quantum'."""
    m = (meta["primary_category"] == "quant-ph") & (meta["date_published"] < QUANTUM_BEFORE)
    q = meta[m]
    text = q["title"].fillna("") + " " + q["abstract"].fillna("")
    q = q[text.str.contains("quantum", case=False, regex=False)]
    q = q.sort_values(["date_published", "arxiv_id"], ascending=False).head(QUANTUM_N)
    return q.reset_index(drop=True)


# ---------------------------------------------------------------- StampyAI curated


def download_stampy(dest: Path) -> Path:
    """Download arxiv.jsonl from the StampyAI alignment-research-dataset."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(STAMPY_REPO, "arxiv.jsonl", repo_type="dataset",
                        revision=STAMPY_REVISION, local_dir=dest)
    )


def _stampy_id(rec: dict) -> str | None:
    """arXiv id from a StampyAI record's url (or source_url)."""
    for key in ("url", "source_url"):
        m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+)", str(rec.get(key) or ""), re.I)
        if m:
            return normalize_id(m.group(1))
    return None


def _str_list(v) -> list[str]:
    """StampyAI stores lists as Python-literal strings ("['A', 'B']")."""
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v.startswith("["):
        try:
            out = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return []
        return [str(x) for x in out] if isinstance(out, list) else []
    return []


def load_stampy(path: Path) -> pd.DataFrame:
    """StampyAI arxiv.jsonl to (arxiv_id, title, date_published, authors, categories, url)."""
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append(
                {
                    "arxiv_id": _stampy_id(r),
                    "title": clean_text(r.get("title")),
                    "date_published": r.get("date_published"),
                    "authors": _str_list(r.get("authors")),
                    "categories": _str_list(r.get("categories")),
                    "primary_category": r.get("primary_category"),
                    "url": r.get("url"),
                }
            )
    df = pd.DataFrame(rows)
    df["date_published"] = pd.to_datetime(df["date_published"], utc=True, errors="coerce")
    # one row per id; prefer a dated record (the list repeats 2108.09293 once, undated)
    df = df.sort_values("date_published", na_position="last", kind="stable")
    df = df[df["arxiv_id"].isna() | ~df["arxiv_id"].duplicated()].sort_index()
    return df.reset_index(drop=True)


def now_utc() -> str:
    """Current UTC time, ISO format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
