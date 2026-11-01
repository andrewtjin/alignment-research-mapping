"""Load the original v1.0 alignment_texts.jsonl (Kirchner et al. 2022) into the canonical schema."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

CORPUS = "v1_2022"
V1_BYTES = 1_221_873_388
SNAPSHOT_END = pd.Timestamp("2022-03-22", tz="UTC")  # AF analysis snapshot: dated <= 2022-03-21
EVENT_TAGS = {"Events (Community)"}
# The one event title-prefix rule ("[Event]", "[Weekly Event]", any case, leading whitespace
# allowed); corpus.py and scrape_forums.py import it.
EVENT_TITLE = r"(?i)^\s*\[(?:weekly )?event\]"
EVENT_URL = "/events/"  # ForumMagnum serves event posts under /events/<id>
FORUM_SOURCES = {"alignment forum": ("alignmentforum", "af"), "lesswrong": ("lesswrong", "lw")}

_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5}|([a-z\-]+)(?:\.[A-Z]{2})?/(\d{7}))(v\d+)?")
# Real HTML needs a closing tag or <br>; a bare "<a" or "<p" is usually math (e.g. "0<a<1").
_HTML_TAG = re.compile(r"</(?:p|div|span|a|em|strong|li|ul|ol|h\d|blockquote|table|tr|td)\s*>|<br\s*/?>", re.I)
_STRAY_LT = re.compile(r"<(?!/?[A-Za-z][\w-]*(?:\s[^<>]*)?/?>)")
_HTML_BLOCKS = ["p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
                "table", "tr", "td", "th", "br", "hr"]
_ESCAPES = {"\\*": "", "\\_": ""}  # markdown escapes, held out of emphasis stripping
_SOFT_END = (".", ":", "?", "!")
_BLOCK_START = re.compile(r"^\s*(?:[-*+>]\s|#|\d+[.)]\s)")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))*\)")
_MD_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*")
_MD_BULLET = re.compile(r"^\s*(?:[-*+]|>)\s+")
_MD_EMPH = re.compile(r"(?<![\w*])(\*{1,3}|_{2,3})(?=\S)|(?<=\S)(\*{1,3}|_{2,3})(?![\w*])")
_MD_GLUED = re.compile(r"(?<=[^\s*])\*{2,3}(?=[^\s*])")
_MANY_NL = re.compile(r"\n\s*\n\s*(\n\s*)*")


# ---------------------------------------------------------------- reading

def iter_raw(path: Path):
    """Yield (line_no, record) for every JSON line of the v1 file."""
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def sha1(s: str) -> str:
    """Hex sha1 of a string."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def as_list(v):
    """Parse list-like fields that may be stored as a Python-literal string."""
    if isinstance(v, str) and v.startswith("["):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return [v]
    if isinstance(v, list):
        return v
    return [v] if v else []


# ---------------------------------------------------------------- text

def _strip_markdown(line: str) -> str:
    """Remove markdown markup from one line, keeping its words."""
    for esc, held in _ESCAPES.items():
        line = line.replace(esc, held)
    line = _MD_IMAGE.sub("", line)
    line = _MD_LINK.sub(r"\1", line)
    line = _MD_HEADER.sub("", line)
    line = _MD_BULLET.sub("", line)
    line = _MD_EMPH.sub("", line)
    line = _MD_GLUED.sub(" ", line)
    for esc, held in _ESCAPES.items():
        line = line.replace(held, esc[1])
    return line.strip()


def _drop_toc(lines: list[str]) -> list[str]:
    """Drop the GreaterWrong 'Link post' marker and leading 'Contents' list."""
    i = 0
    if i < len(lines) and lines[i].strip() == "Link post":
        i += 1
    if i < len(lines) and lines[i].strip() == "Contents":
        i += 1
        while i < len(lines) and lines[i].startswith(" - "):
            i += 1
    return lines[i:]


def is_hard_wrapped(lines: list[str]) -> bool:
    """True if lines are short (median < 90 chars) and many breaks fall mid-sentence."""
    soft = sum(1 for a, b in zip(lines, lines[1:])
               if a.strip() and b[:1].islower() and not a.rstrip().endswith(_SOFT_END))
    body = sorted(len(ln) for ln in lines if ln.strip() and not _BLOCK_START.match(ln))
    if soft < 5 or soft < 0.1 * len(body):
        return False
    return body[len(body) // 2] < 90


def _unwrap(lines: list[str]) -> list[str]:
    """Join soft-wrapped lines; blank lines, bullets and headers start a new paragraph."""
    out: list[str] = []
    joinable = False
    for ln in lines:
        if not ln.strip():
            joinable = False
        elif joinable and not _BLOCK_START.match(ln):
            out[-1] += " " + ln.strip()
        else:
            out.append(ln)
            joinable = not ln.lstrip().startswith("#")
    return out


def forum_plain_text(text: str) -> str | None:
    """GreaterWrong markdown-ish text -> plain text, paragraphs separated by blank lines."""
    text = (text or "").replace("\r\n", "\n").replace("\xa0", " ").replace("​", "")
    if _HTML_TAG.search(text):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(_STRAY_LT.sub("&lt;", text), "lxml")
        for el in soup.find_all(_HTML_BLOCKS):  # block tags break lines, inline tags do not
            el.insert_before("\n")
            el.insert_after("\n")
        text = soup.get_text().lstrip("\n")  # a leading block tag must not hide the Contents list
    lines = _drop_toc(text.split("\n"))
    if is_hard_wrapped(lines):
        lines = _unwrap(lines)
    paras = (_strip_markdown(ln) for ln in lines)
    return "\n\n".join(p for p in paras if p) or None


def plain_text(text) -> str | None:
    """Normalize newlines in already-plain text; paragraphs separated by one blank line."""
    if not text:
        return None
    text = str(text).replace("\r\n", "\n").replace("\xa0", " ").strip()
    return _MANY_NL.sub("\n\n", text) or None


def clean_abstract(a) -> str | None:
    """Single-paragraph abstract with collapsed whitespace."""
    a = " ".join(str(a or "").split())
    return a or None


# ---------------------------------------------------------------- dates

def parse_date(v) -> pd.Timestamp | None:
    """Parse any v1 date string (ISO, 'YYYY-MM-DD', RFC 822) to a UTC timestamp."""
    if not v or v == "None":
        return None
    try:
        ts = pd.Timestamp(v)
    except (ValueError, TypeError):
        try:
            ts = pd.Timestamp(parsedate_to_datetime(v))
        except (TypeError, ValueError):
            return None
    if ts.year < 1900:  # e.g. ebook metadata '0101-01-01', a placeholder for unknown
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


# ---------------------------------------------------------------- per-source normalizers

def source_name(d: dict) -> str:
    """Canonical source name; records with no 'source' are named by URL domain."""
    s = d.get("source")
    if s in FORUM_SOURCES:
        return FORUM_SOURCES[s][0]
    if s:
        return s.removeprefix("https://").removeprefix("www.").rstrip("/")
    url = d.get("url") or d.get("fullurl") or d.get("article_url") or ""
    dom = url.split("/")[2] if "//" in url else "unknown"
    dom = dom.removeprefix("www.")
    return "lesswrong_concepts" if dom == "greaterwrong.com" else dom


def arxiv_id(d: dict) -> str | None:
    """Version-stripped arXiv id from url, paper_version or source_file. Old-style ids drop
    the subject class ('math.GT/0309136' -> 'math/0309136'), as arxiv_meta.normalize_id does."""
    for key in ("url", "paper_version", "source_file"):
        m = _ARXIV_ID.search(str(d.get(key) or ""))
        if m:
            return f"{m.group(2)}/{m.group(3)}" if m.group(2) else m.group(1)
    return None


def _base(d: dict, source: str) -> dict:
    """Fields shared by every record."""
    return {"source": source, "raw_source": d.get("source"), "corpus": CORPUS, "in_v1": True,
            "admission_route": None, "title": " ".join(str(d.get("title") or d.get("displaytitle") or d.get("book_title") or "").split()),
            "abstract": None, "text": None, "authors": [], "date_published": None, "url": None,
            "arxiv_id": None, "categories": None, "citation_level": None, "tags": None, "af": None,
            "alignment_text": None, "confidence_score": None, "score": None, "omega_karma": None,
            "votes": None, "primary_category": None, "doi": None, "has_alignment_newsletter": "alignment_newsletter" in d}


def norm_forum(d: dict) -> dict:
    """Alignment Forum / LessWrong post."""
    source, prefix = FORUM_SOURCES[d["source"]]
    r = _base(d, source)
    pid = d.get("id") or re.search(r"/posts/([A-Za-z0-9]+)", d.get("url", "")).group(1)
    to_int = lambda x: int(x) if str(x).lstrip("-").isdigit() else None
    r.update(doc_id=f"{prefix}:{pid}", text=forum_plain_text(d.get("text")),
             authors=[d["authors"]] if d.get("authors") else [],
             date_published=parse_date(d.get("date_published")), url=d.get("url"),
             tags=[t for t in (d.get("tags") or "").split("/") if t], af=source == "alignmentforum",
             score=to_int(d.get("score")), omega_karma=to_int(d.get("omega_karma")), votes=to_int(d.get("votes")))
    return r


def norm_paper(d: dict, source: str) -> dict:
    """arXiv paper or other paper-like record (nonarxiv_papers, reports, distill)."""
    r = _base(d, source)
    aid = arxiv_id(d) if source == "arxiv" else None
    cl, cs = d.get("citation_level"), d.get("confidence_score")
    r.update(abstract=clean_abstract(d.get("abstract")), text=plain_text(d.get("text")),
             authors=[str(a) for a in as_list(d.get("authors"))],
             date_published=parse_date(d.get("date_published")), url=d.get("url") or None, arxiv_id=aid,
             categories=[str(c) for c in as_list(d.get("categories"))] or None,
             citation_level=int(cl) if str(cl).isdigit() else None, alignment_text=d.get("alignment_text"),
             confidence_score=float(cs) if cs not in (None, "") else None,
             primary_category=d.get("primary_category"),
             doi=d.get("doi") if d.get("doi") not in (None, "", "None") else None)
    return r


def norm_other(d: dict, source: str) -> dict:
    """Blogs, books, transcripts, wikis and other v1 records."""
    r = _base(d, source)
    authors = as_list(d.get("authors") or d.get("author"))
    authors = [a.get("name") if isinstance(a, dict) else str(a) for a in authors]
    tags = [t.get("term") for t in as_list(d.get("tags")) if isinstance(t, dict)] or None
    r.update(text=plain_text(d.get("text")), authors=[a for a in authors if a],
             date_published=parse_date(d.get("date_published") or d.get("published") or d.get("publication_date")),
             url=d.get("url") or d.get("link") or d.get("fullurl") or d.get("article_url") or None,
             tags=tags, abstract=clean_abstract(d.get("abstract")))
    return r


def normalize(d: dict) -> dict:
    """Dispatch one raw record to its normalizer."""
    source = source_name(d)
    if d.get("source") in FORUM_SOURCES:
        return norm_forum(d)
    if "citation_level" in d or source in ("arxiv", "distill"):
        return norm_paper(d, source)
    return norm_other(d, source)


# ---------------------------------------------------------------- ids, dedup

def content_key(r: dict) -> str:
    """Hash of the fields that define an exact duplicate."""
    keys = ("source", "title", "text", "abstract", "url", "date_published", "authors")
    return sha1(json.dumps([str(r[k]) for k in keys], ensure_ascii=False))


def _hash_key(r: dict, counts: dict) -> str:
    """First of url, title, text that is non-empty and unique within the record's source."""
    for field in ("url", "title", "text"):
        v = r[field]
        if v and counts[field][(r["source"], v)] == 1:
            return v
    return r["title"] or r["text"] or ""


def assign_ids(recs: list[dict]) -> None:
    """Set doc_id for records that lack one: arXiv id, else v1:<source>:<sha1 of url/title/text>."""
    for r in recs:
        if "doc_id" not in r and r["source"] == "arxiv" and r["arxiv_id"]:
            r["doc_id"] = f"arxiv:{r['arxiv_id']}"
    rest = [r for r in recs if "doc_id" not in r]
    counts = {f: Counter((r["source"], r[f]) for r in rest) for f in ("url", "title", "text")}
    for r in rest:
        r["doc_id"] = f"v1:{r['source']}:{sha1(_hash_key(r, counts))}"


def drop_exact(recs: list[dict], copies: dict | None = None) -> list[dict]:
    """Drop records whose content is identical to an earlier record. ``copies``, if given,
    collects the number of dropped copies per kept record (keyed by ``id(record)``)."""
    seen, out = {}, []
    for r in recs:
        k = content_key(r)
        if k not in seen:
            seen[k] = r
            out.append(r)
        elif copies is not None:
            copies[id(seen[k])] = copies.get(id(seen[k]), 0) + 1
    return out


def resolve_ids(recs: list[dict], copies: dict | None = None) -> tuple[list[dict], dict]:
    """Forum/arXiv id repeats keep the first record (filling its empty fields from the repeat);
    hash-id repeats get a numeric suffix. ``copies`` (see ``drop_exact``) moves a dropped
    repeat and its own copies onto the kept record."""
    out, seen, n, dropped, first = [], Counter(), Counter(), [], {}
    for r in recs:
        did = r["doc_id"]
        seen[did] += 1
        if seen[did] == 1:
            out.append(r)
            first[did] = r
        elif not did.startswith("v1:"):
            kept = first[did]
            for f in ("text", "abstract"):
                if not kept[f] and r[f]:
                    kept[f] = r[f]
                    n[f"same_id_{f}_filled"] += 1
            n["same_id_dropped"] += 1
            dropped.append(did)
            if copies is not None:
                copies[id(kept)] = copies.get(id(kept), 0) + 1 + copies.pop(id(r), 0)
        else:
            r["doc_id"] = f"{did}:{seen[did] - 1}"
            n["hash_id_suffixed"] += 1
            out.append(r)
    return out, {**n, "same_id_dropped_ids": dropped}


def dedupe(recs: list[dict]) -> tuple[list[dict], dict]:
    """Exact-duplicate removal, then id resolution; return (records, stats). ``raw_copies``
    maps the doc_id of each kept record that absorbed duplicates to how many it absorbed, so
    counts of the raw release can be recovered from the deduplicated frame."""
    assign_ids(recs)
    copies: dict[int, int] = {}
    kept = drop_exact(recs, copies)
    exact = len(recs) - len(kept)
    kept, n = resolve_ids(kept, copies)
    raw_copies = {r["doc_id"]: copies[id(r)] for r in kept if id(r) in copies}
    return kept, {"exact_duplicates": exact, **n, "raw_copies": raw_copies}


# ---------------------------------------------------------------- paper sets

def is_event(df: pd.DataFrame) -> pd.Series:
    """Forum event signal: the 'Events (Community)' tag, an '[Event]' title prefix or an /events/ URL."""
    forum = df["source"].isin(["alignmentforum", "lesswrong"])
    tagged = df["tags"].map(lambda t: t is not None and bool(EVENT_TAGS & set(t)))
    titled = df["title"].str.contains(EVENT_TITLE, regex=True)
    url = df["url"] if "url" in df else pd.Series(None, index=df.index, dtype=object)
    routed = url.fillna("").str.contains(EVENT_URL, regex=False)
    return forum & (tagged | titled | routed)


def paper_set(df: pd.DataFrame) -> pd.Series:
    """Assign each record to one of the paper's sets (None if in none)."""
    s = pd.Series(None, index=df.index, dtype=object)
    arx0 = (df["source"] == "arxiv") & (df["citation_level"] == 0)
    curated = arx0 & ((df["confidence_score"] == 1.0) | df["confidence_score"].isna())
    s[curated] = "arxiv_level0"
    s[arx0 & ~curated] = "csai_filtered"
    s[(df["source"] == "arxiv") & (df["citation_level"] == 1)] = "arxiv_level1"
    af = df["source"] == "alignmentforum"
    s[af & ~df["is_event"] & (df["date_published"] < SNAPSHOT_END)] = "af_2022"
    s[(df["source"] == "lesswrong") & ~df["is_event"]] = "lw_baseline"
    return s


# ---------------------------------------------------------------- top level

COLUMNS = ["doc_id", "source", "corpus", "title", "abstract", "text", "authors", "date_published", "url",
           "arxiv_id", "categories", "citation_level", "tags", "af", "in_v1", "admission_route",
           "paper_set", "is_event", "raw_source", "alignment_text", "confidence_score", "score",
           "omega_karma", "votes", "primary_category", "doi", "has_alignment_newsletter"]


def load_v1(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read, normalize, id, dedupe and label the v1 file; return (frame, stats)."""
    recs = [normalize(d) for _, d in iter_raw(path)]
    stats = {"raw_records": len(recs), "raw_by_source": dict(Counter(r["source"] for r in recs))}
    recs, dd = dedupe(recs)
    stats.update(dd)
    df = pd.DataFrame.from_records(recs)
    df["date_published"] = pd.to_datetime(df["date_published"], utc=True)
    df["citation_level"] = df["citation_level"].astype("Int64")
    for c in ("score", "omega_karma", "votes"):
        df[c] = df[c].astype("Int64")
    df["af"] = df["af"].astype("boolean")
    df["admission_route"] = df["admission_route"].astype("string")
    df["is_event"] = is_event(df)
    df["paper_set"] = paper_set(df)
    stats["records"] = len(df)
    stats["paper_set"] = df["paper_set"].value_counts(dropna=False).to_dict()
    return df[COLUMNS].sort_values(["source", "date_published"]).reset_index(drop=True), stats


def file_sha256(path: Path) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- Table 1

def _src(*names):
    """Selector: records whose source is one of names."""
    return lambda df: df["source"].isin(names)


def _set(name):
    """Selector: records in one paper_set."""
    return lambda df: df["paper_set"] == name


def _interviews(df):
    """Vael Gates interviews with AI researchers among the audio transcripts."""
    return (df["source"] == "audio-transcripts") & df["title"].str.startswith("Interview with AI Researchers")


# (Table 1 row label, paper count, selector over the v1 frame). The paper's counts are counts of
# the June 2022 release (docs/data_v1.md), so a row's selector covers every record of the
# source, events included; ANALYSIS_ROWS narrows the forum rows to what the analysis uses.
TABLE1 = [
    ("alignmentforum.org", 2138, _src("alignmentforum")),
    ("lesswrong.com", 28252, _src("lesswrong")),
    ("arXiv AI alignment research (level-0)", 707, _set("arxiv_level0")),
    ("arXiv AI research (level-1)", 1679, _set("arxiv_level1")),
    ("arXiv.org/search/?query=quantum", 1000, _set("quantum")),
    ("arXiv.org/list/cs.AI (filtered)", 4621, _set("csai_filtered")),
    ("books (available upon request)", 23, _src("ebook", "GitHub")),
    ("aiimpacts.org", 227, _src("aiimpacts.org")),
    ("aipulse.org", 23, _src("aipulse.org")),
    ("aisafety.camp", 8, _src("aisafety.camp")),
    ("carado.moe", 59, _src("carado.moe")),
    ("cold-takes.com", 111, _src("cold-takes.com")),
    ("deepmindsafetyresearch.medium.com", 10, _src("deepmindsafetyresearch.medium.com")),
    ("generative.ink", 17, _src("generative.ink")),
    ("gwern.net", 7, _src("gwern.net")),
    ("intelligence.org", 479, _src("intelligence.org")),
    ("jsteinhardt.wordpress.com", 39, _src("jsteinhardt.wordpress.com")),
    ("qualiacomputing.com", 278, _src("qualiacomputing.com")),
    ("vkrakovna.wordpress.com", 43, _src("vkrakovna.wordpress.com")),
    ("waitbutwhy.com", 2, _src("waitbutwhy.com")),
    ("yudkowsky.net", 23, _src("yudkowsky.net")),
    ("alignment newsletter summaries", 420, lambda df: df["has_alignment_newsletter"]),
    ("pdf-only articles", 323, _src("nonarxiv_papers", "reports")),
    ("distill.pub", 49, _src("distill")),
    ("youtube.com playlists", 457, _src("youtube")),
    ("assorted transcripts", 25, lambda df: (df["source"] == "audio-transcripts") & ~_interviews(df)),
    ("interviews with AI researchers", 12, _interviews),
    ("arbital.com", 223, _src("arbital.com")),
    ("lesswrong.com (Concepts Portal)", 227, _src("lesswrong_concepts")),
    ("stampy.ai", 132, _src("stampy.ai")),
]


def event_signals(df: pd.DataFrame) -> dict:
    """Counts of forum event posts by signal (tag, then title prefix, then URL) per forum."""
    out = {}
    for src in ("alignmentforum", "lesswrong"):
        x = df[df["source"] == src]
        tag = x["tags"].map(lambda t: bool(EVENT_TAGS & set(t)))
        title = x["title"].str.contains(EVENT_TITLE, regex=True)
        url = x["url"].fillna("").str.contains(EVENT_URL, regex=False)
        out[src] = {"tag": int(tag.sum()), "title_only": int((title & ~tag).sum()),
                    "url_only": int((url & ~tag & ~title).sum()), "total": int((tag | title | url).sum())}
    return out


def _forum_non_event(source):
    """Selector: forum posts of one source that are not events (is_event)."""
    return lambda df: (df["source"] == source) & ~df["is_event"].fillna(False).astype(bool)


# Table 1 rows whose analysis count is narrower than the row: the non-event forum posts
# (the 2022 main set's AF part and the LessWrong baseline).
ANALYSIS_ROWS = {"alignmentforum.org": _forum_non_event("alignmentforum"),
                 "lesswrong.com": _set("lw_baseline")}


def table1_counts(df: pd.DataFrame, raw_copies: dict[str, int] | None = None) -> pd.DataFrame:
    """One row per Table 1 source, plus a row for unmatched records.

    ``our_count`` is the raw release count, compared with the paper's (``diff``): the
    deduplicated records of the row plus the duplicates each absorbed (``raw_copies`` from
    ``dedupe``). ``analysis_count`` is what the analysis draws on: deduplicated records, and
    for the forum rows only the non-event posts (ANALYSIS_ROWS)."""
    extra = df["doc_id"].map(raw_copies or {}).fillna(0).astype(int)
    rows, covered = [], pd.Series(False, index=df.index)
    for label, paper, sel in TABLE1:
        m = sel(df).fillna(False).astype(bool)
        if label != "alignment newsletter summaries":
            covered |= m
        a = ANALYSIS_ROWS[label](df).fillna(False).astype(bool) if label in ANALYSIS_ROWS else m
        rows.append({"source": label, "paper_count": paper,
                     "our_count": int(m.sum() + extra[m].sum()),
                     "analysis_count": int(a.sum())})
    rest_m = ~covered & ~df["source"].isin(["alignmentforum", "lesswrong", "arxiv"])
    rest = df.loc[rest_m, "source"]
    rows.append({"source": "v1 records not in any Table 1 row", "paper_count": None,
                 "our_count": int(len(rest) + extra[rest_m].sum()),
                 "analysis_count": len(rest),
                 "note": "; ".join(f"{k}={v}" for k, v in rest.value_counts().items())})
    out = pd.DataFrame(rows)
    out["paper_count"] = out["paper_count"].astype("Int64")
    out["diff"] = out["our_count"] - out["paper_count"]
    return out
