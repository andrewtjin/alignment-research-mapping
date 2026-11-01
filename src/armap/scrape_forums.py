"""Scrape Alignment Forum, LessWrong and EA Forum posts via the ForumMagnum GraphQL APIs.

Posts are fetched in date windows small enough never to reach the server's result cap,
checkpointed per window under ``data/raw/forums/<forum>/<window>.jsonl`` and mapped to the
canonical document schema (docs/PAPER_SPEC.md, section 4).
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import lxml.html
import pandas as pd
import pyarrow as pa
import requests

from armap.data_v1 import EVENT_TITLE

USER_AGENT = "armap-replication/0.1 (research replication; github.com/andrewtjin)"
CUTOFF_END = datetime(2026, 11, 1, tzinfo=timezone.utc)  # exclusive: posts on/before 2026-10-31 UTC
START = datetime(2005, 1, 1, tzinfo=timezone.utc)
SERVER_CAP = 5000  # ForumMagnum silently truncates `limit` to 5000 (measured)
SAFE_COUNT = 1000  # a window returning this many rows is split, far below the cap
PAD = timedelta(days=1)  # query padding; rows are re-filtered client-side to the exact window
CORPUS = "scrape_2026"


@dataclass(frozen=True)
class Forum:
    """One ForumMagnum site and the subset of posts to keep."""

    name: str
    source: str
    prefix: str
    endpoint: str
    delay: float
    af: bool = False
    tag_id: str | None = None
    tag_name: str | None = None


FORUMS = {
    "alignmentforum": Forum(
        "alignmentforum", "alignmentforum", "af",
        "https://www.alignmentforum.org/graphql", 1.0, af=True,
    ),
    "lesswrong": Forum(
        "lesswrong", "lesswrong", "lw",
        "https://www.lesswrong.com/graphql", 1.0,
        tag_id="sYm3HiWcfZvrGu3ui", tag_name="AI",
    ),
    # forum.effectivealtruism.org/graphql answers scripts with a Vercel bot challenge (HTTP 429);
    # the forum-bots host serves the same API to automated clients. robots.txt: Crawl-Delay 2.
    "eaforum": Forum(
        "eaforum", "eaforum", "eaf",
        "https://forum-bots.effectivealtruism.org/graphql", 2.0,
        tag_id="oNiQsBHA3i837sySD", tag_name="AI safety",
    ),
}

POST_FIELDS = """
  _id title slug postedAt pageUrl af isEvent draft unlisted status
  baseScore commentCount wordCount
  user { displayName }
  coauthors { displayName }
  tags { _id name slug }
  fmCrosspost { isCrosspost hostedHere foreignPostId }
  contents { html }
"""

EVENT_TAG_SLUGS = {"event", "events", "external-events", "events (community)"}
EVENT_TITLE_RE = re.compile(EVENT_TITLE)  # v1's title-prefix rule, defined once in data_v1
EA_BOT_HOST, EA_PUBLIC_HOST = "forum-bots.effectivealtruism.org", "forum.effectivealtruism.org"


# ---------------------------------------------------------------- HTTP


def graphql(forum: Forum, query: str, session: requests.Session, tries: int = 7) -> dict:
    """POST a GraphQL query, backing off on 429/5xx and network errors."""
    wait = 5.0
    for attempt in range(tries):
        try:
            r = session.post(forum.endpoint, json={"query": query}, timeout=300,
                             headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"})
        except requests.RequestException as exc:
            err = repr(exc)
        else:
            if r.status_code == 200:
                body = r.json()
                if body.get("errors"):
                    raise RuntimeError(f"GraphQL error: {body['errors'][0].get('message')}")
                return body["data"]
            if r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            err = f"HTTP {r.status_code}"
        if attempt == tries - 1:
            raise RuntimeError(f"giving up after {tries} tries: {err}")
        time.sleep(wait)
        wait = min(wait * 2, 300)
    raise AssertionError("unreachable")


def posts_query(forum: Forum, after: datetime, before: datetime) -> str:
    """Build the posts query for one padded window."""
    terms = ['view:"new"', f'after:"{iso(after)}"', f'before:"{iso(before)}"', f"limit:{SERVER_CAP}"]
    if forum.af:
        terms.append("af:true")
    if forum.tag_id:
        terms.append(f'filterSettings:{{tags:[{{tagId:"{forum.tag_id}", filterMode:"Required"}}]}}')
    return "{ posts(input:{terms:{%s}}) { results { %s } } }" % (", ".join(terms), POST_FIELDS)


def iso(dt: datetime) -> str:
    """UTC ISO-8601 with a Z suffix."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str) -> datetime:
    """Parse a ForumMagnum timestamp."""
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# ---------------------------------------------------------------- windows


def month_windows(start: datetime = START, end: datetime = CUTOFF_END) -> list[tuple[datetime, datetime]]:
    """Calendar-month windows [start, end) covering the scrape range."""
    out, cur = [], start
    while cur < end:
        nxt = datetime(cur.year + cur.month // 12, cur.month % 12 + 1, 1, tzinfo=timezone.utc)
        out.append((cur, min(nxt, end)))
        cur = nxt
    return out


def window_name(start: datetime, end: datetime) -> str:
    """Checkpoint file stem for a month window: YYYY-MM."""
    return start.strftime("%Y-%m")


def fetch_window(forum: Forum, start: datetime, end: datetime, session: requests.Session) -> tuple[list[dict], list[dict]]:
    """Fetch posts with start <= postedAt < end, splitting the window if a query nears the cap.

    Returns (posts, log) where log records every query issued and its raw row count.
    """
    data = graphql(forum, posts_query(forum, start - PAD, end + PAD), session)
    time.sleep(forum.delay)
    rows = data["posts"]["results"]
    log = [{"after": iso(start - PAD), "before": iso(end + PAD), "raw_rows": len(rows)}]
    if len(rows) >= SAFE_COUNT:
        mid = start + (end - start) / 2
        left, llog = fetch_window(forum, start, mid, session)
        right, rlog = fetch_window(forum, mid, end, session)
        return left + right, log + llog + rlog
    keep = [p for p in rows if start <= parse_ts(p["postedAt"]) < end]
    return keep, log


# ---------------------------------------------------------------- checkpointed scrape


def forum_dir(raw_root: Path, forum: Forum) -> Path:
    return raw_root / forum.name


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_atomic(path: Path, text: str) -> None:
    """Write text via a temp file and rename, so an interrupted run leaves no partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def scrape_forum(forum: Forum, raw_root: Path, deadline: float, refresh_last: bool = False) -> bool:
    """Scrape windows not yet checkpointed until `deadline` (time.monotonic); True when complete."""
    out = forum_dir(raw_root, forum)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "_manifest.json"
    manifest = load_manifest(mpath)
    windows = month_windows()
    if refresh_last:
        manifest.pop(window_name(*windows[-1]), None)
    session, fetched, n_posts = requests.Session(), 0, 0
    for start, end in windows:
        name = window_name(start, end)
        if name in manifest and (out / f"{name}.jsonl").exists():
            continue
        if time.monotonic() > deadline:
            print(f"[{forum.name}] time budget reached after {fetched} windows; rerun to resume")
            return False
        posts, log = fetch_window(forum, start, end, session)
        posts = dedupe_ids(posts)
        write_atomic(out / f"{name}.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in posts))
        manifest[name] = {"start": iso(start), "end": iso(end), "posts": len(posts), "queries": log,
                          "max_raw_rows": max(q["raw_rows"] for q in log), "scraped_at": iso(datetime.now(timezone.utc))}
        write_atomic(mpath, json.dumps(manifest, indent=1, sort_keys=True))
        fetched, n_posts = fetched + 1, n_posts + len(posts)
        if len(log) > 1:
            print(f"[{forum.name}] {name}: split into {len(log)} queries")
    if not backfill_bodies(forum, out, manifest, session, deadline):
        return False
    print(f"[{forum.name}] complete; fetched {fetched} windows, {n_posts} posts this run")
    return True


def backfill_bodies(forum: Forum, out: Path, manifest: dict, session: requests.Session, deadline: float) -> bool:
    """Fill `htmlBody` for posts whose `contents` came back null (the list query omits some bodies)."""
    n = 0
    for name in sorted(manifest):
        path = out / f"{name}.jsonl"
        posts = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        todo = [p for p in posts if p.get("contents") is None and p.get("_id") and "htmlBody" not in p]
        if not todo:
            continue
        for p in todo:
            if time.monotonic() > deadline:
                print(f"[{forum.name}] time budget reached during body backfill; rerun to resume")
                return False
            q = '{ post(input:{selector:{_id:"%s"}}) { result { htmlBody } } }' % p["_id"]
            p["htmlBody"] = ((graphql(forum, q, session).get("post") or {}).get("result") or {}).get("htmlBody") or ""
            time.sleep(forum.delay)
            n += 1
        write_atomic(path, "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in posts))
    if n:
        print(f"[{forum.name}] backfilled {n} bodies")
    return True


def dedupe_ids(posts: list[dict]) -> list[dict]:
    """Drop repeated _ids (possible where split windows meet), keeping the first."""
    seen, out = set(), []
    for p in posts:
        if p["_id"] not in seen:
            seen.add(p["_id"])
            out.append(p)
    return out


def load_raw(forum: Forum, raw_root: Path) -> list[dict]:
    """All checkpointed posts of one forum, in window order."""
    out = forum_dir(raw_root, forum)
    manifest = load_manifest(out / "_manifest.json")
    posts = []
    for name in sorted(manifest):
        with open(out / f"{name}.jsonl", encoding="utf-8") as fh:
            posts.extend(json.loads(line) for line in fh if line.strip())
    return posts


# ---------------------------------------------------------------- HTML -> text

BLOCK_TAGS = {
    "p", "div", "section", "article", "blockquote", "pre", "li", "ul", "ol", "dl", "dt", "dd",
    "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody", "tr", "figure", "figcaption",
    "hr", "details", "summary", "header", "footer", "aside",
}
SPACE_TAGS = {"td", "th", "br"}
DROP_TAGS = ("style", "script", "noscript", "img", "svg", "iframe", "video", "audio", "button")
FOOTNOTE_CLASSES = ("footnote-reference", "footnote-ref", "footnote-back-link", "footnote-backref",
                    "footnotes", "footnote-section")
MATH_CLASSES = ("mjpage", "math-tex", "mjx-chtml")
CONTROL_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def classes(el) -> set[str]:
    """CSS classes of an element."""
    return set((el.get("class") or "").split())


def math_label(el) -> str | None:
    """LaTeX source of a rendered MathJax span, from its aria-label."""
    for sub in el.iter():
        if sub.get("aria-label") is not None and "mjx-math" in classes(sub):
            return sub.get("aria-label")
    return None


def remove_keep_tail(el, replacement: str = "") -> None:
    """Remove an element, keeping its tail text (optionally prefixed by `replacement`)."""
    parent = el.getparent()
    if parent is None:
        return
    text = replacement + (el.tail or "")
    prev = el.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + text
    else:
        parent.text = (parent.text or "") + text
    parent.remove(el)


def attached(el, root) -> bool:
    """True if `el` is still inside `root` (not in an already-removed subtree)."""
    return any(a is root for a in el.iterancestors())


def in_page_fn_href(el) -> str | None:
    """'ref' or 'back' for a same-page footnote link (legacy markdown footnotes), else None."""
    if el.tag != "a":
        return None
    href = (el.get("href") or "").removeprefix("about:blank")
    if href.startswith("#fnref"):
        return "back"
    if href.startswith("#fn"):
        return "ref"
    return None


def is_footnote(el) -> bool:
    """Footnote markup: classed refs/sections, or legacy unclassed refs, back-links and items."""
    if classes(el) & set(FOOTNOTE_CLASSES) or in_page_fn_href(el):
        return True
    if el.tag != "li":
        return False
    fid = el.get("id") or ""
    return (fid.startswith("fn") and not fid.startswith("fnref")) or any(
        in_page_fn_href(a) == "back" for a in el.iter("a"))


def clean_html(root) -> None:
    """Strip footnote markup, media and styles; replace rendered MathJax with its LaTeX source."""
    targets = []  # (element, replacement); document order, so outer elements come first
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        cls = classes(el)
        if is_footnote(el):
            targets.append((el, ""))
        elif cls & set(MATH_CLASSES):
            label = math_label(el)
            if label is not None:
                targets.append((el, label))
        elif el.tag in DROP_TAGS:
            targets.append((el, " "))
    for el, replacement in targets:
        if attached(el, root):
            remove_keep_tail(el, replacement)


def html_to_text(html: str | None) -> str:
    """Convert post HTML to plain text with paragraphs separated by blank lines."""
    if not html or not html.strip():
        return ""
    html = CONTROL_CHARS.sub("", html)
    root = lxml.html.fragment_fromstring(html, create_parent="div")
    clean_html(root)
    paras: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        text = re.sub(r"\s+", " ", "".join(buf)).strip()
        if text:
            paras.append(text)
        buf.clear()

    def walk(el) -> None:
        is_tag = isinstance(el.tag, str)  # comments and processing instructions are not
        block = is_tag and el.tag in BLOCK_TAGS
        if block:
            flush()
        elif is_tag and el.tag in SPACE_TAGS:
            buf.append(" ")
        if is_tag and el.text:
            buf.append(el.text)
        for child in el:
            walk(child)
        if block:
            flush()
        if el.tail:
            buf.append(el.tail)

    walk(root)
    flush()
    return "\n\n".join(paras)


# ---------------------------------------------------------------- canonical schema


def is_event(post: dict) -> bool:
    """Event posts: the isEvent flag, an event tag, a URL under /events/ (ForumMagnum's event route)
    or v1's '[Event]' / '[Weekly Event]' title prefix, so scraped and v1 posts share one definition."""
    tags = [t for t in post.get("tags") or [] if t]
    path = urlsplit(post.get("pageUrl") or "").path
    return (
        bool(post.get("isEvent"))
        or any((t.get("slug") or "").lower() in EVENT_TAG_SLUGS or (t.get("name") or "").lower() in EVENT_TAG_SLUGS
               for t in tags)
        or "/events/" in path
        or bool(EVENT_TITLE_RE.match(post.get("title") or ""))
    )


def keep_post(post: dict) -> bool:
    """Published, listed, approved, non-event posts on or before the cutoff."""
    return (
        bool(post.get("_id"))
        and not post.get("draft")
        and not post.get("unlisted")
        and post.get("status") in (None, 2)
        and not is_event(post)
        and parse_ts(post["postedAt"]) < CUTOFF_END
    )


def authors(post: dict) -> list[str]:
    """Display names: main author first, then coauthors."""
    names = [(post.get("user") or {}).get("displayName")]
    names += [(c or {}).get("displayName") for c in post.get("coauthors") or []]
    return [n for n in names if n]


def post_html(post: dict) -> str:
    """Body HTML of a raw post ('' if missing); falls back to the backfilled htmlBody."""
    return (post.get("contents") or {}).get("html") or post.get("htmlBody") or ""


def public_url(url: str | None) -> str | None:
    """Canonical public URL (the EA Forum bot host is rewritten to the public host)."""
    return url.replace(EA_BOT_HOST, EA_PUBLIC_HOST, 1) if url else url


def bodies_to_text(posts: list[dict], workers: int | None = None) -> list[str]:
    """Convert post bodies to plain text in parallel processes (bodies with math run to MBs)."""
    workers = workers or min(16, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(html_to_text, map(post_html, posts), chunksize=8))


def to_record(post: dict, forum: Forum, text: str) -> dict:
    """Map one raw post and its plain-text body to the canonical schema (plus forum metadata)."""
    return {
        "doc_id": f"{forum.prefix}:{post['_id']}",
        "source": forum.source,
        "corpus": CORPUS,
        "title": (post.get("title") or "").strip(),
        "abstract": None,
        "text": text,
        "authors": authors(post),
        "date_published": parse_ts(post["postedAt"]),
        "url": public_url(post.get("pageUrl")),
        "arxiv_id": None,
        "categories": None,
        "citation_level": None,
        "tags": [t["name"] for t in post.get("tags") or [] if t and t.get("name")],
        "af": bool(post.get("af")),
        "in_v1": False,
        "admission_route": None,
        "base_score": post.get("baseScore"),
        "comment_count": post.get("commentCount"),
        "word_count": post.get("wordCount"),
        "crosspost_foreign_id": (post.get("fmCrosspost") or {}).get("foreignPostId"),
    }


def build_frame(raw_root: Path) -> tuple[pd.DataFrame, dict]:
    """Canonical frame over all forums; LW posts that are AF posts are left to the AF source."""
    af_ids = {p["_id"] for p in load_raw(FORUMS["alignmentforum"], raw_root)}
    records, stats = [], {}
    for forum in FORUMS.values():
        raw = dedupe_ids(load_raw(forum, raw_root))
        kept = [p for p in raw if keep_post(p)]
        s = {"raw": len(raw), "events": sum(is_event(p) for p in raw), "empty_id": sum(not p.get("_id") for p in raw),
             "body_backfilled": sum("htmlBody" in p for p in raw),
             "draft_unlisted_unapproved": sum(bool(p.get("draft") or p.get("unlisted") or p.get("status") not in (None, 2)) for p in raw)}
        if forum.name == "lesswrong":
            s["af_overlap_dropped"] = sum(p["_id"] in af_ids or bool(p.get("af")) for p in kept)
            kept = [p for p in kept if p["_id"] not in af_ids and not p.get("af")]
        s["kept"] = len(kept)
        stats[forum.name] = s
        records.extend(to_record(p, forum, t) for p, t in zip(kept, bodies_to_text(kept)))
    df = pd.DataFrame.from_records(records)
    df["date_published"] = pd.to_datetime(df["date_published"], utc=True)
    df = df.sort_values(["source", "date_published"]).reset_index(drop=True)
    return df, stats


SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("source", pa.string()), ("corpus", pa.string()), ("title", pa.string()),
    ("abstract", pa.string()), ("text", pa.string()), ("authors", pa.list_(pa.string())),
    ("date_published", pa.timestamp("us", tz="UTC")), ("url", pa.string()), ("arxiv_id", pa.string()),
    ("categories", pa.list_(pa.string())), ("citation_level", pa.int64()), ("tags", pa.list_(pa.string())),
    ("af", pa.bool_()), ("in_v1", pa.bool_()), ("admission_route", pa.string()),
    ("base_score", pa.int64()), ("comment_count", pa.int64()), ("word_count", pa.int64()),
    ("crosspost_foreign_id", pa.string()),
])


def to_table(df: pd.DataFrame) -> pa.Table:
    """Canonical frame to Arrow with explicit types (all-null canonical columns keep their types)."""
    df = df.copy()
    df["word_count"] = df["word_count"].round().astype("Int64")
    return pa.Table.from_pandas(df[SCHEMA.names], schema=SCHEMA, preserve_index=False)
