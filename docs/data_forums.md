# Forum scrape (Alignment Forum, LessWrong, EA Forum), cutoff 2026-10-31

Code: `src/armap/scrape_forums.py`, `scripts/02_scrape_forums.py`.
Output: `data/interim/forums_2026.parquet` (canonical schema, `corpus='scrape_2026'`, `in_v1=False`).
Raw checkpoints: `data/raw/forums/<forum>/<YYYY-MM>.jsonl` plus `_manifest.json` per forum;
build summary in `data/raw/forums/_summary.json`.

## Rerun

```
timeout 520 uv run python scripts/02_scrape_forums.py; echo exit=$?   # repeat until "all forums complete"
uv run python scripts/02_scrape_forums.py --refresh-last               # re-fetch the latest month (run after the cutoff day ends in UTC)
uv run python scripts/02_scrape_forums.py --build-only                 # rebuild the parquet from checkpoints (~1-2 min)
```

Exit code 3 means the time budget (`--budget`, default 480 s) ran out; rerunning resumes from the
last finished month. A month counts as done when it is listed in `_manifest.json` and its
`.jsonl` exists; files are written atomically. `--forum NAME` limits the run to one forum.

## Endpoints and politeness

| forum | endpoint | delay between requests |
|---|---|---|
| alignmentforum | `https://www.alignmentforum.org/graphql` | 1 s |
| lesswrong | `https://www.lesswrong.com/graphql` | 1 s |
| eaforum | `https://forum-bots.effectivealtruism.org/graphql` | 2 s (robots.txt `Crawl-Delay: 2`) |

`forum.effectivealtruism.org/graphql` answers scripted requests with a Vercel bot challenge
(HTTP 429, `X-Vercel-Mitigated: challenge`); the `forum-bots` host serves the same API to
automated clients. Its `pageUrl` values point at the bot host and are rewritten to
`https://forum.effectivealtruism.org/...` in the `url` column.
User-Agent: `armap-replication/0.1 (research replication; github.com/andrewtjin)`. Retries back
off exponentially (5 s doubling, up to 7 tries) on 429, 5xx and network errors.

## Scope and tags

- **Alignment Forum:** every post with `af:true` (terms `view:"new", af:true`), regardless of tags.
- **LessWrong:** posts with the core tag **"AI"** (`_id sYm3HiWcfZvrGu3ui`, slug `ai`, `core: true`).
  It is LessWrong's single core AI topic; narrower tags ("AI Risk", "AI Governance",
  "AI Safety" `ai-safety-2`, "AI Alignment" `ai-alignment-4`) are much smaller and not needed as
  a prefilter. LW posts that are AF posts (`af:true` or an `_id` found in the AF scrape) are
  dropped from `lesswrong`; they appear once, as `source='alignmentforum'`, `doc_id='af:<_id>'`.
- **EA Forum:** posts with the core topic **"AI safety"** (`_id oNiQsBHA3i837sySD`, slug
  `ai-safety`, `core: true`), the forum's top-level AI topic. Narrower EA tags
  ("AI alignment", "AI governance", "Artificial intelligence") were not added.
- Tag ids were found with `tags(input:{terms:{view:"tagBySlug", slug:...}})`. The tag filter is
  server-side: `filterSettings:{tags:[{tagId:..., filterMode:"Required"}]}`. Check on LW 2024-06:
  the server filter, the `tagRelevance` view and client-side filtering of all posts
  each gave 192 posts.
- Tag `postCount` (LW "AI" 22,009; EA "AI safety" 7,249) is higher than what the public API returns
  (16,112 and 5,471 here). The counts include posts the API does not serve (drafts, rejected or
  deleted posts).

Exclusions (applied when the parquet is built; the raw checkpoints keep everything returned):
- events (`armap.scrape_forums.is_event`, one definition shared with the v1 loader): `isEvent`
  true; a tag whose slug/name is `event`, `events`, `external-events` (LW/AF "External Events")
  or `events (community)` (v1's event tag); a `pageUrl` whose path contains `/events/`
  (ForumMagnum's route for event posts); or v1's title prefix `[Event]` / `[Weekly Event]`
  (case-insensitive, after stripping whitespace; same regex as `data_v1.EVENT_TITLE`). `None`
  entries in `tags` are skipped. EA "Events on the EA Forum" was checked and kept: it tags essay
  and debate-week entries, not event announcements. "LessWrong Event Transcripts" is kept too.
  Effect of the URL and title rules on this scrape: every `/events/` post already had `isEvent`
  (AF 7, LW 83, EA 47); the title prefix newly drops 7 posts (AF 5 "Alignment Research Coffee
  Time" posts, EA 2; the 4 LW matches are AF posts and were already left to the AF source).
- drafts, unlisted, unapproved (`status != 2`): the `new` view already leaves these out (0 found).
- posts dated after 2026-10-31 23:59:59 UTC; one LW record with an empty `_id`.

## Date windows and pagination

- ForumMagnum silently caps `limit` at **5000** (measured: `limit:20000` returned 5000).
  Results near the cap can come back a few rows short (seen: 4,992 for `limit:5000`), so being
  below the cap does not prove a window is complete.
- Windows are calendar months from 2005-01 to 2026-10 (262 per forum). Each query asks for
  `after = month start - 1 day`, `before = month end + 1 day` (UTC), `limit:5000`, and rows are
  re-filtered client-side to `[month start, next month start)` by `postedAt`, so how the server
  treats boundaries and time zones does not matter.
- Check: a query that returns at least 1000 raw rows is split in half, recursively. No
  window needed a split. The largest padded raw row counts were AF 105, LW 627 (2026-09),
  EA 153.
- Bodies: some list rows come back with `contents: null` (60 posts). They are re-fetched one at a time
  through `post(input:{selector:{_id}}) { result { htmlBody } }`, which returned the body
  (AF 12, LW 38, EA 9; the 60th is the LW record with an empty `_id`).
- The 2026-10 windows were re-fetched at 2026-11-01T00:58-00:59Z, after the cutoff day ended.

## Fields and text

Fetched per post: `_id title slug postedAt pageUrl af isEvent draft unlisted status baseScore
commentCount wordCount user{displayName} coauthors{displayName} tags{_id name slug}
fmCrosspost{isCrosspost hostedHere foreignPostId} contents{html}`.

Canonical columns follow docs/PAPER_SPEC.md section 4: `authors` = main author then coauthors
(empty for 301 posts whose user account is gone: AF 13, LW 149, EA 139); `abstract` is null
(the embedding step applies `forum_abstract`). Extra columns: `base_score`, `comment_count`,
`word_count`, `crosspost_foreign_id` (set on 1,959 posts, crossposted between LW/AF and the EA Forum;
use it for cross-forum dedup). The parquet is written with an explicit Arrow schema
(`armap.scrape_forums.SCHEMA`), so all-null canonical columns keep their string/list types;
`word_count` is a nullable int64 (6 nulls).

HTML to text (lxml): each block element (p, li, headings, blockquote, pre, table rows, divs...)
becomes one paragraph, with paragraphs separated by `\n\n` and whitespace collapsed. Footnote
reference markers, back-links and the footnote section are removed, both for classed markup
(`footnote-reference`, `footnotes`, ...) and for legacy unclassed markdown footnotes (same-page
`#fn...` / `about:blank#fn...` links, `#fnref` back-links, `li` items with an `fn...` id or a
back-link). Footnote text is therefore not in `text`. Rendered MathJax is replaced with its
LaTeX source (the `aria-label`). Images, styles, scripts and iframes are dropped.

## Counts (build of 2026-11-01)

| source | posts kept | raw returned | events dropped | other drops | empty body | empty rate | earliest | latest |
|---|---|---|---|---|---|---|---|---|
| alignmentforum | 4,676 | 4,694 | 18 | 0 | 76 | 1.62% | 2009-07-27 | 2026-10-31 21:37Z |
| lesswrong | 12,515 | 16,112 | 112 | 3,484 AF overlap, 1 empty id | 67 | 0.54% | 2007-01-01 | 2026-10-31 20:47Z |
| eaforum | 5,422 | 5,471 | 49 | 0 | 27 | 0.50% | 2013-08-23 | 2026-10-30 15:37Z |
| total | 22,613 | | | | 170 | | | |

Empty bodies are link posts or posts with no body text (`wordCount` <= 50 for all of them).

**AF posts dated <= 2022-03-21: 2,147** after event exclusion (2,156 before). The paper analyzed
2,138 at its GreaterWrong snapshot of that date.

Posts per year:

| year | AF | LW (AI, non-AF) | EA (AI safety) |
|---|---|---|---|
| 2007 | 0 | 5 | 0 |
| 2008 | 0 | 22 | 0 |
| 2009 | 1 | 8 | 0 |
| 2010 | 1 | 11 | 0 |
| 2011 | 1 | 15 | 0 |
| 2012 | 0 | 25 | 0 |
| 2013 | 1 | 18 | 1 |
| 2014 | 22 | 38 | 2 |
| 2015 | 161 | 32 | 3 |
| 2016 | 122 | 5 | 5 |
| 2017 | 167 | 19 | 22 |
| 2018 | 257 | 74 | 17 |
| 2019 | 372 | 52 | 45 |
| 2020 | 441 | 229 | 106 |
| 2021 | 522 | 313 | 155 |
| 2022 | 706 | 1,175 | 698 |
| 2023 | 731 | 2,367 | 1,186 |
| 2024 | 422 | 1,689 | 853 |
| 2025 | 540 | 2,786 | 1,185 |
| 2026 (to Oct 31) | 209 | 3,632 | 1,144 |

## Completeness audit (2026-11-01)

The scrape was checked against the live APIs on 2026-11-01, after the build. Each window was
queried again with the scraper's own filters (AF `af:true`; LW and EA the same required tag ids;
same padding and client-side window filter; drafts, unlisted posts and shortform left to the
server's defaults, as in the scrape). Windows: calendar months 2024-01..2026-10, calendar years
2015..2023, and one window per forum for everything before 2015 (2005-01-01 to 2015-01-01,
queried 2026-11-01T11:58Z with `view:"new"` and `view:"old"` only). There were three methods per window: `view:"new"` on the forum's own host (the
scraper's query), `view:"old"` (the reverse sort), and for AF also `view:"new", af:true` on the
LessWrong host. EA was queried on `forum-bots` because the public host still serves the Vercel
challenge. Requests were 1 s apart (2 s for EA), with the scraper's back-off on 429 and 5xx.

Result: in every forum-window and with every method, the live `_id` set equals the raw
checkpoint `_id` set (0 missing, 0 extra). With `keep_post` and the AF-overlap rule applied, the
live set equals the parquet in every window. The only differences before this rebuild were the 7
title-prefix events above. No query came near the 1000-row split threshold.

| forum | year | live `new` | live `old` | live LW host | scraped raw | live kept | parquet |
|---|---|---|---|---|---|---|---|
| AF | before 2015 | 26 | 26 | | 26 | 26 | 26 |
| AF | 2015-2023 | 3,491 | 3,491 | 3,491 | 3,491 | 3,479 | 3,479 |
| AF | 2024 | 425 | 425 | 425 | 425 | 422 | 422 |
| AF | 2025 | 543 | 543 | 543 | 543 | 540 | 540 |
| AF | 2026 (to Oct 31) | 209 | 209 | 209 | 209 | 209 | 209 |
| LW | before 2015 | 144 | 144 | | 144 | 142 | 142 |
| LW | 2015-2023 | 6,685 | 6,685 | | 6,685 | 4,266 | 4,266 |
| LW | 2024 | 2,084 | 2,084 | | 2,084 | 1,689 | 1,689 |
| LW | 2025 | 3,341 | 3,341 | | 3,341 | 2,786 | 2,786 |
| LW | 2026 (to Oct 31) | 3,857 | 3,857 | | 3,857 | 3,632 | 3,632 |
| EA | before 2015 | 3 | 3 | | 3 | 3 | 3 |
| EA | 2015-2023 | 2,262 | 2,262 | | 2,262 | 2,237 | 2,237 |
| EA | 2024 | 860 | 860 | | 860 | 853 | 853 |
| EA | 2025 | 1,198 | 1,198 | | 1,198 | 1,185 | 1,185 |
| EA | 2026 (to Oct 31) | 1,148 | 1,148 | | 1,148 | 1,144 | 1,144 |

LW "live kept" and "parquet" exclude LW posts that are AF posts (AI-tagged LW posts with `af:true`).

**The low 2026 AF count is genuine.** AF posts per month (live = parquet): 2025-01..06 54, 50,
62, 49, 37, 56; 2025-07..12 48, 47, 32, 20, 37, 48; 2026-01..10 25, 22, 20, 22, 17, 20, 34,
14, 21, 14. Three independent queries agree, including `af:true` counted on the LessWrong host.
The site shows a likely cause. Among AI-tagged LW posts that are not on AF, those with a pending
"suggest for Alignment Forum" vote and no moderator review numbered 2 of 286 in 2025-03 (both
reviewed), 12 of 332 in 2026-03 (none reviewed) and 15 of 597 in 2026-09 (none reviewed). So
fewer posts are being moved to AF, while AI-tagged LW volume rose. Such posts are in the
`lesswrong` source, not lost.

**Slugless links.** `https://<forum>/posts/<id>` (no slug) was requested with GET, following
redirects, for 5 posts per forum (spread over the date range). AF and LW: 10/10 returned 200
without a redirect, and each page's `<link rel="canonical">` is `/posts/<same id>/<that post's
slug>` with the expected title. EA: the public host answers scripted GETs with the Vercel
challenge (429), so it cannot be checked by script. The same 5 paths on `forum-bots` returned
200, each page embedding `/posts/<same id>/<that post's slug>`. Slugless links therefore
resolve to the right post on all three forums (EA in a browser, which passes the challenge).
