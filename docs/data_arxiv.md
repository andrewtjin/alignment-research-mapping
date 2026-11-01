# arXiv metadata

Code: `src/armap/arxiv_meta.py`, `scripts/03_arxiv_meta.py`. Raw data: `data/raw/arxiv/` (gitignored).

## Route

1. **Snapshot.** Hugging Face mirror of the Cornell/Kaggle arXiv metadata snapshot,
   `librarian-bots/arxiv-metadata-snapshot` (weekly sync, 11 parquet shards, 2.6 GB),
   pinned to commit `c428226b689a0e17db2cd55265133b9eca15d97f` (2026-10-27 11:10 UTC).
   Contents: 3,224,635 records, newest `update_date` 2026-10-23, newest first-version
   submission 2026-10-22 17:59:58 UTC. Chosen because it is all categories in one
   download that takes about a minute, against days for a full OAI-PMH harvest.
2. **Gap fill.** arXiv API (`export.arxiv.org/api/query`), one query per UTC day,
   `submittedDate:[YYYYMMDD0000 TO YYYYMMDD2359]`, from 2026-10-19 (3 days before the
   snapshot's newest record) to 2026-10-31. Pages of 500, 3.1 s between requests; each
   day is re-fetched until the row count equals `totalResults`. 14,699 papers; 5,886
   of them were already in the snapshot and are replaced by the fresher API record.
   Days with 0 papers (not yet announced) are re-queried on every `gap` run.
   OAI-PMH (`metadataPrefix=arXiv`, `from=`) was tried first and dropped: uncached
   `ListRecords` requests hit the CDN's 180 s first-byte timeout (HTTP 503), even when
   split by set and day, and gave 5 pages in 8 minutes.
3. **Id sweep** (end of the `gap` stage). arXiv ids are assigned at announcement, so a
   paper held in moderation gets a `2610.*` id but an older `submittedDate`, outside the
   per-day window. The sweep lists every absent number in each `yymm` prefix the gap
   touches (1 to max, plus 100 past the max), fetches them by `id_list` (100 per
   request), and stores them in `api_gap/idsweep.jsonl`. This run: 172 papers
   (v1 dates 2026-05-24 to 2026-10-28), 42 of them cs.AI; `2610.*` now has no holes
   (earlier months in the snapshot have none either).
4. **Merge.** Snapshot rows first, the first copy of a duplicated id kept (the snapshot
   carries 93 duplicate ids, all old `math-ph/` records), gap and sweep rows appended.

Gap-fill limits: the API returns new submissions only, so metadata revisions to older
papers after 2026-10-23 (new versions, added cross-lists) are not picked up. Papers
submitted after 2026-10-29 18:00 UTC were not yet announced on the run date, so the
newest `date_published` is 2026-10-29 17:59:59 UTC; 2026-10-30 and 2026-10-31 have 0
papers. Re-run `gap` then `build` once they are announced (empty day files are
re-queried automatically). 2026-10-28 has no submissions between 11:00 and 18:00 UTC;
the `2610.*` sequence for that batch is contiguous, so this is on arXiv's side.

## Normalization (`arxiv_meta.parquet`)

| column | rule |
|---|---|
| arxiv_id | version suffix stripped; `arXiv:`/URL prefixes removed; old-style ids drop the subject class (`math.GT/0309136` -> `math/0309136`) |
| title, abstract | whitespace collapsed (arXiv hard-wraps lines) |
| authors | snapshot `authors_parsed` [last, first, suffix] -> "First Last Suffix"; API `<author><name>` as given |
| categories | list; first entry is the primary category |
| date_published | first-version submission time, UTC (snapshot `versions[0].created`; API `published`) |
| date_updated | snapshot `update_date` (day precision); API `updated` |
| doi, journal_ref | whitespace collapsed, null when absent (pandas 3 reads missing snapshot strings as NaN; `clean_text` maps NaN to null, not the string `'nan'`) |

## Subsets

- `csai.parquet`: `"cs.AI" in categories` (cross-lists included, same as API `cat:cs.AI`)
  and `date_published <= 2026-10-31 23:59:59 UTC`.
- `quantum_baseline_2022.parquet`: approximates the paper's "1,000 recently published
  articles on quantum physics" (`arxiv.org/search/?query=quantum`). Rule:
  `primary_category == "quant-ph"`, `date_published < 2022-06-01 UTC`, and "quantum"
  (case-insensitive) in the title or abstract; the 1,000 newest by `date_published`
  (ties broken by id). Primary rather than any-category quant-ph keeps quantum-ML cs.AI
  cross-lists out of the negative baseline.
- `stampy_arxiv_curated.parquet`: `arxiv.jsonl` from `StampyAI/alignment-research-dataset`
  (frozen 2023-11-16; pinned to commit `f49f467a16f5126e984a53967203e94b82d1bd70`). arxiv_id parsed from the record URL; title, date_published,
  authors, categories, primary_category, url. List fields are stored there as Python
  literal strings and are parsed with `ast.literal_eval`. One row per id: the source
  repeats `2108.09293` (once undated), and the dated record is kept.
- Level-1 lookups: join level-1 arxiv ids to `arxiv_meta.parquet` on `arxiv_id`.

## Counts (run of 2026-10-31)

| item | value |
|---|---|
| arxiv_meta rows | 3,233,527 (3,224,635 snapshot - 93 dup - 5,886 replaced + 14,699 day harvest + 172 id sweep) |
| date_published range | 1986-04-25 to 2026-10-29 17:59:59 UTC |
| missing abstract / title / date | 0 / 0 / 0 |
| cs.AI rows (through cutoff) | 210,086 |
| cs.AI rows with date_published <= 2022-06-04 (paper era) | 47,973 |
| cs.AI share with primary cs.AI | 23.9% |
| quantum baseline | 1,000 rows, 2022-04-08 to 2022-05-31 |
| StampyAI curated | 1,743 rows (unique ids), all in arxiv_meta; 1 undated; 1995-05-01 to 2023-10-26 |
| v1 arXiv ids found in arxiv_meta | level-0 5,044 / 5,044; level-1 1,966 / 1,966 (unique ids in `data/interim/v1_docs.parquet`) |

cs.AI papers per year (by first-version date):

| year | n | year | n | year | n |
|---|---|---|---|---|---|
| 1993 | 6 | 2005 | 156 | 2017 | 2,817 |
| 1994 | 14 | 2006 | 169 | 2018 | 4,280 |
| 1995 | 27 | 2007 | 193 | 2019 | 4,760 |
| 1996 | 28 | 2008 | 277 | 2020 | 7,418 |
| 1997 | 20 | 2009 | 382 | 2021 | 12,525 |
| 1998 | 30 | 2010 | 477 | 2022 | 14,808 |
| 1999 | 33 | 2011 | 786 | 2023 | 21,862 |
| 2000 | 125 | 2012 | 1,135 | 2024 | 33,047 |
| 2001 | 67 | 2013 | 1,730 | 2025 | 45,163 |
| 2002 | 120 | 2014 | 1,027 | 2026 | 53,244 |
| 2003 | 133 | 2015 | 1,117 | | |
| 2004 | 165 | 2016 | 1,945 | | |

Checks against the live API (`cat:cs.AI AND submittedDate:[...]`): 2019 4,760 = 4,760;
2023 21,862 = 21,862; 2026-10-20..29 1,844 = 1,844; 2026-10-01..15 3,596 = 3,596
(3,566 before the id sweep). The `2610.*` id sequence is complete (40,657 of 40,657).

## Rerun

```
uv run python scripts/03_arxiv_meta.py snapshot    # resumable download at the pinned revision
uv run python scripts/03_arxiv_meta.py normalize   # 11 shards in parallel, ~2 min
uv run python scripts/03_arxiv_meta.py gap         # per-day API harvest + id sweep; exit 3 = re-run
uv run python scripts/03_arxiv_meta.py build       # arxiv_meta, csai, quantum, ~5 min
uv run python scripts/03_arxiv_meta.py stampy
uv run python scripts/03_arxiv_meta.py report      # writes data/raw/arxiv/report.json
```

The pin lives in `data/raw/arxiv/snapshot_pin.json`. To move to the newest snapshot
commit, delete the pin and `data/raw/arxiv/{hf_snapshot,normalized,api_gap}/`; the gap
window is then recomputed from the new snapshot. Every stage skips work already on disk.
