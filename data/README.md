# Data: rebuild guide

Everything under `data/` is gitignored and rebuilt by the numbered scripts. This page is the
single guide for that rebuild. The detailed notes per source stay where they were written:
[`docs/data_v1.md`](../docs/data_v1.md) (v1.0 dataset), [`docs/data_forums.md`](../docs/data_forums.md)
(forum scrape), [`docs/data_arxiv.md`](../docs/data_arxiv.md) (arXiv metadata) and
[`docs/pipeline.md`](../docs/pipeline.md) (analysis steps). Where this page and those notes
disagree on a count, the notes and the files in `outputs/` are the record of what was built.

## What ends up on disk

| path | size (this build) | written by | contents |
|---|---|---|---|
| `raw/v1_2022/alignment_texts.jsonl` | 1.2 GB | download | the v1.0 dataset of Kirchner et al. (2022), 40,200 JSON lines |
| `raw/forums/<forum>/<YYYY-MM>.jsonl` | 1.0 GB | `02_scrape_forums.py` | raw GraphQL rows per forum and month, `_manifest.json` per forum, `_summary.json` |
| `raw/arxiv/` | 4.2 GB | `03_arxiv_meta.py` | pinned Hugging Face snapshot, normalized shards, API gap fill, StampyAI list, `build_stats.json`, `report.json`, `snapshot_pin.json` |
| `interim/v1_docs.parquet` | 184 MB | `01_load_v1.py` | 40,182 v1 documents in the canonical schema, with `paper_set`, `is_event`, `alignment_text`, `confidence_score`, `has_alignment_newsletter` |
| `interim/forums_2026.parquet` | 170 MB | `02_scrape_forums.py` | 22,613 posts: AF 4,676, LessWrong (AI tag, non-AF) 12,515, EA Forum (AI safety tag) 5,422 |
| `interim/arxiv_meta.parquet` | 1.5 GB | `03_arxiv_meta.py build` | 3,233,527 arXiv papers, 1986-04-25 to 2026-10-29 |
| `interim/csai.parquet` | 169 MB | `03_arxiv_meta.py build` | 210,086 papers with cs.AI among their categories, to 2026-10-31 |
| `interim/quantum_baseline_2022.parquet` | 0.7 MB | `03_arxiv_meta.py build` | 1,000 quant-ph papers, 2022-04-08 to 2022-05-31 (the paper's negative baseline) |
| `interim/stampy_arxiv_curated.parquet` | 0.2 MB | `03_arxiv_meta.py stampy` | 1,743 curated alignment arXiv ids from the StampyAI dataset |
| `interim/embeddings/allenai-specter-fp32/`, `-fp16/` | 0.75 GB | `10_embed.py`, and 20/30/35/40 on cache misses | SPECTER vectors, keyed by `doc_id` and the sha1 of the input string |
| `interim/scores/` | 14 MB | `35_build_corpus.py` | classifier score of every candidate document, per pool, plus `build_report.json` and `fp16_check.json` |
| `interim/analysis_extended.parquet` | 153 MB | `35_build_corpus.py` | the extended analysis set: 39,979 documents with `admission_route` |

All parquets share the canonical schema of [`docs/PAPER_SPEC.md`](../docs/PAPER_SPEC.md) section 4.

## Before you start

- Python 3.12 and [uv](https://docs.astral.sh/uv/). `uv sync` installs the locked environment,
  including torch built for CUDA 12.8. An NVIDIA GPU is needed for practical embedding times; the
  figures below were measured on an RTX 4070 Laptop GPU (8 GB).
- About 9.5 GB free disk for `data/` (6.3 GB raw, 2.9 GB interim).
- **Paths containing `[`.** On this Windows setup, GPU code run from a path that contains `[`
  aborts with `cannot load symbol cudnnGetVersion`. If the repo path has a `[` in it, create a
  junction without one and run every script from there with the venv's Python:

  ```powershell
  New-Item -ItemType Junction -Path C:\armap -Target "C:\path\to\[folder]\alignment-research-mapping"
  ```
  ```bash
  cd /c/armap && ./.venv/Scripts/python.exe scripts/01_load_v1.py
  ```

  On paths without `[`, `uv run python scripts/<name>.py` from the repo root is equivalent. The
  commands below use `python` for whichever of the two applies.
- **Long steps** are resumable. Each writes checkpoints and exits early (exit code 3) when its time
  budget runs out; rerun the same command until it reports completion. To keep each call short:
  `timeout 520 python scripts/<name>.py ...; echo exit=$?`.

## Steps

### 1. v1.0 dataset (Kirchner et al. 2022)

The release is no longer at its original address (the-eye.eu). The Internet Archive kept a copy:

```bash
mkdir -p data/raw/v1_2022
curl -sSL --retry 5 -C - -o data/raw/v1_2022/alignment_texts.jsonl \
  "http://web.archive.org/web/20231017184706id_/https://the-eye.eu/public/AI/Alignment/moirage_alignment-research-dataset/alignment_texts.jsonl"
python scripts/01_load_v1.py          # about 1 minute
```

- The download is resumable (`-C -`); repeat it until the file is exactly **1,221,873,388 bytes**,
  sha256 `69ed8e90343b575c6452506d40b2f6d52eb722a62ac4d636314a573a1383cc20`
  (Last-Modified 2022-06-06 10:10:30 GMT). `01_load_v1.py` checks size and hash
  (`--skip-sha` skips the hash only).
- Writes `interim/v1_docs.parquet` (40,182 rows after 16 exact duplicates and 2 repeated arXiv ids
  are merged) and `outputs/faithful_2022/table1_counts.csv`.
- Events: a forum post is an event if it has the `Events (Community)` tag, an `[Event]` /
  `[Weekly Event]` title prefix or a `/events/` URL (AF 10, LessWrong 1,723).
- Paper sets (`paper_set`): `af_2022` 2,001 (AF dated <= 2022-03-21, non-event), `arxiv_level0`
  602 (confidence_score == 1.0), `arxiv_level1` 1,966, `csai_filtered` 4,442, `lw_baseline`
  26,535 (LessWrong, non-event). The 2022 analysis uses all 2,127 non-event AF posts, not
  `af_2022`; see [`REPORT.md`](../REPORT.md) section 1.2 and `docs/data_v1.md`.

### 2. Forums to 2026-10-31

```bash
timeout 520 python scripts/02_scrape_forums.py; echo exit=$?   # repeat until "all forums complete"
python scripts/02_scrape_forums.py --refresh-last              # once the cutoff day has ended in UTC
python scripts/02_scrape_forums.py --build-only                # rebuild the parquet from checkpoints (1-2 min)
```

- Endpoints: `alignmentforum.org/graphql` and `lesswrong.com/graphql` (1 s between requests),
  `forum-bots.effectivealtruism.org/graphql` (2 s, the EA Forum's robots.txt crawl delay; the main
  host answers scripts with a bot challenge). Links are rewritten to `forum.effectivealtruism.org`.
- Scope: every AF post; LessWrong posts with the core "AI" tag; EA Forum posts with the core
  "AI safety" topic. Events (same rule as v1, plus the forums' own `isEvent` flag and event tags),
  drafts and posts after 2026-10-31 23:59:59 UTC are dropped when the parquet is built; the raw
  checkpoints keep everything returned.
- Months are fetched one at a time (262 windows per forum, 2005-01 to 2026-10). `--forum NAME`
  limits a run to one forum. The build of 2026-11-01 took about 1.5 hours of wall time with the
  three forums running at once.
- Check: `interim/forums_2026.parquet` has 22,613 rows (AF 4,676, LW 12,515, EA 5,422) and
  1,959 posts with `crosspost_foreign_id`.
- **Completeness audit (2026-11-01).** Every month from 2024-01 to 2026-10 and every year from
  2015 to 2023 was queried again against the live APIs, sorted both ways (and for AF also through
  the LessWrong host). In every window the live post ids equal the scraped ids: 0 missing, 0
  extra. The low AF count for 2026 (209 posts to October) is therefore real; fewer LessWrong posts
  are being promoted to AF. Slugless links (`/posts/<id>`) resolve to the right post on all three
  forums. Details: [`docs/data_forums.md`](../docs/data_forums.md#completeness-audit-2026-11-01).

### 3. arXiv metadata, cs.AI, quantum baseline, StampyAI list

```bash
python scripts/03_arxiv_meta.py snapshot    # 2.6 GB Hugging Face download at the pinned commit, about 1 min
python scripts/03_arxiv_meta.py normalize   # about 1-2 min (6 processes)
timeout 520 python scripts/03_arxiv_meta.py gap; echo exit=$?   # repeat until exit 0; about 1 h in this build
python scripts/03_arxiv_meta.py build       # arxiv_meta, csai, quantum; about 7 min
python scripts/03_arxiv_meta.py stampy
python scripts/03_arxiv_meta.py report      # data/raw/arxiv/report.json
```

- Snapshot: `librarian-bots/arxiv-metadata-snapshot`, commit
  `c428226b689a0e17db2cd55265133b9eca15d97f` (2026-10-27), pinned in `raw/arxiv/snapshot_pin.json`.
  To move to a newer snapshot, delete the pin and `raw/arxiv/{hf_snapshot,normalized,api_gap}/`.
- Gap fill: the arXiv API, one query per UTC day from 3 days before the snapshot's newest record to
  the cutoff, then a sweep of missing id numbers in each month prefix the gap touches (papers held
  in moderation). Papers submitted after 2026-10-29 18:00 UTC were not announced on the run date;
  rerun `gap` and `build` to pick them up (empty days are re-queried).
- StampyAI: `arxiv.jsonl` from `StampyAI/alignment-research-dataset`, commit
  `f49f467a16f5126e984a53967203e94b82d1bd70` (frozen 2023-11-16).
- Checks: `arxiv_meta` 3,233,527 rows; `csai` 210,086 (47,973 dated <= 2022-06-04); quantum 1,000;
  StampyAI 1,743 unique ids, all present in `arxiv_meta`. Missing `doi` and `journal_ref` values
  are null, not the string `'nan'`. Yearly cs.AI counts were checked against the live API (2019:
  4,760; 2023: 21,862).

### 4. Embeddings (optional warm-up)

```bash
timeout 520 python scripts/10_embed.py data/interim/v1_docs.parquet; echo exit=$?   # repeat until "all cached"
```

- Model `sentence-transformers/allenai-specter`, input `title [SEP] abstract`; forum posts use the
  first 2-5 paragraphs (`armap.text.forum_abstract`). The cache key is `doc_id|sha1(input)`, so a
  changed text re-embeds and a grown corpus embeds only the new documents.
- Steps 20, 30, 35 and 40 embed cache misses themselves, so this step only front-loads the work.
  Measured: fp32 about 70 docs/s (40,182 v1 documents take about 10 minutes); fp16 about
  190-250 docs/s. fp16 is used for the large extended pools after a check against fp32
  (256 documents: minimum cosine 0.999999, largest classifier-score difference 0.003).

### 5. Analysis steps that write to `data/interim/`

`35_build_corpus.py` scores every candidate pool with the paper's classifier and writes
`interim/scores/` and `interim/analysis_extended.parquet` (about 15 minutes of fp16 embedding from
an empty cache, in 480 s chunks). It needs the classifier from step 30
(`outputs/faithful_2022/classifier/model.joblib`); the order of all analysis steps is in the
[README](../README.md#rebuild-from-scratch). Checks after the build
(`outputs/faithful_extended/corpus_report.json`): 39,979 documents, no duplicate doc_id, URL, post
id or arXiv id, and routes `v1_af` 2,127, `af_member_new` 2,549, `v1_level0` 602, `v1_classifier`
4,415, `stampy_curated` 437, `classifier_csai` 20,390, `classifier_forum` 9,459. By `source`
column: AF 4,524, LessWrong 7,540, EA Forum 2,071, arXiv 25,844; 8,098 records from v1.0 and
31,881 newly collected. Cleaning removed 2,076 EA crossposts, 21 LW/AF same-post records and 6
`[deleted]` placeholder posts.

## Tests

```bash
python -m pytest -q
```

220 tests pass. Tests marked `data` read the real parquets and are skipped when they are absent.

## Known data issues

- v1 forum records carry one author per post; co-authors are only in the 2026 scrape.
- The v1.0 release lacks 105 of the paper's 707 level-0 papers and ships no quantum baseline (the
  baseline here is re-collected).
- The `/events/` URL rule removes 1,589 v1 LessWrong meetup posts that have neither the event tag
  nor the title prefix, so `lw_baseline` (26,535) is 1,717 below the paper's LessWrong count
  (28,252), which is close to the raw release (28,259). The baseline is not used in the analysis.
- The forums' tag pages count more posts than their APIs serve (LessWrong "AI" 22,009 vs 16,112;
  EA "AI safety" 7,249 vs 5,471); the difference is drafts and rejected or deleted posts.

## Provenance and terms

- **v1.0 dataset:** released with Kirchner et al. (2022) and recovered from the Internet Archive's
  copy of the-eye.eu. It is not redistributed here; the documents in it belong to their authors.
- **Forum posts** (Alignment Forum, LessWrong, EA Forum): content belongs to its authors and is
  used under each forum's terms. It is not redistributed here; only titles, author names, dates
  and links appear in `outputs/` (the interactive maps, assignment tables and cluster evidence).
- **arXiv metadata:** the arXiv metadata snapshot is released under CC0 1.0 (as stated in the
  snapshot's dataset card). Full texts are not used.
- **StampyAI list:** only arXiv ids and metadata are taken from
  `StampyAI/alignment-research-dataset`; see that repository for its terms.
