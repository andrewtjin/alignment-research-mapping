# v1.0 dataset (Kirchner et al. 2022) -> canonical schema

## Rebuild

```bash
mkdir -p data/raw/v1_2022
curl -sSL --retry 5 -C - -o data/raw/v1_2022/alignment_texts.jsonl \
  "http://web.archive.org/web/20231017184706id_/https://the-eye.eu/public/AI/Alignment/moirage_alignment-research-dataset/alignment_texts.jsonl"
# re-run the same command to resume; complete at exactly 1,221,873,388 bytes
uv run python scripts/01_load_v1.py        # about 1 minute; --skip-sha skips the hash check
```

- `alignment_texts.jsonl`: 1,221,873,388 bytes, 40,200 JSON lines,
  sha256 `69ed8e90343b575c6452506d40b2f6d52eb722a62ac4d636314a573a1383cc20`.
- Outputs: `data/interim/v1_docs.parquet` (40,182 rows, canonical schema of PAPER_SPEC section 4 plus extra columns) and `outputs/faithful_2022/table1_counts.csv`.
- Code: `src/armap/data_v1.py` (loader, text conversion, ids, dedup, paper sets, Table 1), `scripts/01_load_v1.py` (driver; checks size and sha256 first).

## Source survey (raw lines)

| raw `source` | n | shape |
|---|---|---|
| `lesswrong` | 28,259 | GreaterWrong scrape: `id, title, authors (str), date_published 'YYYY-MM-DDTHH:MM', score, omega_karma, votes (str), tags ('/'-joined str), url, text, comments` |
| `arxiv` | 7,012 | `paper_version` (id+version), `authors` list, `date_published 'YYYY-MM-DD HH:MM:SS+00:00'`, `abstract`, `categories`, `primary_category`, `citation_level` ('0'/'1' as str), `alignment_text` (pos/neg/unlabeled), `confidence_score` (float), `text` (pandoc LaTeX), bibliography; some with `arxiv_citations`, `alignment_newsletter` |
| `alignment forum` | 2,138 | same fields as `lesswrong` |
| (no `source`) | 487 | greaterwrong.com concepts 220, stampy.ai 132, cold-takes.com 111, generative.ink 17, gwern.net 7; named by URL domain |
| `https://intelligence.org` and 8 other blogs | 1,163 total | WordPress/RSS (`published` RFC 822, `authors` list of `{name}`, `tags` list of `{term}`) |
| `youtube` 457, `audio-transcripts` 37 | | transcripts; youtube has no date or URL |
| `nonarxiv_papers` 244, `reports` 78 | | grobid PDFs with `abstract`, `citation_level`='0', mostly no date |
| `arbital.com` 223, `carado.moe` 59, `distill` 49, `ebook` 22, `waitbutwhy.com` 2, `GitHub`, `manual`, `curriculum` 1 each | | |

Fields as they appear:
- **authors**: forum posts have one display-name string (co-authors are not in v1); stored as a one-element list. arXiv and papers: list of names. Blogs: list of `{name}`.
- **tags**: forum tags as one `/`-joined string, split on `/`. 396 of 2,138 AF posts have no tags.
- **citation_level**: arXiv only (`'0'` 5,046, `'1'` 1,966); also `'0'` on nonarxiv_papers/reports.
- **alignment_text**: arXiv only: level-0 `pos` 959, `neg` 118, `unlabeled` 3,968, missing 1; level-1 all `unlabeled`.
- **confidence_score**: arXiv only. Exactly `1.0` on 603 level-0 `pos` papers; between 0.7482 and 0.9997 on all other level-0 papers (356 `pos`, 118 `neg`, 3,968 `unlabeled`); `0` on every level-1 paper.
- **text**: forum text is markdown-like, usually one paragraph per line, often with a GreaterWrong `Contents` list first. Some posts (mostly LaTeX-origin) are hard-wrapped instead: paragraphs separated by blank lines, lines wrapped at about 70 characters. 732 forum posts are body-less link posts (only `Link post`) and 7 LW posts have no text at all. 5,366 raw arXiv records have empty full text (5,364 after merging id repeats); all arXiv records have title and abstract.
- **No quantum-physics baseline** in v1.0: only 7 records have primary category quant-ph.

## Normalization

- `doc_id`: `af:`/`lw:` + post id (`id` field; regex on `/posts/<id>` as fallback); `arxiv:` + version-stripped id (from `url`, `paper_version` or `source_file`); else `v1:<source>:<sha1>` of the first of url, title, text that is non-empty and unique within the source.
- `source`: `alignmentforum`, `lesswrong`, `arxiv`, `lesswrong_concepts`, or the v1 name without `https://`/`www.`. The raw value is kept in `raw_source`.
- Forum text: HTML to text only when a real closing tag or `<br>` is present (math such as `0<a<1` or `<p\inf` is not HTML; parsing it as HTML deleted text in 14 posts), with stray `<` escaped first; block tags (`p`, `div`, `li`, `br`, headings, tables and the like) break lines and inline tags (`em`, `a`, `sup` and the like) do not. `Link post` marker and leading `Contents` list dropped. Hard-wrapped posts (at least 5 mid-sentence breaks, at least 10% of lines, median line under 90 characters; 59 AF, 597 LW raw records) have soft-wrapped lines joined, so every paragraph is one unit for `forum_abstract`. Markdown removed (links to their text, images, headers, bullets, emphasis; escaped `\*` and `\_` kept as literal characters), paragraphs joined with blank lines. Other sources: newlines normalized, 3+ newlines collapsed to a blank line.
- Dates parsed to UTC (forum times taken as UTC); years before 1900 are placeholders and become null (1 ebook dated `0101-01-01`). Empty texts become null (61 AF, 678 LW, 5,364 arXiv, 1 other). The GitHub book takes its title from `book_title`.
- Extra columns: `paper_set, is_event, raw_source, alignment_text, confidence_score, score, omega_karma, votes, primary_category, doi, has_alignment_newsletter`.
- Dedup: 16 exact duplicates dropped (14 cold-takes.com with blank title and identical URL and text, 1 AF, 1 LW). 2 repeated arXiv ids keep the first record (`1312.6114`; `2108.09404`, whose grobid PDF copy is dropped); the kept record had empty text in both cases, so it takes the full text of the dropped copy. 40,200 lines become 40,182 rows.

## Paper sets (`paper_set`)

| set | rule | n |
|---|---|---|
| `af_2022` | AF, dated <= 2022-03-21, not an event | 2,001 |
| `arxiv_level0` | arXiv, citation_level 0, confidence_score == 1.0 | 602 |
| `arxiv_level1` | arXiv, citation_level 1 | 1,966 |
| `csai_filtered` | arXiv, citation_level 0, 0 < confidence_score < 1 | 4,442 |
| `lw_baseline` | LessWrong, not an event | 26,535 |
| `quantum` | not in v1.0 | 0 |

Evidence:
- **Events**: the only tag-based event signal is `Events (Community)` (AF 1, LW 129). AF also has 5 `[Event]`/`[Weekly Event]` coffee-time posts without the tag. Posts served under `/events/` (ForumMagnum's event route) are events too, and neither signal catches 4 AF and 1,589 LW of them, so `is_event` = tag OR title prefix OR `/events/` URL (AF 10, LW 1,723). The 4 AF ones are all dated before 2022-03-21, so `af_2022` drops from 2,005 to 2,001 and the main faithful set's AF posts from 2,131 to 2,127.
- **Level-0 vs classifier-added**: the classifier scores are continuous. 1.0 is a placeholder for curated papers. All 4,442 papers with fractional scores are cs.AI (one exception), and their minimum score (0.7482) sits at the paper's 0.75 cut. Of the 602 papers scored 1.0 (after dedup), 347 are not cs.AI. So `alignment_text` reads as a later manual review of classifier output (pos/neg/unlabeled), not as the level-0 label. 27 classifier-added papers score between 0.7482 and 0.75, which looks like rounding at the threshold.
- `confidence_score` is 0 for every level-1 paper. Level-0 records carry `arxiv_citations`, the source of level-1. 181 level-1 papers are cited by no v1 level-0 record.

## Table 1 (`outputs/faithful_2022/table1_counts.csv`)

- Columns: `paper_count`, `our_count` (raw release records: the deduplicated records of the row plus the 18 duplicates they absorbed), `diff` (`our_count - paper_count`), `analysis_count` (deduplicated records; for the AF and LessWrong rows only non-event posts, the counts the analysis sets use: AF 2,127, LW 26,535) and `note`. The quantum row is filled by `20_faithful_2022.py` (1,000 in both count columns).
- 24 of the 30 per-source rows match the paper exactly as raw counts, the re-collected quantum 1,000 included; 22 match on `analysis_count` (AF and cold-takes.com match only raw). Examples: every blog, youtube 457, arbital 223, stampy 132, distill 49, transcripts 25+12, and the newsletter 420 (records that carry `alignment_newsletter` metadata; there are no standalone newsletter records). cold-takes.com is 111 raw (97 after dedup), so **Table 1 reports counts of the June 2022 published release, not the analysis snapshot.**
- AF: 2,138 raw = paper, but the release runs to 2022-06-03. 126 posts are dated after 2022-03-21, and the date-filtered `af_2022` has 2,001 (2,011 including events). The date filter does **not** reproduce 2,138. The paper's N is the full June count.
- LW: 28,259 raw against the paper's 28,252 (7 more). Events were evidently not removed from the Table 1 count (134 tag or title events; 1,723 once `/events/` URLs count). Event filtering applies to the analysis set, not to Table 1: the `lesswrong.com` row's `analysis_count` is `lw_baseline`, 26,535.
- arXiv level-0: 707 is **not** the `citation_level == 0` count (5,046 raw). It is not `alignment_text == pos` (959) or score == 1.0 (603) either. Level-1: 1,966 against 1,679 (+287). cs.AI filtered: 4,443 raw (4,442 after dedup) against 4,621 (-178). arXiv overall is 7,010 after dedup against the paper's 707+1,679+4,621 = 7,007. Same total, different split. A search over conjunctions of up to three record fields finds only arbitrary hits (e.g. `pos` & score >= 0.8 & dated before 2020-12-31 = 707), none with a plausible meaning.
- Lesser gaps: Concepts Portal 220 vs 227; pdf-only 322 vs 323 (adding `manual` gives 323).
- Title+abstract coverage: level-0 602/602, level-1 1,966/1,966, csai_filtered 4,442/4,442. Quantum is absent from v1.0; the baseline is re-collected in `data/interim/quantum_baseline_2022.parquet` (1,000 papers).

## The 3,201 of Table 2

Tested against v1 (AF variants x arXiv variants):

| choice | n | vs 3,201 |
|---|---|---|
| af_2022 + arxiv_level0 | 2,603 | -598 |
| AF all dates (2,137) + level-0 score 1.0 (602) | 2,739 | -462 |
| AF all dates + level-0 `pos` (958) | 3,095 | -106 |
| AF all dates non-event (2,127) + level-0 `pos`+`neg` (1,076) | 3,203 | +2 (closest) |
| AF raw (2,138) + level-0 `pos`+`neg` | 3,214 | +13 |
| af_2022 + all level-0 incl. classifier-added (5,044) | 7,049 | far |

- LW crossposts cannot explain it: v1 LW shares no post id with AF, and only 43 AF titles reappear in LW.
- No v1 choice gives exactly 3,201. One reading is exact in the paper's own numbers: **2,138 AF (full June release) + 707 level-0 + 356 classifier-added papers reviewed as `pos` = 3,201**, i.e. AF plus every arXiv paper labelled alignment.
- In v1, `pos` totals 958. That is 105 short of 707 + 356 = 1,063, exactly the level-0 shortfall (707 - 602 = 105).
- Most likely, then, Table 2 clustered all AF posts with no date cut and all `pos` arXiv papers, and about 105 curated level-0 papers are missing from the v1 release.
