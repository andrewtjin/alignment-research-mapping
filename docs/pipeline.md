# Analysis pipeline

The numbered scripts in `scripts/` rebuild everything from the raw downloads. Steps 01-03 write the
canonical parquets (details in [data/README.md](../data/README.md)); steps 10-50 turn them into
the paper's analyses. Methods follow [PAPER_SPEC.md](PAPER_SPEC.md) sections 1-3; this page lists
what each step reads and writes, and where every parameter comes from.

Run everything from the repo root with `uv run python scripts/<name>.py` (on a path containing
`[`, from a junction with `./.venv/Scripts/python.exe`; see the [README](../README.md#quickstart)).
Every script is idempotent. The long ones are resumable: they stop with exit code 3 when their
time budget runs out, and the same command continues where they left off. Runtimes are rough and
were measured on an RTX 4070 Laptop GPU (8 GB).

## Steps

| step | reads | writes | rough runtime |
|---|---|---|---|
| 01 `01_load_v1.py` | `data/raw/v1_2022/alignment_texts.jsonl` | `data/interim/v1_docs.parquet`, `outputs/faithful_2022/table1_counts.csv` | about 1 min |
| 02 `02_scrape_forums.py` | forum GraphQL APIs | `data/raw/forums/`, `data/interim/forums_2026.parquet` | about 1.5 h |
| 03 `03_arxiv_meta.py` | Hugging Face arXiv snapshot, arXiv API, StampyAI | `data/raw/arxiv/`, `data/interim/{arxiv_meta,csai,quantum_baseline_2022,stampy_arxiv_curated}.parquet` | about 1.2 h |
| 10 `10_embed.py` | any canonical parquet | `data/interim/embeddings/` | about 10 min for v1 (fp32) |
| 20 `20_faithful_2022.py` | `v1_docs.parquet`, `quantum_baseline_2022.parquet`, classifier `metrics.json` | `outputs/faithful_2022/` | about 20 min |
| 30 `30_classifier.py` | `v1_docs.parquet`, `quantum_baseline_2022.parquet`, `csai.parquet`, 2022 `assignments.parquet` | `outputs/faithful_2022/classifier/` | under 10 min |
| 35 `35_build_corpus.py` | all interim parquets, classifier `model.joblib` | `data/interim/scores/`, `data/interim/analysis_extended.parquet`, `outputs/faithful_extended/corpus_report.json`, `corpus_scores` | about 15 min from an empty fp16 cache |
| 40 `40_extended.py` | `analysis_extended.parquet`, 2022 `assignments.parquet`, `data/interim/scores/`, `config/cluster_names.json` | `outputs/faithful_extended/` and `outputs/faithful_extended/elbow_k/` | about 70 min cold (4,093 s measured), about 5 min with the caches |
| 50 `50_graph.py` | the docs parquet and assignments of a run | `outputs/graph/alignment_map.html`, `outputs/graph/alignment_map_2022.html` | under 1 min each |

Order: 01, 02 and 03 (independent of each other), then 10 (optional), 20, 30, `20 --only
comparison`, 35, 40, 50. Step 30 needs the 2022 `assignments.parquet` from 20 for Fig 4f, and 20
reads the classifier metrics from 30 for the Fig 4 rows of `comparison.md`, hence the second,
short run of 20.

### 10_embed.py: SPECTER embeddings into the cache

- **Input:** any canonical parquet(s); default: every existing file among
  `data/interim/{v1_docs,forums_2026,csai,quantum_baseline_2022}.parquet`
  (`arxiv_meta.parquet`, all of arXiv, only when passed explicitly). arXiv
  metadata files keyed by `arxiv_id` alone get `doc_id = arxiv:<id-no-version>`.
  `--paper-set ...` restricts v1 rows (e.g. `af_2022 arxiv_level0 arxiv_level1`).
- **Output:** `data/interim/embeddings/allenai-specter-fp32/` (or `-fp16/` with `--fp16`):
  `shard_*.npz` (`keys`, `vecs`) and `meta.json` (model, library versions, input rule).
- **Cache key:** `doc_id|sha1(input string)`. A changed title/abstract/text
  re-embeds; a grown corpus embeds only new documents. Shards are written
  atomically every `--checkpoint` (4096) documents, so an interrupted run
  loses at most one chunk. `--max-docs N` bounds one run.
- Scripts 20-40 use the same cache and embed misses on the fly
  (`--no-embed` makes a miss an error instead).

`11_embed_smoke.py` is a GPU smoke test: it embeds 50 synthetic documents through a throwaway
cache, checks that a rerun is served from the cache, and compares fp16 with fp32.

### 20_faithful_2022.py: the paper's analysis on 2022 data

- **Input:** `data/interim/v1_docs.parquet`. Main set (`faithful.v1_main_set`): every v1 AF post
  that is not an event (2,127), the level-0 papers (`confidence_score == 1.0`, 602) and the
  classifier-added papers reviewed `alignment_text == "pos"` (356): 3,085 documents. Variants:
  (a) AF dated <= 2022-03-21; (b) main set without Alignment Newsletter digests; v0, the earlier
  AF <= 2022-03-21 + level-0 set.
- **Output:** `outputs/faithful_2022/`
  - `fig1a_articles_per_year`, `fig1b_articles_per_researcher`,
    `fig1c_researchers_per_article`, `fig2b_umap_source`, `fig2c_umap_time`,
    `fig2d_umap_clusters` (elbow inset), `fig2d_elbow`, `fig3a_umap_labeled`,
    `fig3b_cluster_counts`, `fig3c_cluster_fraction`, `fig3d_source_share`,
    `fig3e_gini`, `supfig1_wordclouds` (`.png` + `.svg` each)
  - `supfig2_map_2022.html`: the paper's Sup Fig 2 (plotly, title on hover)
  - `table2.csv` (ours next to the paper's, per rank) and `table2.md` (paper layout)
  - `assignments.parquet`: `doc_id, umap_x, umap_y, cluster, raw_cluster,
    cluster_label, group, year, source, corpus, admission_route, paper_set, in_v1`
  - `metrics.json`: sizes, cluster labels and where each came from (`paper` or `config`), the
    label threshold, the assignment hash, elbow inertia (k=1..20) and its max-chord knee, Gini,
    AF/arXiv share and route share per cluster, top researchers, researchers with >60 articles,
    researchers-per-article summary, k-means ARI and UMAP neighbour overlap across seeds, the
    k-means-id to paper-label mapping with the similarity matrix, the top-5-name alternative
    mapping, parameters
  - `cluster_evidence.json` / `cluster_evidence.md`: the evidence behind every cluster name
    (see [Cluster names](#cluster-names))
  - `comparison.csv` / `comparison.md`: the paper's numbers vs ours, with verdicts
  - the quantum row of `table1_counts.csv`, filled from `quantum_baseline_2022.parquet`
  - `variants/<name>/` (same files per variant) and `variants_agreement.{md,csv,json}`
  - `cache/`: UMAP layouts and k-means fits keyed by a fingerprint of the
    doc ids and embeddings (reruns reuse them; stale entries are ignored)
- `--only main|variants|comparison` runs one part.

### 30_classifier.py: alignment-research classifier (Fig 4)

- **Input:** v1 `arxiv_level0` (positive) and `arxiv_level1` (negative); evaluation on the test
  split, `quantum_baseline_2022.parquet` and the 2,127 non-event v1 AF posts. `--csai` (default
  `data/interim/csai.parquet`) with `--csai-until` (default 2022-06-04, the v1 dataset date) for
  the filtering panels; `--baseline` (default `outputs/faithful_2022/assignments.parquet`) for
  Fig 4f; `--score PARQUET ...` for any candidate set.
- **Output:** `outputs/faithful_2022/classifier/`: `model.joblib`, `metrics.json`
  (test AUC, score summaries, admitted fractions, cs.AI filtering counts and
  overlap with v1's own `csai_filtered` set, Fig 4e series, Fig 4f ARI),
  `scores_test.parquet` (with labels), `scores_quantum.parquet`, `scores_af.parquet`,
  `scores_csai_replication.parquet`, `scores_<candidate>.parquet`
  (`doc_id, score, admitted`), `fig4b_classifier_scores` (ROC inset),
  `fig4d_csai_scores`, `fig4e_articles_per_year` (AF vs level-0 + admitted
  cs.AI), `fig4f_umap_with_filtered`.

### 35_build_corpus.py: the extended analysis set

- **Input:** `v1_docs.parquet`, `forums_2026.parquet`, `csai.parquet`, `arxiv_meta.parquet`,
  `stampy_arxiv_curated.parquet`, and the classifier `--model` (default
  `outputs/faithful_2022/classifier/model.joblib`).
- Scores every cs.AI paper to the cutoff and every AI-tagged, non-AF LessWrong (v1 and scraped)
  and EA Forum post, plus the reference pools (AF, level-0, v1 classifier-added, StampyAI); admits
  at >= 0.75; assembles the seven routes of PAPER_SPEC section 3 in priority order. Cleaning and
  deduplication (`src/armap/corpus.py`): events (tag, `[Event]`/`[Weekly Event]` title, `/events/`
  URL), `[deleted]` placeholder posts, EA crossposts of LW/AF posts (linked id; same title key
  within 7 days; same title key and matching text at any gap; the key keeps letters and digits
  only), LW/AF same-post records under two ids (also the same title and author within a day), and
  arXiv ids already in v1 (the v1 record is kept).
- **Output:** `data/interim/scores/<pool>.parquet` and `build_report.json`,
  `data/interim/analysis_extended.parquet` (39,979 documents with `admission_route`),
  `outputs/faithful_extended/corpus_report.json` and `corpus_scores` (.png/.svg).
- Embedding misses go to the fp16 cache in chunks; `--budget` (480 s) bounds one run.

### 40_extended.py: the same analysis through 2026-10-31

- **Input:** `data/interim/analysis_extended.parquet` (documents after `--cutoff` are dropped),
  the 2022 `assignments.parquet` (agreement and Fig 4f), `data/interim/scores/` (Fig 4d) and
  `config/cluster_names.json`.
- **Output:** `outputs/faithful_extended/`, the same files as step 20 (no variants), year axes to
  2026, four source groups (AF, LW, EAF, arXiv by AF membership), plus:
  - `metrics.json` additions: counts by admission route, source and corpus; per-cluster route and
    corpus shares; agreement (ARI, same-label fraction, crosstab) with the 2022 assignments; the
    spread summary; the elbow-k summary; Fig 4 numbers
  - `table1_counts.csv`: one row per admission route with v1/scrape and per-source columns, in the
    2022 table's layout
  - `fig4d_csai_scores` (all cs.AI to the cutoff vs AF, level-0 and quantum),
    `fig4e_articles_per_year` (arXiv with and without the classifier routes),
    `fig4f_recluster_2022_docs` (the 2022 documents on the extended map and a 2022-to-extended
    crosstab)
  - `spread.json` / `spread.png`: per-year entropy (k=5 and elbow k), clusters holding >= 5%,
    centroid and pairwise cosine distance, per source group and at a fixed source mix, and elbows
    refitted on documents up to 2022 and from 2023 on
  - `elbow_k/`: the cluster analysis at k = the max-chord knee of the extended elbow (7):
    `table2`, `fig2d_umap_clusters`, `fig3a-e`, `supfig1_wordclouds`, `cluster_evidence`,
    `metrics.json` (with ARI and crosstab against k=5) and `assignments.parquet`
  - `cache/`: UMAP (k-NN graph and layout) and k-means fits per k and seed

### 50_graph.py: interactive maps

- `--run extended` (default): `analysis_extended.parquet` + `outputs/faithful_extended/assignments.parquet`
  (+ `elbow_k/assignments.parquet` for the elbow-k colouring) to `outputs/graph/alignment_map.html`.
- `--run 2022`: the main set from `v1_docs.parquet` (same rule as step 20) +
  `outputs/faithful_2022/assignments.parquet` to `outputs/graph/alignment_map_2022.html`. The run
  stops if the assignments are for a different set.
- `--docs`, `--assignments`, `--out` and `--title` give explicit paths.
- One self-contained file each (plotly.js inlined, data embedded once, column-wise). WebGL
  traces, one per category, so legend clicks hide or show groups; a menu recolours by cluster,
  elbow-k cluster, source, year, corpus or admission route; a search box highlights titles; hover
  shows title, authors, date, source, cluster(s), corpus and route; a click opens the document's
  URL (http/https only). All text is HTML-escaped. See
  [outputs/graph/README.md](../outputs/graph/README.md).

## Cluster names

A cluster keeps the label of the paper cluster it is paired with (Hungarian matching on
top-researcher similarity) only when the similarity is at least 0.15 (`faithful.LABEL_THRESHOLD`;
the reasoning is in `src/armap/naming.py` and REPORT.md section 1.3). Other clusters are numbered
6, 7, ... and named in `config/cluster_names.json`. A kept label whose match is weak
(`faithful.label_ambiguity`: the cluster is closer to another paper cluster, another of our
clusters is within 90% of its similarity, or its top-5 names favour another paper cluster) keeps
the label and is shown as `<label> (ambiguous)`; the reasons go to `metrics.json`
(`cluster_label_ambiguous`) and under `table2.md`. The names file:

```json
{"runs": {"faithful_extended": {"k5": {"assignment": "b004d862db",
                                       "names": {"6": "LLM agent safety and security"}}}}}
```

Run keys are `faithful_2022`, `faithful_2022_<variant>`, `faithful_extended` and
`faithful_extended_elbow`. Names are shown as `<name> (new)`. A cluster without a name is shown as
`unnamed cluster N` with a warning; a name written for a different assignment hash stops the run
before any figure is drawn. After a change that alters a clustering: run the step once, read the
new `cluster_evidence.md` (it prints the hash and the evidence), update the names file, and rerun
(the fits are cached).

## Library (`src/armap/`)

| module | contents |
|---|---|
| `text.py` | `forum_abstract(text)`, `doc_abstract(abstract, text)`, `specter_input(title, abstract, sep_token)` |
| `data_v1.py` | v1.0 loader, text conversion, ids, dedup, events, paper sets, Table 1 |
| `scrape_forums.py` | forum GraphQL client, month windows, checkpoints, `is_event`, parquet build |
| `arxiv_meta.py` | snapshot download and normalization, API gap fill, cs.AI / quantum / StampyAI subsets |
| `embed.py` | SPECTER loading, `input_strings(df)`, `EmbeddingCache`, `embed_frame(df, ...)` |
| `corpus.py` | candidate pools, classifier scoring, admission routes, cleaning and deduplication |
| `faithful.py` | UMAP, k-means + elbow, stability, Gini, author statistics, Table 2 matching, classifier, main-set rule, `run_analysis` / `run_pipeline` |
| `naming.py` | label threshold, names file, assignment hash, cluster evidence |
| `spread.py` | per-year entropy, clusters holding >= 5%, centroid and pairwise distances, fixed source mix, spread figure |
| `figures.py` | Fig 1a-c, 2b-d (+ elbow inset), 3a-e, Table 2, 4b, 4d, 4e, 4f, Sup Fig 1; PNG (dpi 200) + SVG |
| `figures_extended.py` | extended-run panels: Fig 1c on log axes, Fig 2c with a clipped time scale, Fig 4f re-clustering |
| `graph.py` | interactive maps: `build_alignment_map` / `compact_payload` (the maps in `outputs/graph/`) and `build_interactive_map` (Sup Fig 2) |

## Parameters and their sources

| parameter | value | source |
|---|---|---|
| embedding model | `sentence-transformers/allenai-specter` (768-d, CLS pooling, max 512 tokens) | paper |
| input string | `title + "[SEP]" + abstract` | paper (`tokenizer.sep_token` of SPECTER is `[SEP]`) |
| arXiv abstract | author abstract | paper |
| forum abstract | blank-line paragraphs, drop < 20 chars, take 2-5 in order, stop at 200 words | replication decision (paper: "first 2-5 paragraphs") |
| other v1 docs without abstract | forum rule applied to `text` | replication decision |
| events | `Events (Community)` tag, `[Event]` / `[Weekly Event]` title prefix (`data_v1.EVENT_TITLE`, any case, leading whitespace allowed; corpus.py and scrape_forums.py import it), or `/events/` in the URL (scraped posts also `isEvent` and the forums' event tags) | replication decision (paper: "tagged event") |
| embedding normalisation | none (raw `model.encode` output) | replication decision (paper silent) |
| precision | fp32 for the 2022 runs; fp16 for the large extended pools after a >0.999 min-cosine check against fp32 on 256 sampled corpus docs | replication decision |
| attention kernel | eager (identical math) | environment workaround: torch's SDPA dispatch aborts in this Windows torch 2.11+cu128 build while probing cuDNN; eager vs CPU SDPA cosine = 1.0 |
| batch size | 64 | replication decision |
| UMAP | 2-D, `n_neighbors=250`, umap-learn defaults otherwise (euclidean, `min_dist=0.1`), `random_state=42` | paper (`n_neighbors`); spec section 2 (rest) |
| UMAP above 20k docs | k-NN graph (umap's NN-descent, same seed) and layout cached as two steps | replication decision (seeded umap is single-threaded) |
| k-means | scikit-learn `KMeans` on the 768-d embedding, `random_state=42`, `n_init=10` | paper (k-means on SPECTER); `n_init=10` is scikit-learn's default when the paper was written (1.0/1.1; current default is `"auto"`) |
| elbow | inertia for k = 1..20; knee = max distance to the chord | paper (Fig 2d inset); knee rule is a replication decision |
| k | 5 (headline); elbow-k variant uses the knee (7 on the extended set) | paper |
| stability | 10 seeds (42..51): pairwise k-means ARI; pairwise mean shared 15-NN fraction of UMAP layouts | spec section 2 (10 seeds, ARI); neighbour-overlap metric is a replication decision |
| UMAP stability subsample | all docs (2022); 10,000 (extended default) | replication decision (runtime) |
| Gini | `sum_i sum_j |x_i - x_j| / (2 n^2 mean(x))` over articles per researcher in a cluster | paper (Methods) |
| researcher identity | accent/case/punctuation folded, `_` -> space, middle initials and Jr/III dropped, forum usernames mapped to real names via `AUTHOR_ALIASES` (only usernames that are plainly the person's name or self-published) | replication decision (the paper merged AF and arXiv names in Table 2) |
| cluster matching | Hungarian; similarity = Table-2-count-weighted mean, over each paper cluster's top researchers, of the share of that researcher's articles in our cluster (first initial + surname keys; "Clarck" read as Jack Clark) | spec section 2 (Hungarian, top-author overlap); share weighting is a replication decision |
| label threshold | matched similarity >= 0.15, else a new cluster named in `config/cluster_names.json` | replication decision (REPORT.md section 1.3) |
| cluster colours | clu. 1 pink, 2 salmon, 3 yellow, 4 tan, 5 blue (read off Fig 3); AF purple, arXiv green, level-1 blue, quantum / cs.AI grey | paper figures |
| Fig 3b | stacked cumulative counts per year | paper panel (y axis reaches 2.5k, so cumulative) |
| word clouds | `wordcloud` default stopwords + "will", "post", "problem", "example", "one", "SEP", "AI", "agent", "human", "model", "models"; text = SPECTER inputs of the cluster | paper (Sup Fig 1) |
| classifier | `LogisticRegression(max_iter=1000)`, level-0 = 1, level-1 = 0, `train_test_split(test_size=0.2, random_state=42)` (unstratified) | paper; seed and no stratification are replication decisions |
| admission threshold | score >= 0.75 | paper |
| cs.AI scope | any paper with cs.AI among its categories | spec section 2 |
| extended cutoff | 2026-10-31 inclusive | spec section 3 |
| spread samples | pairwise distance on n = smallest yearly count from 2015 (325) per year, 50 draws; per-group n = 58 | replication decision |
| figure output | PNG at dpi 200 + SVG, matplotlib Agg backend | replication decision |

## Measured constants (RTX 4070 Laptop, 8 GB)

- Embedding, fp32, batch 64: about 70 docs/s (4,573 real v1 docs in 77 s wall including model
  load). fp16: 190-250 docs/s; against fp32 the minimum cosine is 0.999999 and classifier scores
  differ by at most 0.003 (256-document check, `data/interim/scores/fp16_check.json`).
- Seeded UMAP (`n_neighbors=250`, 768-d): 55 s at 3k docs (including numba compilation), 219 s
  at 20k docs. k-means `n_init=10`: k=20 at 20k docs 48 s.
- `40_extended.py` on about 40,000 documents: 4,093 s from empty analysis caches (UMAP, k-means for
  k=1..20, 10 stability seeds, the elbow-k variant and the subset elbows), about 5 min when cached.
- `30_classifier.py` on real v1 data: 602 level-0 vs 1,966 level-1, test AUC 0.734 (paper 0.75) on
  514 test docs; quantum mean score 0.10, AF median 0.84. cs.AI up to 2022-06-04: 47,973 papers
  (embedded in under 9 min), 3,332 admitted at >= 0.75 (paper 4,621); 1,638 of them are in v1's
  own `csai_filtered` set (recall 0.37 of the 4,441 in scope).
