# Paper spec and replication decisions

Source paper: Kirchner, Smith, Thibodeau, McDonell, Reynolds. *Understanding AI alignment research: A Systematic Analysis.* arXiv:2206.02841 (June 2022). PDF: `../2206.02841.pdf` (outside the repo).

"Faithful" in this repo means: **the paper's methodology, applied to everything they had (the v1.0 dataset) plus newly scraped data through the cutoff date.** Methods are fixed to the paper's; data grows.

## 1. What the paper did (the target)

### Data (Table 1)
- Analyzed set: **Alignment Forum (AF) posts N=2,138** + **arXiv alignment papers "level-0" N=707**.
- Baselines: arXiv **level-1** N=1,679 (papers cited by level-0 papers that are not level-0 themselves); arXiv **quantum** N=1,000 (`arXiv.org/search/?query=quantum`, "recently published"); LessWrong N=28,252.
- Added after classification: arXiv cs.AI (filtered) N=4,621.
- Other sources (blogs, books, newsletter, reports, transcripts, wikis) are in the dataset but not in the cluster analysis.
- AF/LW scraped from GreaterWrong on **2022-03-21** (analysis snapshot); published dataset scraped 2022-06-04. Posts tagged "event" excluded.

### Methods
- **Embedding:** Allen SPECTER via sentence-transformers (`sentence-transformers/allenai-specter`), 768-d. Input string: `title + tokenizer.sep_token + abstract`. arXiv: author abstract. AF: "first 2–5 paragraphs" of the post.
- **Projection:** `umap-learn`, 2-D, `n_neighbors=250`. The paper says smaller or larger values did not change results; below 40 the embedding became unstable.
- **Clustering:** scikit-learn k-means on the SPECTER embedding (768-d). Elbow plot of sum of residuals (inertia) for k=1..20; **k=5** chosen.
- **Gini** per cluster over articles-per-researcher: `G = sum_i sum_j |x_i - x_j| / (2 n^2 mean(x))`.
- **Classifier:** scikit-learn `LogisticRegression(max_iter=1000)` on SPECTER embeddings, level-0 (positive) vs level-1 (negative), 80/20 train/test split. Reported **test AUC = 0.75**. Evaluated on the 20% test split + 1,000 quantum-physics papers (scores near 0) + AF posts (scores near 1).
- **Filtering:** score all arXiv cs.AI papers, keep score ≥ **0.75**, add them to the dataset, re-run UMAP; the cluster structure is reported as not disrupted (Fig 4f).

### Results to compare against
- Fig 1a: articles/year rise from <20 (2017) to >400 (2022); arXiv drops off after 2019 (fixed by the classifier, Fig 4e).
- Fig 1b: articles per researcher long-tailed; six researchers >60 articles: S. Armstrong, S. Garrabrant, A. Demski, J. Wentworth, P. Christiano, S. Levine.
- Fig 1c: researchers per article: AF mostly 1 to <5; arXiv long-tailed (>60 authors: Bommasani et al. 2021, Brundage et al. 2020, Chen et al. 2021).
- Fig 2b: AF and arXiv occupy different regions but transition smoothly. Fig 2c: the map captures temporal evolution.
- Table 2 (cluster sizes sum to 3,201 even though 2,138 + 707 = 2,845; unexplained in the paper):

| cluster | label | N | top researchers (articles) |
|---|---|---|---|
| 1 | agent alignment | 567 | Levine 55, Abbeel 34, Dragan 29, Russell 23, Armstrong 22 |
| 2 | alignment foundations | 988 | Armstrong 154, Garrabrant 95, Demski 94, Wentworth 57, "Diffractor" 44 |
| 3 | tool alignment | 593 | Steinhardt 20, Hendrycks 17, Hubinger 14, Christiano 13, Kohli 11 |
| 4 | AI governance | 383 | Kokotajlo 21, Dafoe 19, Worley III 11, Clarck 10, Armstrong 9 |
| 5 | value alignment | 670 | Armstrong 54, Byrnes 32, Christiano 29, Ngo 25, Shah 25 |

- Fig 3b/c: articles per year by cluster, 2015–2021; foundations is the historical origin.
- Fig 3d: AF vs arXiv share per cluster. Agent alignment and tool alignment are mostly arXiv; foundations, governance and value alignment are mostly AF.
- Fig 3e: Gini per cluster. Foundations highest (~0.65), value alignment next (~0.55), the rest ~0.3–0.4.
- Sup Fig 1: word clouds per cluster, with these words removed: "will", "post", "problem", "example", "one", "SEP", "AI", "agent", "human", "model", "models".
- Sup Fig 2: interactive plotly UMAP that shows the title on hover.

## 2. Replication decisions (where the paper is silent)

- **Data source for 2022:** the original v1.0 `alignment_texts.jsonl` (1,221,873,388 bytes, Last-Modified 2022-06-06 10:10:30 GMT), recovered from the Wayback Machine:
  `http://web.archive.org/web/20231017184706id_/https://the-eye.eu/public/AI/Alignment/moirage_alignment-research-dataset/alignment_texts.jsonl`
  Stored at `data/raw/v1_2022/alignment_texts.jsonl` (gitignored).
- **2022 analysis set (revised after inspecting v1).** The ≤ 2022-03-21 date rule gave 2,001 non-event AF posts, not 2,138. Table 1 counts are the June 2022 release counts: raw AF in v1 = 2,138 exactly. Table 2's 3,201 = 2,138 AF + 707 level-0 + 356 classifier-added arXiv papers later reviewed `alignment_text == "pos"`. The main faithful set is therefore:
  - all v1 AF posts, non-event (2,127; events are the `Events (Community)` tag, an `[Event]` title prefix or an `/events/` URL)
  - v1 arXiv level-0, defined as `confidence_score == 1.0` (602; v1 is 105 short of the paper's 707)
  - v1 classifier-added papers with `alignment_text == "pos"` (356)

  Sensitivity variants: (a) AF ≤ 2022-03-21; (b) Alignment Newsletter digest posts excluded. Rohin Shah has 198 non-event AF posts in v1 but appears only once (25) in the paper's Table 2.
- **Forum "abstract" rule:** one function, `armap.text.forum_abstract(text)`: split plain text on blank lines; drop paragraphs under 20 characters; take paragraphs in order, at least 2 and at most 5, stopping once 200 words have accumulated. SPECTER's 512-token limit truncates the rest.
- **UMAP:** `n_neighbors=250`, all other parameters at umap-learn defaults (metric euclidean, `min_dist=0.1`), `random_state=42` for the headline figure. Stability is reported over 10 seeds.
- **k-means:** scikit-learn defaults, `random_state=42`. Stability is reported as adjusted Rand index (ARI) across 10 seeds.
- **cs.AI** means any paper with cs.AI among its categories (cross-lists included), which matches arXiv API `cat:cs.AI` semantics.
- **Cluster naming:** map our clusters to the paper's labels by top-author overlap with Table 2 (Hungarian matching); report the mapping. A cluster keeps the paper's label only when its matched similarity is at least **0.15** (`faithful.LABEL_THRESHOLD`; the weakest 2022 match is value alignment at 0.17). Any other cluster is numbered 6, 7, ... and named by reading its `cluster_evidence.md` (top researchers, words, central titles); the name is stored in `config/cluster_names.json` against a hash of the assignment and shown as `<name> (new)`. A kept label whose match is weak (the cluster is closer to another paper cluster, another of our clusters comes within 90% of its similarity, or its top-5 names favour another paper cluster; `faithful.label_ambiguity`) stays, marked `(ambiguous)`.
- **Events:** a forum post is an event if it has the `Events (Community)` tag, an `[Event]` / `[Weekly Event]` title prefix, or a `/events/` URL (scraped posts also by the forums' `isEvent` flag and event tags). One rule for v1 and the scrape.

## 3. Extension to new data (same methods)

- **Cutoff:** everything published on or before **2026-10-31**.
- **Combined corpus** = v1.0 dataset (everything they had) ∪ new scrapes, deduplicated by forum post id / URL and arXiv id (version-stripped). Where a document is in both, keep the v1 record and mark `in_v1=True`.
- **New sources:**
  - Alignment Forum: all posts (AF membership is the paper's own inclusion criterion), excluding "event"-tagged posts.
  - LessWrong and EA Forum: posts carrying the AI tag(s) as a prefilter, then the paper's classifier at score ≥ 0.75. The paper used the classifier as its automatic filter for new publications.
  - arXiv: cs.AI papers through the cutoff, admitted by the paper's classifier at ≥ 0.75 (the paper's Fig 4 procedure). Curated alignment arXiv ids from the StampyAI successor dataset (frozen 2023-11) are an extra curated route, like the level-0 list.
  - Routes for the extended analysis set, deduplicated in this priority order:

    | route | what it admits |
    |---|---|
    | `v1_af` | v1 AF posts, non-event |
    | `af_member_new` | scraped AF posts not in v1, non-event |
    | `v1_level0` | the 602 level-0 papers |
    | `v1_classifier` | v1 classifier-added papers with `confidence_score ≥ 0.75` |
    | `stampy_curated` | the StampyAI curated arXiv list |
    | `classifier_csai` | our retrained paper-classifier, score ≥ 0.75, over all cs.AI papers to the cutoff |
    | `classifier_forum` | AI-tagged LessWrong (v1 and scraped) and EA Forum posts that are not AF, non-event, score ≥ 0.75 |

  - Crossposts between LessWrong/AF and EA Forum keep the LW/AF copy: linked by `crosspost_foreign_id`, or the same normalized title (letters and digits only, so punctuation and spacing variants match) within 7 days, or the same title with matching text (word 5-gram containment ≥ 0.9) at any gap.
  - LessWrong/AF records of the same post under two ids (equal title; matching text, or a shared author when one text is missing; within 14 days or one carrying a legacy id; or equal title and a shared author within one day, whatever the texts) are merged, keeping the higher-priority route and then the v1 record.
  - Scraped posts whose title and text are both the `[deleted]` placeholder are dropped.
  - Every included document records `admission_route` (one of the seven routes above).
- **k:** the headline extended run keeps k=5 for comparability. Because the paper chose k from its elbow, the same rule (max-chord knee of the k=1..20 inertia curve, computed, not fixed) is also applied to the extended set as an "elbow k" variant.
- **Known limitation, deferred to the modern version:** much current alignment work is in cs.LG/cs.CL rather than cs.AI. The faithful extension keeps the paper's cs.AI scope.

## 4. Canonical document schema (all loaders emit this; Parquet)

| column | type | notes |
|---|---|---|
| doc_id | str | unique, source-prefixed: `af:<postId>`, `lw:<postId>`, `eaf:<postId>`, `arxiv:<id-no-version>`, `v1:<source>:<hash>` for other v1 docs |
| source | str | `alignmentforum`, `lesswrong`, `eaforum`, `arxiv`, or the v1 source name |
| corpus | str | `v1_2022` or `scrape_2026` |
| title | str | |
| abstract | str or null | arXiv: author abstract. Forums: leave null; the embedding step applies `forum_abstract(text)` |
| text | str or null | plain text, paragraphs separated by `\n\n` |
| authors | list[str] | display names; first author first |
| date_published | timestamp (UTC) | |
| url | str | |
| arxiv_id | str or null | version-stripped |
| categories | list[str] or null | arXiv categories |
| citation_level | int or null | v1 arXiv field |
| tags | list[str] or null | forum tags |
| af | bool or null | forum post is on AF |
| in_v1 | bool | |
| admission_route | str or null | set when the analysis set is built |

## 5. Repo layout

- `src/armap/`: library code (`text.py`, `data_v1.py`, `scrape_forums.py`, `arxiv_meta.py`, `embed.py`, `corpus.py`, `faithful.py`, `naming.py`, `spread.py`, `figures.py`, `graph.py`, ...)
- `scripts/`: numbered, idempotent pipeline steps (`docs/pipeline.md`)
- `config/cluster_names.json`: names of clusters that do not keep a paper label
- `data/raw/`, `data/interim/`: gitignored; `data/README.md` says how to rebuild them
- `outputs/faithful_2022/` (with `classifier/` and `variants/`), `outputs/faithful_extended/` (with `elbow_k/`): figures, tables, metrics JSON, cluster evidence
- `outputs/graph/`: the interactive maps
- `REPORT.md`: paper vs replication, side by side
