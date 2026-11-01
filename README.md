# Alignment research mapping: Kirchner et al. (2022), replicated and extended to 2026

This repository replicates *Understanding AI alignment research: A Systematic Analysis*
(Kirchner, Smith, Thibodeau, McDonell and Reynolds, 2022,
[arXiv:2206.02841](https://arxiv.org/abs/2206.02841)) and then applies the same methods to data
published through **2026-10-31**.

- **Faithful 2022 replication.** The paper's pipeline (SPECTER embeddings, UMAP with
  `n_neighbors=250`, k-means with k=5, Gini per cluster, a logistic-regression relevance
  classifier) run on the paper's own v1.0 dataset, recovered from the Internet Archive.
- **Extension to 2026.** The same pipeline, unchanged, run on the v1.0 data plus new scrapes of the
  Alignment Forum, LessWrong, the EA Forum and arXiv cs.AI, with new documents admitted the way the
  paper proposed: by its own classifier at a score of 0.75 or more.

The full write-up, with every paper figure next to ours, is in **[REPORT.md](REPORT.md)**.
Methods and replication decisions are fixed in [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md).

## Headline results

1. **The 2022 cluster structure reproduces in its main features.** On 3,085 documents
   (2,127 non-event AF posts, 602 level-0 papers and 356 classifier-added papers reviewed as
   alignment), the "alignment foundations" cluster has 1,049 documents (paper: 988) and the same
   top five researchers. 17 of the paper's 25 top researchers per cluster are in our top fives, the
   Gini order across clusters (2 > 5 > 4 > 1 > 3) is the same as in the paper's bars, and all five
   clusters fall on the paper's side of the AF/arXiv split. Of 31 compared claims, 12 are
   reproduced, 15 partially and 4 not ([comparison.md](outputs/faithful_2022/comparison.md)). The
   governance and value alignment clusters do not reproduce. Their labels are kept by the naming
   rule but marked "(ambiguous)": our "AI governance" top five is exactly the paper's
   value-alignment top five, and our "value alignment" cluster is only just above chance
   (similarity 0.17, chance 0.14). Its most central documents are Alignment Newsletter digests
   (73 of its 431 documents; R. Shah has 78 articles there) (REPORT.md section 1.4).
2. **The paper's 3,201 clustered documents are explained.** 2,138 AF posts + 707 level-0 papers +
   356 classifier-added papers reviewed `pos` = 3,201. The v1.0 release carries 602 level-0
   papers, 105 short of 707, which is also the gap in its `pos` total (958 vs 1,063).
3. **The classifier reproduces.** Test AUC 0.734 (paper 0.75); quantum-physics papers average
   0.10, AF posts have a median of 0.84. It admits 3,332 of 47,973 cs.AI papers up to 2022-06-04
   (paper 4,621), and the admitted papers remove the post-2019 drop in arXiv counts (Fig 4e).
4. **Through 2026 the corpus is 39,979 documents and mostly arXiv.** By AF membership: AF 4,676,
   LessWrong 7,388, EA Forum 2,071, arXiv 25,844; 76% of the 2026 documents are arXiv papers.
   Re-clustered with k=5, four clusters keep the paper's labels (agent alignment, foundations, tool
   alignment, governance; governance is marked ambiguous). The fifth matches no paper cluster
   (similarity 0.03, below the 0.15 naming threshold) and is named from its evidence: **"LLM agent
   safety and security (new)"**, 87% arXiv and 80% from 2025-26. On the 3,084 documents shared
   with the 2022 run the clusters agree at ARI 0.541 (73.0% same label).
5. **The paper's own k rule gives k=7 on the new corpus.** The extra clusters are the LLM agent
   work, a "deep learning and robustness (new)" cluster of generic deep-learning papers, and a
   split of the forum discussion into a policy side and an AI-futures side. Three of the k=7 paper
   labels are near ties and are marked ambiguous: tool alignment (cluster 3 at 0.246 vs cluster 7
   at 0.241; cluster 7 holds Hendrycks and Steinhardt) and governance vs value alignment
   (cluster 5, the AI-futures essays, is slightly closer to paper governance, 0.364, than to paper
   value alignment, 0.362) ([elbow_k/](outputs/faithful_extended/elbow_k/), REPORT.md section 3).
6. **"Topics are more spread out now" is not supported in SPECTER space, but this is a weak
   test.** From 2015-22 to 2023-26 the mean pairwise cosine distance falls from 0.294 to 0.280
   (2022 to 2026: 0.291 to 0.265); with the source mix held fixed it barely moves (0.278 to 0.272).
   Within the forums it rises a little (AF 0.241 to 0.254); within arXiv it falls (0.310 to 0.290).
   k=5 cluster entropy is near its ceiling (0.93 on average since 2023). The cs.AI-only scope,
   the 2022-trained classifier and the 2020 embedding model all limit what this can show
   ([spread.json](outputs/faithful_extended/spread.json), REPORT.md section 4).

## The interactive maps

| file | documents | how to open |
|---|---|---|
| [`outputs/graph/alignment_map.html`](outputs/graph/alignment_map.html) | the 39,979-document extended set (11.7 MB) | double-click the file, or drag it onto a Chrome, Edge or Firefox window |
| [`outputs/graph/alignment_map_2022.html`](outputs/graph/alignment_map_2022.html) | the 3,085-document 2022 main set (5.3 MB; the paper's Sup Fig 2) | the same |

Each map is one self-contained file (plotly.js and the data are inside it). No server or install
is needed and it works offline. On GitHub, download the raw file first; GitHub shows HTML as
source text.

- Hover a point for its title, authors, date, source, cluster, corpus and admission route; click it
  to open the post or paper.
- The **colour by** menu switches between cluster (k=5), cluster (elbow k=7, extended map only),
  source, year, corpus and admission route; legend clicks hide or show groups.
- **Highlight titles containing** marks matching titles in red, e.g. `interpretability`.
- URL parameters preset the view: `alignment_map.html?mode=route&q=interpretability`.

Details: [outputs/graph/README.md](outputs/graph/README.md).

## Quickstart

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU (the lock file pins
torch for CUDA 12.8), about 9.5 GB of disk for `data/`.

```bash
git clone <repo URL> alignment-research-mapping
cd alignment-research-mapping
uv sync
uv run pytest -q          # 220 tests; tests marked `data` are skipped until data/ is built
```

The test path and the `data` marker are configured in `pyproject.toml`, so a bare `pytest -q`
from the repo root works.

**Paths containing `[`.** On Windows, GPU code started from a path that contains `[` aborts with
`cannot load symbol cudnnGetVersion`, and pytest also misreads the `[`. If your clone's path has
one, make a junction without it and run everything from there with the venv's Python:

```powershell
New-Item -ItemType Junction -Path C:\armap -Target "C:\path\to\[folder]\alignment-research-mapping"
```
```bash
cd /c/armap
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe scripts/01_load_v1.py
```

Elsewhere, `uv run python scripts/<name>.py` from the repo root does the same. Below, `python`
stands for either.

## Rebuild from scratch

The data steps (01-03) are described in [data/README.md](data/README.md), the analysis steps
(10-50) in [docs/pipeline.md](docs/pipeline.md). In order, with rough runtimes on an RTX 4070
Laptop GPU (8 GB). Steps marked *resumable* stop after a time budget (exit code 3) and continue
where they left off when rerun.

| step | command | what it does | rough runtime |
|---|---|---|---|
| 01 | download (see [data/README.md](data/README.md)), then `python scripts/01_load_v1.py` | v1.0 dataset (1.2 GB from the Internet Archive) to `v1_docs.parquet`; Table 1 | download varies; load about 1 min |
| 02 | `python scripts/02_scrape_forums.py` until "all forums complete", then `--build-only` | AF, LessWrong (AI tag), EA Forum (AI safety) to 2026-10-31; resumable | about 1.5 h (three forums at once) |
| 03 | `python scripts/03_arxiv_meta.py snapshot`, `normalize`, `gap`, `build`, `stampy` | arXiv metadata snapshot + API gap fill; cs.AI, quantum and StampyAI subsets; resumable | about 1.2 h, mostly `gap` |
| 10 | `python scripts/10_embed.py data/interim/v1_docs.parquet` | SPECTER embeddings into the cache (optional: later steps embed misses); resumable | about 10 min (fp32) |
| 20 | `python scripts/20_faithful_2022.py` | the paper's analysis on 2022 data: main set and three variants; Fig 1-3, Table 2, Sup Fig 1-2 | about 20 min |
| 30 | `python scripts/30_classifier.py`, then `python scripts/20_faithful_2022.py --only comparison` | classifier and Fig 4b/d/e/f in `outputs/faithful_2022/classifier/`; the second command adds the Fig 4 rows to `comparison.md` | under 10 min |
| 35 | `python scripts/35_build_corpus.py` | scores all candidate pools with the step-30 model, builds the extended set (39,979 docs); resumable | about 15 min |
| 40 | `python scripts/40_extended.py` | the same analysis through 2026, the elbow-k variant, Fig 4d-f, agreement with 2022, spread analysis | about 70 min cold, about 5 min cached |
| 50 | `python scripts/50_graph.py` and `python scripts/50_graph.py --run 2022` | the two interactive maps | under 1 min |

If a rebuild changes the extended clustering, step 40 stops because `config/cluster_names.json`
names the clusters of the old assignment; see [docs/pipeline.md](docs/pipeline.md#cluster-names).

## Repository layout

```
config/
  cluster_names.json    names of clusters that do not keep a paper label, tied to an assignment hash
docs/
  PAPER_SPEC.md         what the paper did and every replication decision (source of truth)
  pipeline.md           analysis steps, inputs and outputs, and the source of every parameter
  data_v1.md            v1.0 dataset: survey, normalization, events, the 3,201 analysis
  data_forums.md        forum scrape: endpoints, scope, counts, completeness audit
  data_arxiv.md         arXiv metadata: snapshot, gap fill, subsets
  MODERN_PROPOSAL.md    proposed next step with current methods
src/armap/              library: loaders, text rules, embedding cache, corpus, analysis, naming, figures, maps
scripts/                numbered pipeline steps (01-03 data, 10 embed, 20-50 analysis)
tests/                  pytest suite (synthetic data, plus checks on the real parquets when present)
data/                   gitignored; data/README.md is the rebuild guide
outputs/
  faithful_2022/        2022 replication: figures, table1/table2, comparison.md, cluster_evidence.md, metrics.json
    classifier/         Fig 4 panels, classifier metrics, scores and model
    variants/           sensitivity variants (a), (b) and v0
  faithful_extended/    extension to 2026: figures, table1/table2, comparison.md, corpus_report.json, spread.json
    elbow_k/            the same analysis at the elbow k (7)
  graph/                interactive maps
REPORT.md               results: paper vs replication, extension, elbow k, spread analysis, limitations
```

## Data provenance and licensing

- **v1.0 dataset** (`alignment_texts.jsonl`, released with the paper, 1,221,873,388 bytes,
  Last-Modified 2022-06-06): no longer at its original location; recovered from the Internet
  Archive copy listed in [data/README.md](data/README.md) and [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md)
  section 2. It is not redistributed here.
- **Forum content** (Alignment Forum, LessWrong, EA Forum) belongs to its authors and is used under
  each forum's terms. Posts are not redistributed; `outputs/` contains only titles, author names,
  dates and links (in the maps, assignment tables and cluster evidence files).
- **arXiv metadata** comes from the arXiv metadata snapshot (Hugging Face mirror
  `librarian-bots/arxiv-metadata-snapshot`, released under CC0 1.0) and the arXiv API. Only
  metadata (titles, abstracts, authors, categories, dates) is used, no full texts.
- **StampyAI** curated arXiv ids come from `StampyAI/alignment-research-dataset` (frozen
  2023-11-16); see that repository for its terms.
- The code in this repository has no license file yet.

## Citation

The original paper:

```bibtex
@article{kirchner2022understanding,
  title   = {Understanding AI alignment research: A Systematic Analysis},
  author  = {Kirchner, Jan H. and Smith, Logan and Thibodeau, Jacques and McDonell, Kyle and Reynolds, Laria},
  journal = {arXiv preprint arXiv:2206.02841},
  year    = {2022},
  url     = {https://arxiv.org/abs/2206.02841}
}
```
