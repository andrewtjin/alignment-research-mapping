# Modern-methods version: proposal (for review before building)

Same question as the paper (what are the subfields of alignment research, and how do they evolve?), answered with 2024–2026 methods. The data is the same combined corpus as the faithful extension, so any difference between the two versions comes from the methods, not the data.

## Stage-by-stage

| Stage | Paper (2022) | Proposed | Why |
|---|---|---|---|
| Document text | title + first paragraphs / abstract, cut at 512 tokens | title + abstract + full body, using long-context embedders (8k–32k tokens); or a generated summary per document, embedded in place of the text | Forum posts rarely front-load their point. Most of a long post is invisible to a 512-token model. |
| Embedding | SPECTER (2020, BERT-base, trained on citations) | Compare: SPECTER2 (proximity adapter), one strong open general embedder (e.g. Qwen3-Embedding), one API embedder. Pick by a retrieval check on held-out "same cluster / cited-by" pairs | SPECTER was trained on papers, not forum posts, and predates most of the vocabulary of current alignment work |
| Projection | UMAP 2-D, n_neighbors=250 | UMAP for the map only (plus a PaCMAP cross-check). Cluster in a higher-dimensional reduction (UMAP to ~10-D), never in 2-D | 2-D layouts distort distances. Use them for visualization, not for decisions. |
| Clustering | k-means, k=5 by elbow | Density/hierarchical clustering (HDBSCAN or EVōC) over the reduced embedding, giving a multi-level topic tree; k is reported, not chosen by eye; stability via bootstrap ARI | The field has many uneven, nested subfields. k-means forces equal-ish convex blobs and a single, subjective k |
| Cluster naming | authors read top-author lists and word clouds | LLM labeling of each cluster from its most central documents + c-TF-IDF keywords (Toponymy/BERTopic style); then a human check that names match a sample of members | Faster, reproducible, and scales to dozens of clusters. Human audit keeps it honest. |
| Relevance filter | logistic regression on SPECTER, level-0 vs level-1, AUC 0.75, 75% cutoff, cs.AI only | LLM relevance judge (small model, rubric prompt) validated against a hand-labeled set of ~300 papers; then a cheap distilled classifier for scale. Extend the pool to cs.LG, cs.CL, cs.CY, stat.ML | Level-1 papers are a weak negative class (many are alignment-adjacent). Most 2023–26 alignment work sits in cs.LG/cs.CL, which the cs.AI-only filter misses. |
| Evaluation | eyeballing + word clouds | precision/recall of the filter on the labeled set; cluster stability; label accuracy on a sample; topic coherence | Every stage gets a number |
| Map | static UMAP + plotly prototype | DataMapPlot-style interactive map: searchable, hierarchical labels, time slider, click-through | The map is the artifact people actually use |

## Testing "topics are much more spread out now"

A 2×2 separates the field changing from the method changing:

|  | 2022 data (v1) | 2022 + new data (to 2026-10-31) |
|---|---|---|
| Paper's methods | faithful_2022 | faithful_extended |
| Modern methods | modern_2022 | modern_extended |

Spread is measured per year, the same way in every cell:
- number of clusters with at least 1% of that year's documents
- normalized entropy of the cluster distribution
- mean pairwise cosine distance (and mean distance to the year's centroid) in embedding space

If spread rises with the paper's methods alone, the field diversified. If it rises only with the modern methods, the change is mostly resolution.

## Rough cost

- Embedding ~50–80k documents: minutes on the local RTX 4070 (open models), or about $1–10 with an API embedder.
- LLM relevance judging of the cs.* candidate pool: the main cost. A small model over ~100k abstracts is on the order of tens of dollars. A labeled set of ~300 needs about 2 hours of human labeling.
- LLM cluster labeling: negligible (a few hundred calls).

## Decisions for review

1. Embedder shortlist and whether an API model is acceptable (cost, reproducibility).
2. Whether to embed full text or LLM summaries.
3. Whether to widen the arXiv pool beyond cs.AI (recommended: yes, that is where the field is).
4. Who labels the ~300-paper validation set (it determines how much the filter's precision can be trusted).
