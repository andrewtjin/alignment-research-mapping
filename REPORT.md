# Report: Kirchner et al. (2022) replicated, and extended to 2026-10-31

Paper: J. H. Kirchner, L. Smith, J. Thibodeau, K. McDonell, L. Reynolds, *Understanding AI
alignment research: A Systematic Analysis*, [arXiv:2206.02841](https://arxiv.org/abs/2206.02841)
(June 2022). Methods and every replication decision: [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md).
All numbers below are read from the files in `outputs/`; the file is named next to each block.

Contents:
1. [Faithful 2022 replication](#1-faithful-2022-replication)
2. [Extension to 2026](#2-extension-to-2026)
3. [The elbow k on the extended set (k=7)](#3-the-elbow-k-on-the-extended-set-k7)
4. [Are topics more spread out now?](#4-are-topics-more-spread-out-now)
5. [Limitations](#5-limitations)
6. [Next step](#6-next-step)

---

## 1. Faithful 2022 replication

"Faithful" means the paper's methods on the paper's data. The data is the v1.0
`alignment_texts.jsonl` that the authors released in June 2022, recovered from the Internet
Archive with the original byte size and date. The pipeline: SPECTER embedding of
`title [SEP] abstract` (forum posts: their first 2-5 paragraphs), 2-D UMAP with
`n_neighbors=250`, k-means with k=5 on the 768-d embeddings, Gini over articles per researcher,
and a logistic-regression classifier trained on level-0 (alignment) vs level-1 (cited) arXiv
papers. Where the paper is silent (seeds, the forum paragraph rule, how clusters are named) the
choice is recorded in PAPER_SPEC section 2 and [docs/pipeline.md](docs/pipeline.md).

### 1.1 The data, and where it differs from the paper's Table 1

Source: [`outputs/faithful_2022/table1_counts.csv`](outputs/faithful_2022/table1_counts.csv),
[docs/data_v1.md](docs/data_v1.md).

Table 1's counts are counts of the raw June 2022 release: AF is 2,138 raw, exactly the paper's
figure, and cold-takes.com 111 raw (97 after deduplication). The table file therefore compares
the paper's N with our raw release count (`our_count`, `diff`) and gives, in a separate column,
the deduplicated, non-event count the analysis draws on (`analysis_count`). Event filtering
applies to the analysis set, not to Table 1. 24 of the 30 per-source rows match the paper
exactly as raw counts (every blog, YouTube 457, Arbital 223, the newsletter 420, AF 2,138, the
re-collected quantum 1,000, ...); 22 match on the analysis counts. The rows that matter for the
analysis do not all match:

| Table 1 row | paper | v1.0 release (raw) | analysis count | finding |
|---|---|---|---|---|
| Alignment Forum | 2,138 | 2,138 | 2,127 (1 duplicate and 10 events removed) | The release runs to 2022-06-03. The paper's snapshot date (2022-03-21) gives only 2,001 non-event posts, so Table 1 counts the June release, not the snapshot. The 10 events: 1 tagged, 5 with an `[Event]` title, 4 with only an `/events/` URL. |
| arXiv level-0 | 707 | 603 | 602 (`confidence_score == 1.0`) | 105 curated papers are missing from the release (the 603rd raw record is a duplicate). No other field combination gives 707 with a plausible meaning. |
| arXiv level-1 | 1,679 | 1,966 | 1,966 | +287 |
| arXiv cs.AI (filtered) | 4,621 | 4,443 | 4,442 | -178; arXiv total 7,010 after deduplication vs the paper's 7,007, so the split differs, not the total |
| LessWrong | 28,252 | 28,259 | 26,535 (non-event, after the `/events/` URL rule) | +7 raw: events were not removed from the paper's count |
| quantum baseline | 1,000 | 1,000 | 1,000 | not in the release; re-collected (1,000 quant-ph papers, 2022-04-08 to 2022-05-31) |

Other properties of the release that shape the results:
- Forum records have one author per post (co-authors are not in v1.0).
- `confidence_score` is exactly 1.0 for curated level-0 papers and between 0.7482 and 0.9997 for
  the 4,442 classifier-added cs.AI papers, which carry a later manual review in `alignment_text`
  (`pos` 356, `neg` 118, `unlabeled` 3,968). 27 of them score between 0.7482 and 0.75.
- Rohin Shah has 198 non-event AF posts in v1.0 and 202 articles in the analysed set; 173 of them
  are Alignment Newsletter digests. Without the digests he has 29.
- Allan Dafoe, second in the paper's governance cluster with 19 articles, has 7 in the analysed set
  (22 in all of v1.0, most in parts of the release that the paper did not cluster).

### 1.2 The 3,201 documents of Table 2

The paper's Table 2 cluster sizes sum to 3,201, while its analysed set is 2,138 + 707 = 2,845. The
paper does not explain this. Tested against v1.0 ([docs/data_v1.md](docs/data_v1.md)):

| choice | n | vs 3,201 |
|---|---|---|
| AF <= 2022-03-21 (non-event) + level-0 (score 1.0) | 2,603 | -598 |
| all AF + level-0 (score 1.0) | 2,739 | -462 |
| all AF + level-0 `pos` | 3,095 | -106 |
| all AF non-event + level-0 `pos` + `neg` | 3,203 | +2 |

One reading is exact in the paper's own numbers: **2,138 AF posts + 707 level-0 papers + 356
classifier-added papers reviewed `pos` = 3,201**, i.e. every AF post plus every arXiv paper
labelled as alignment. It is also consistent with the release: v1.0 has 958 `pos` papers, 105
short of 707 + 356 = 1,063, which is exactly the level-0 shortfall (707 - 602).

The **main set** is therefore 2,127 AF posts (all dates, non-event) + 602 level-0 + 356
classifier-added `pos` = **3,085 documents**, 116 short of 3,201 (the 105 missing level-0 papers,
1 duplicate and 10 event AF posts). Three variants test the alternatives
([`variants_agreement.md`](outputs/faithful_2022/variants_agreement.md)). The score is the mean of
top-5 overlap, Fig 3d sides, Gini order and size error against the paper:

| set | n | sizes 1-5 | top-5 overlap /25 | Gini 1-5 | arXiv share 1-5 | Fig 3d sides | score |
|---|---|---|---|---|---|---|---|
| **main** | 3,085 | 504/1049/489/612/431 | 17 | 0.31/0.62/0.25/0.36/0.47 | 0.55/0.12/0.55/0.41/0.08 | 5/5 | **0.855** |
| (a) AF <= 2022-03-21 | 2,959 | 483/507/597/684/688 | 16 | 0.31/0.61/0.29/0.38/0.54 | 0.59/0.14/0.47/0.36/0.12 | 4/5 | 0.787 |
| (b) without newsletter digests | 2,912 | 428/526/586/669/703 | 16 | 0.28/0.61/0.27/0.36/0.54 | 0.65/0.14/0.49/0.36/0.11 | 4/5 | 0.784 |
| v0: AF <= 2022-03-21 + level-0 only | 2,603 | 416/446/514/587/640 | 16 | 0.31/0.61/0.29/0.46/0.64 | 0.48/0.05/0.46/0.19/0.05 | 3/5 | 0.484 |

The main set fits best. In variants (a) and (b) k-means splits the foundations cluster in two
(507 or 526 documents), so two of the five sizes are far off.

### 1.3 How clusters are named, and the 0.15 threshold

The paper named its clusters by reading their top researchers and word clouds. Here each k-means
cluster is paired one-to-one with a paper cluster by Hungarian matching on a top-researcher
similarity: for each paper cluster, the Table-2-count-weighted mean, over its five listed
researchers, of the share of that researcher's articles that fall in our cluster
(`faithful.match_clusters_to_paper`). A cluster keeps the paired paper label only when this
similarity is at least **0.15** (`faithful.LABEL_THRESHOLD`). Any other cluster is numbered from 6
and named from its evidence (top researchers, words and central titles in `cluster_evidence.md`)
in `config/cluster_names.json`, and shown as `<name> (new)`.

Why 0.15. In the 2022 main run the five matched similarities are 0.76 (foundations), 0.73
(agent), 0.51 (tool), 0.48 (governance) and 0.17 (value alignment); in the three 2022
sensitivity variants every match is 0.25 or more. 0.15 is the largest round value that keeps all
five 2022 labels, so every cluster the replication pairs with the paper's keeps its name. A
cluster whose paired researchers put well under a sixth of their articles in it does not: the
extended k=5 run's fifth cluster (similarity 0.03, section 2.4) is the case the rule exists for.
The evidence files also give `similarity_chance`, the value expected if those researchers'
articles fell into clusters in proportion to cluster size (0.14 for the 2022 value cluster).

A kept label can still be weakly supported. `faithful.label_ambiguity` flags it when the cluster
is more similar to another paper cluster than to its own, when another of our clusters comes
within 90% of its similarity to the same paper cluster (or exceeds it), or when matching on the
paper's top-5 names gives it a different paper cluster. Flagged labels are kept (the spec's
rule) but shown as `<label> (ambiguous)` in Table 2, Fig 3a-e, Sup Fig 1 and the maps, with the
reasons in `metrics.json` (`cluster_label_ambiguous`) and under `table2.md`. When a near-tie
rival's top five hold more of the paper cluster's named researchers, the reason names them (k=7
tool alignment: cluster 7 holds D. Hendrycks and J. Steinhardt, section 3).

### 1.4 The governance and value alignment labels

Clusters 1-3 are matched clearly (similarity 0.51-0.76, each the closest of our clusters to its
paper cluster). Clusters 4 and 5 are not, and both are marked ambiguous:

- **Cluster 4, "AI governance"** (similarity 0.48). Its top five (S. Armstrong 43, R. Shah 34,
  S. Byrnes 25, R. Ngo 22, P. Christiano 17) are exactly the paper's *value alignment* top five,
  and hold only one of the paper's governance five (Armstrong). Its words are system, safety, AGI,
  alignment, research, risk; its central titles are framing essays and AXRP interviews.
- **Cluster 5, "value alignment"** (similarity 0.17, chance 0.14). It is more similar to the
  paper's governance cluster (0.24) and tool cluster (0.19) than to value alignment, and clusters
  2 and 4 are closer to paper value alignment (0.27 and 0.30) than it is. Its most central titles
  are Alignment Newsletter digests; R. Shah has 78 articles in it. Digests are 73 of its 431
  documents (17%): its centre, not its bulk.

Matching on top-5 names swaps the two labels (overlap 19/25 instead of 17/25; sizes 4/5 become
431/612, closer to the paper's 383/670), but then value alignment no longer has the second-highest
Gini (the paper's Fig 3e order). Neither assignment reproduces the paper's governance cluster:
Kokotajlo, Dafoe, Worley and Clark are in neither top five. The 173 newsletter digests
(33/6/35/26/73 across clusters 1-5) put R. Shah into four of the five top fives.

### 1.5 Figures, paper vs ours

Our figures are in [`outputs/faithful_2022/`](outputs/faithful_2022/) (Fig 4 in
[`classifier/`](outputs/faithful_2022/classifier/)), drawn in the paper's style (cluster colours read
off its Fig 3). The paper's panels are not copied here; each section gives the paper's reported
values next to ours. Numbers: [`metrics.json`](outputs/faithful_2022/metrics.json),
[`comparison.md`](outputs/faithful_2022/comparison.md).

#### Fig 1a: articles per year

![Fig 1a](outputs/faithful_2022/fig1a_articles_per_year.png)

Paper: AF rises to about 430 in 2021; arXiv peaks around 150 in 2019 and then falls.
Ours: AF 103 (2017) to 523 (2021); arXiv peaks at 192 in 2018 and is 168 in 2021. Same shape; our
AF 2021 count is higher. 2022 is a partial year (to 2022-06-03). **Partially reproduced.**

#### Fig 1b: articles per researcher

![Fig 1b](outputs/faithful_2022/fig1b_articles_per_researcher.png)

Paper: six researchers above 60 articles (Armstrong, Garrabrant, Demski, Wentworth, Christiano,
Levine). Ours: S. Armstrong 267, R. Shah 202, S. Garrabrant 101, A. Demski 100, J. Wentworth 91,
P. Christiano 75. Five of six are found. Levine falls short because the release has fewer of his
arXiv papers; Shah is above 60 only because of his 173 newsletter digests (29 without them).
3,111 researchers in total. **Partially reproduced.**

#### Fig 1c: researchers per article

![Fig 1c](outputs/faithful_2022/fig1c_researchers_per_article.png)

Paper: AF posts have 1 to fewer than 5 authors; arXiv is long-tailed, with three papers above 60
authors (Bommasani 2021, Brundage 2020, Chen 2021). Ours: every AF post has one author (v1.0 stores
one); arXiv median 3, maximum 59. Brundage 2020 (59) and Chen 2021 (58) are in the set; Bommasani
2021 (114 authors) is `unlabeled` in v1.0 and so not in it. **Partially reproduced.**

#### Fig 2b and 2c: the UMAP map by source and by time

![Fig 2b](outputs/faithful_2022/fig2b_umap_source.png) ![Fig 2c](outputs/faithful_2022/fig2c_umap_time.png)

Paper: AF and arXiv occupy different regions with a smooth transition; the map captures time.
Ours: 75% of each document's 15 nearest UMAP neighbours share its source (57% expected under random
mixing); the correlation between a document's year and the mean year of its 15 neighbours is 0.41.
The arrows in Fig 2c run from the centroid of each source's oldest third to that of its newest
third. **Reproduced.**

#### Fig 2d: clusters and the elbow

![Fig 2d](outputs/faithful_2022/fig2d_umap_clusters.png) ![Fig 2d elbow](outputs/faithful_2022/fig2d_elbow.png)

Paper: the elbow of k-means inertia supports k=5. Ours: the curve has no sharp elbow; the
max-chord knee is k=6. k=5 is kept, as in the paper; in both it is a judgement call.
**Partially reproduced.**

#### Fig 3a and Table 2: labelled clusters, sizes and top researchers

![Fig 3a](outputs/faithful_2022/fig3a_umap_labeled.png)

k-means id to paper cluster: 0 to 5, 1 to 3, 2 to 2, 3 to 4, 4 to 1, with similarities
0.17/0.51/0.76/0.48/0.73 (section 1.3). Ours ([`table2.md`](outputs/faithful_2022/table2.md)):

| | 1 agent alignment | 2 alignment foundations | 3 tool alignment | 4 AI governance (ambiguous) | 5 value alignment (ambiguous) |
|---|---|---|---|---|---|
| **N paper** | 567 | 988 | 593 | 383 | 670 |
| **N ours** | 504 | 1,049 | 489 | 612 | 431 |
| paper top 5 | Levine 55, Abbeel 34, Dragan 29, Russell 23, Armstrong 22 | Armstrong 154, Garrabrant 95, Demski 94, Wentworth 57, Diffractor 44 | Steinhardt 20, Hendrycks 17, Hubinger 14, Christiano 13, Kohli 11 | Kokotajlo 21, Dafoe 19, Worley III 11, Clarck 10, Armstrong 9 | Armstrong 54, Byrnes 32, Christiano 29, Ngo 25, Shah 25 |
| our top 5 | R. Shah 48, S. Armstrong 40, S. Levine 30, A. Dragan 25, P. Abbeel 16 | S. Armstrong 162, S. Garrabrant 90, A. Demski 84, J. Wentworth 64, Diffractor 44 | R. Shah 35, E. Hubinger 19, D. Hendrycks 13, J. Steinhardt 13, P. Christiano 12 | S. Armstrong 43, R. Shah 34, S. Byrnes 25, R. Ngo 22, P. Christiano 17 | R. Shah 78, P. Christiano 25, S. Armstrong 16, A. Shimi 14, J. Wentworth 14 |
| overlap | 4/5 | 5/5 | 4/5 | 1/5 | 3/5 |

Foundations, agent and tool alignment reproduce: within 6-18% in size, 4 or 5 of 5 top
researchers. Governance and value alignment do not: governance is 60% too large and value 36% too
small, and their labels are ambiguous (section 1.4). Cluster 5 keeps "value alignment" under the
matching rule but is closest to paper governance (similarity 0.241 vs 0.171 for value alignment).
R. Shah's newsletter digests put him first in
clusters 1, 3 and 5 and second in 4; the paper lists him once (25, value alignment).

#### Fig 3b and 3c: clusters over time

![Fig 3b](outputs/faithful_2022/fig3b_cluster_counts.png) ![Fig 3c](outputs/faithful_2022/fig3c_cluster_fraction.png)

Paper: alignment foundations is the historical origin and dominates 2015-16. Ours: foundations
holds 0.60 of the documents up to 2016 against 0.34 overall (105 of 148 in 2015); clusters 1 and 2
tie for the oldest median year (2019). **Reproduced.**

#### Fig 3d: AF vs arXiv per cluster

![Fig 3d](outputs/faithful_2022/fig3d_source_share.png)

Paper text: agent and tool alignment mostly arXiv; foundations, governance and value mostly AF.
Paper bars (read off the figure): arXiv 0.64/0.05/0.48/0.14/0.07. Ours: 0.55/0.12/0.55/0.41/0.08.
All five clusters are on the text's side of 0.5, but governance has three times the paper's arXiv
share (+0.27). **Partially reproduced.**

#### Fig 3e: Gini per cluster

![Fig 3e](outputs/faithful_2022/fig3e_gini.png)

Paper: foundations highest (about 0.65), value alignment next (about 0.55), the rest 0.3-0.4; the
bars read 0.38/0.66/0.30/0.39/0.52. Ours: 0.31/0.62/0.25/0.36/0.47, the same order
2 > 5 > 4 > 1 > 3 (Spearman 1.00 against the read-off values). **Reproduced.**

#### Sup Fig 1: word clouds

![Sup Fig 1](outputs/faithful_2022/supfig1_wordclouds.png)

With the paper's stopwords removed ("will", "post", "problem", "example", "one", "SEP", "AI",
"agent", "human", "model", "models"). Agent alignment shows reinforcement learning, reward and
policy; tool alignment shows neural networks, training, datasets and performance; foundations
shows action, agents, world and value; governance shows system, safety, AGI and risk. Value
alignment shows "Alignment Newsletter" among its terms, a trace of the digests at its centre.

#### Sup Fig 2: interactive map

[`outputs/graph/alignment_map_2022.html`](outputs/graph/alignment_map_2022.html) (3,085 points;
also written in the paper's simpler form as `outputs/faithful_2022/supfig2_map_2022.html`). Hover
shows the title, as in the paper, plus authors, date, source and cluster.

#### Fig 4b: classifier

![Fig 4b](outputs/faithful_2022/classifier/fig4b_classifier_scores.png)

Paper: test AUC 0.75. Ours: 0.734 on 514 test papers (602 level-0 vs 1,966 level-1, 80/20 split),
with the paper's model (`LogisticRegression(max_iter=1000)` on SPECTER). On the test split 28% of
level-0 and 3% of level-1 papers score 0.75 or more. The re-collected quantum papers average 0.10
(1.6% at 0.75 or more). **Reproduced.**

#### Fig 4d: scores on cs.AI and AF

![Fig 4d](outputs/faithful_2022/classifier/fig4d_csai_scores.png)

Paper: AF posts score near 1; 4,621 cs.AI papers admitted at 0.75. Ours: AF median 0.84, 60% of AF
posts at 0.75 or more, although the model never saw a forum post. Of 47,973 cs.AI papers up to
2022-06-04, 3,332 are admitted (-28%). Against v1.0's own classifier-added list (4,442) our
admissions have recall 0.37 and precision 0.49: the release does not ship the paper's model, ours
is retrained, and the two disagree on most borderline papers. Of the 356 papers that v1.0 reviewed
as `pos`, ours admits 78%. **Partially reproduced** (count), **not reproduced** (overlap with
v1.0's list).

#### Fig 4e: articles per year with admitted cs.AI papers

![Fig 4e](outputs/faithful_2022/classifier/fig4e_articles_per_year.png)

Paper: adding the admitted papers removes the post-2019 drop in arXiv counts. Ours: level-0 alone
falls from 157 (2018) to 100 (2021); with admitted cs.AI papers arXiv rises 480/621/831 over
2019-21. The 2013 spike (225) comes from UAI proceedings first posted to arXiv in 2013.
**Reproduced.**

#### Fig 4f: map with admitted papers

![Fig 4f](outputs/faithful_2022/classifier/fig4f_umap_with_filtered.png)

Paper: the admitted papers do not disrupt the cluster structure. Ours: 2,940 admitted papers not
already in the set are added to the 3,085, and UMAP and k-means are rerun. The new layout keeps
the five regions, but the k=5 partition of the original documents changes: ARI 0.45 between their
labels with and without the added papers. **Partially reproduced**: the map looks similar, the
partition is only moderately stable.

### 1.6 Verdict table

From [`outputs/faithful_2022/comparison.md`](outputs/faithful_2022/comparison.md): 32 rows; partially 15, reproduced 12, not reproduced 4, no verdict 1.

| claim | paper | ours | verdict | reason |
|---|---|---|---|---|
| Fig 1a: AF rises to ~430/yr (2021); arXiv peaks ~150 (2019) then falls | AF 2021 ~430; arXiv peak 2019 | AF 2017 103, 2021 523; arXiv peak 2018 (192), 2021 168 | partially | same shape (AF growth, arXiv drop-off after 2018-19); our AF 2021 count is higher |
| Fig 2b: AF and arXiv in different regions, smooth transition | separate, smooth | same-source share of 15 UMAP neighbours 0.75 (random mixing 0.57) | reproduced | sources segregate well above chance without a hard border |
| Fig 2c: the map captures temporal evolution | time gradient | r(year, mean year of 15 UMAP neighbours) = 0.41 | reproduced | nearby documents share publication years |
| Fig 3b/c: alignment foundations is the historical origin | foundations dominates 2015-16 | foundations share to 2016 0.60 vs 0.34 overall; oldest median year (2019): cluster 1, 2 | reproduced | foundations dominates 2015-16; cluster 1 ties the oldest median year (2019) |
| Table 1: AF posts | 2,138 | v1 raw 2,138; analysed 2,127 (1 duplicate and 10 event posts dropped) | reproduced | raw v1 count is exactly 2,138; dedup and events remove 11 |
| Table 1: arXiv level-0 | 707 | 602 | partially | v1 release carries 602 curated (score 1.0) papers, 105 short |
| Table 2: total clustered | 3,201 | 3,085 = 2127 AF + 602 + 356 | partially | 2,138 + 707 + 356 = 3,201 in the paper's numbers; we miss the 105 level-0 papers |
| Fig 1b: six researchers > 60 articles | Armstrong, Garrabrant, Demski, Wentworth, Christiano, Levine | 5/6 found; ours: S. Armstrong 267, R. Shah 202, S. Garrabrant 101, A. Demski 100, J. Wentworth 91, P. Christiano 75 | partially | Levine has fewer arXiv papers in v1 than in the paper; R. Shah's 173 Alignment Newsletter digests put him over 60 (29 posts without them) |
| Fig 1c: AF 1 to <5 researchers; arXiv long tail (>60 authors) | AF mostly 1-4; 3 arXiv papers > 60 | AF share 1-4 = 1.0; arXiv max 59, 0 > 60 | partially | Brundage 2020 (59) and Chen 2021 (58) are in; Bommasani 2021 (114) is v1 'unlabeled', not in the set; v1 AF has one author per post |
| Fig 2d: elbow supports k = 5 | k = 5 | k = 5 used; max-chord knee = 6 | partially | the inertia curve has no sharp elbow; k = 5 is a judgement call in both |
| UMAP n_neighbors=250 stable (paper: results unchanged) | stable | k-means ARI over 10 seeds mean 0.725 (min 0.554); UMAP 15-NN overlap mean 0.459 | partially | stability across seeds measured here; the paper reports no number |
| Table 2: cluster 1 (agent alignment) N | 567 | 504 (-63) | partially | 11% off |
| Table 2: cluster 2 (alignment foundations) N | 988 | 1049 (+61) | reproduced | 6% off |
| Table 2: cluster 3 (tool alignment) N | 593 | 489 (-104) | partially | 18% off |
| Table 2: cluster 4 (AI governance) N | 383 | 612 (+229) | not reproduced | 60% off |
| Table 2: cluster 5 (value alignment) N | 670 | 431 (-239) | not reproduced | 36% off |
| Table 2: cluster 1 (agent alignment) top-5 | S. Levine 55, P. Abbeel 34, A. Dragan 29, S. Russell 23, S. Armstrong 22 | R. Shah 48, S. Armstrong 40, S. Levine 30, A. Dragan 25, P. Abbeel 16 | reproduced | 4/5 of the paper's top 5 in ours; R. Shah ranks 1 here (AN digests), not in the paper's list |
| Table 2: cluster 2 (alignment foundations) top-5 | S. Armstrong 154, S. Garrabrant 95, A. Demski 94, J. Wentworth 57, Diffractor 44 | S. Armstrong 162, S. Garrabrant 90, A. Demski 84, J. Wentworth 64, Diffractor 44 | reproduced | 5/5 of the paper's top 5 in ours |
| Table 2: cluster 3 (tool alignment) top-5 | J. Steinhardt 20, D. Hendrycks 17, E. Hubinger 14, P. Christiano 13, P. Kohli 11 | R. Shah 35, E. Hubinger 19, D. Hendrycks 13, J. Steinhardt 13, P. Christiano 12 | reproduced | 4/5 of the paper's top 5 in ours; R. Shah ranks 1 here (AN digests), not in the paper's list |
| Table 2: cluster 4 (AI governance) top-5 | D. Kokotajlo 21, A. Dafoe 19, G. Worley 11, J. Clark 10, S. Armstrong 9 | S. Armstrong 43, R. Shah 34, S. Byrnes 25, R. Ngo 22, P. Christiano 17 | not reproduced | 1/5 of the paper's top 5 in ours; R. Shah ranks 2 here (AN digests), not in the paper's list |
| Table 2: cluster 5 (value alignment) top-5 | S. Armstrong 54, S. Byrnes 32, P. Christiano 29, R. Ngo 25, R. Shah 25 | R. Shah 78, P. Christiano 25, S. Armstrong 16, A. Shimi 14, J. Wentworth 14 | partially | 3/5 of the paper's top 5 in ours |
| Fig 3e: Gini foundations highest (~0.65), value next (~0.55), rest ~0.3-0.4 | 2 > 5 > {1,3,4} | order 2 > 5 > 4 > 1 > 3; 1: 0.31, 2: 0.62, 3: 0.25, 4: 0.36, 5: 0.47 | reproduced | paper bars read 2 > 5 > 4 > 1 > 3; ours matches exactly; Spearman vs read-off values 1.00 |
| Fig 3d: agent and tool mostly arXiv; foundations, governance, value mostly AF | text: 1, 3 mostly arXiv; bars read 0.64/0.05/0.48/0.14/0.07 | arXiv share 1: 0.55, 2: 0.12, 3: 0.55, 4: 0.41, 5: 0.08 | partially | 5/5 on the text's side of 0.5; largest gap to the bars: cluster 4 +0.27 |
| Cluster naming (Hungarian on top-author overlap) | labels by top researchers | share-weighted match: top-5 overlap 17/25; top-5-name match swaps governance/value: overlap 19/25, N4/N5 = 431/612 | partially | governance vs value labels are ambiguous (summed similarity 0.66 as labelled vs 0.54 swapped; both are marked '(ambiguous)'); the swap fits Table 2 N and names better but breaks the Gini order |
| Fig 4b: classifier test AUC | 0.75 | 0.734 (n_test 514) | reproduced | same model and split rule; 602 vs 707 positives |
| Fig 4b/d: quantum near 0, AF near 1 | quantum ~0, AF ~1 | quantum mean 0.10; AF median 0.84, 60% >= 0.75 | reproduced | quantum baseline re-collected (v1 has none); AF never seen in training |
| Fig 4d: cs.AI papers admitted at >= 0.75 | 4,621 | 3,332 of 47,973 cs.AI to 2022-06-04 | partially | -28%; our cs.AI snapshot and a 602-positive model |
| Fig 4d: admissions vs v1's own classifier-added set | 4,442 in v1 | recall 0.37, precision 0.49 | not reproduced | the v1 release does not ship the paper's model; ours is retrained |
| Fig 4d: admissions vs v1 classifier-added papers reviewed pos | 356 in v1 | recall 0.78, precision 0.083 | partially | precision is low by construction: only 356 of v1's 4,442 were reviewed pos |
| Fig 4e: filtering removes the post-2019 arXiv drop-off | arXiv rises after filtering | arXiv per year 2019/2020/2021: 480/621/831 | reproduced | level-0 alone drops after 2018; with admitted cs.AI it keeps rising (2013 spike: 225, old UAI proceedings first posted in 2013) |
| Fig 4f: admitted papers do not disrupt the cluster structure | not disrupted | 2,940 added to 3,085; original-doc k-means ARI with vs without added 0.45 | partially | ARI of the 5-cluster partition of the original docs, re-clustered with the added papers |
| Sensitivity: best-matching variant | - | main (score 0.855) | - | see variants_agreement.md |

### 1.7 Stability

Over 10 seeds (42-51) on the main set, k-means labels agree at a mean pairwise ARI of 0.725
(minimum 0.554), and UMAP layouts share on average 46% of each document's 15 nearest neighbours.
The paper reports results as unchanged across UMAP settings but gives no number. A k=5 partition
of 3,085 documents moves noticeably between seeds; the headline figures use seed 42.

### 1.8 Summary of the replication

What reproduces: the overall map (AF and arXiv in different regions, a time gradient), foundations
as the oldest and most concentrated cluster with the same five leading researchers, agent and tool
alignment as the arXiv-heavy clusters, the Gini ordering, the classifier's AUC and its use as a
filter. What does not: the governance and value alignment clusters (sizes, researchers, labels),
the exact admissions of the paper's classifier, and the paper's AF/arXiv balance in governance.
The causes found are the 105 missing level-0 papers, the newsletter digests, v1.0's one-author
forum records, and the instability of a k=5 partition of a few thousand documents.

---

## 2. Extension to 2026

Same methods, unchanged, on the 2022 data plus everything published to 2026-10-31. Documents are
admitted by the routes of PAPER_SPEC section 3, deduplicated in priority order.

### 2.1 Corpus composition

Sources: [`outputs/faithful_extended/corpus_report.json`](outputs/faithful_extended/corpus_report.json),
[`metrics.json`](outputs/faithful_extended/metrics.json),
[`table1_counts.csv`](outputs/faithful_extended/table1_counts.csv).

| route | admits | candidates | in the set |
|---|---|---|---|
| `v1_af` | v1.0 AF posts, non-event | 2,127 | 2,127 |
| `af_member_new` | AF posts not in v1.0 as AF posts, non-event | 2,555 | 2,549 |
| `v1_level0` | the 602 curated level-0 papers | 602 | 602 |
| `v1_classifier` | v1.0 classifier-added papers with score >= 0.75 | 4,415 | 4,415 |
| `stampy_curated` | StampyAI curated arXiv list (frozen 2023-11) | 1,743 | 437 |
| `classifier_csai` | cs.AI papers to the cutoff, our classifier >= 0.75 | 22,232 of 210,086 scored | 20,390 |
| `classifier_forum` | AI-tagged LessWrong and EA Forum posts, not AF, classifier >= 0.75 | 9,474 of 15,884 scored | 9,459 |
| **total** | | | **39,979** |

"In the set" counts documents after deduplication: a document admitted by an earlier route is not
counted again (most StampyAI ids are already level-0 or v1.0 classifier papers), and LW/AF
records of the same post are merged (21 records: 15 `classifier_forum`, 6 `af_member_new`).

By source group (AF membership): AF 4,676 (12%), LessWrong 7,388 (18%), EA Forum 2,071 (5%),
arXiv 25,844 (65%). By corpus: 8,098 records from v1.0, 31,881 newly collected.

Documents per year:

| <2015 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,103 | 325 | 396 | 574 | 1,056 | 1,314 | 1,806 | 2,348 | 3,069 | 4,132 | 4,347 | 7,842 | 11,667 |

\* to 2026-10-31. The source mix shifts sharply: AF was 49% of the 2015 documents and 23% of 2022,
but 1.8% of 2026; arXiv is 76% of 2026 (8,900 papers, all admitted by the cs.AI classifier).

Classifier admission rates by pool (score >= 0.75):

![corpus scores](outputs/faithful_extended/corpus_scores.png)

| pool | n | admitted | median score |
|---|---|---|---|
| cs.AI, all years to the cutoff | 210,086 | 10.6% | 0.12 |
| LessWrong AI-tagged, v1.0 | 1,226 | 61.9% | 0.87 |
| LessWrong AI-tagged, scraped | 12,508 | 59.1% | 0.85 |
| EA Forum AI safety | 5,422 | 66.1% | 0.90 |
| AF v1.0 (reference, not filtered) | 2,127 | 59.6% | 0.84 |
| level-0 (reference, not filtered) | 602 | 33.2% | 0.58 |

The forum pools score like AF itself. The classifier admits only a third of the curated level-0
papers, so as a filter it is far from the curation that defined the 2022 set.

Deduplication decisions (details in `corpus_report.json`):
- EA Forum crossposts of LessWrong/AF posts keep the LW/AF copy: 904 linked by
  `crosspost_foreign_id`, 1,123 more with the same title key within 7 days and 49 with the same
  title key and matching text at a larger gap (2,076 in all). The title key keeps only letters and
  digits, so "AISN #64" and "AISN#64", "human level" and "human-level", or a dropped "?" match.
- 158 posts that were LessWrong records in v1.0 are AF posts in the 2026 scrape. They keep the
  v1.0 record and count as AF (`af_member_new`); 152 of them are in the set, the other 6 merge
  with a same-post record.
- The 10 v1.0 AF events (1 tagged, 5 `[Event]` titles, 4 `/events/` URLs) are excluded here as in
  the 2022 set (`v1_af` 2,127 in both).
- 53 arXiv papers admitted by StampyAI or the classifier that are also in v1.0 keep the v1.0 record.
- One document of the 2022 main set is not in the extended set: arXiv 1910.01913 ("If MaxEnt RL
  is the Answer, What is the Question?") was reviewed `pos` in v1.0, which puts it in the 2022 set,
  but its v1.0 classifier score is 0.748, below the 0.75 of the `v1_classifier` route, and our
  classifier scores it 0.55. The 2022-to-extended comparisons (section 2.4, Fig 4f) therefore use
  3,084 shared documents.

### 2.2 Extended figures

Files: [`outputs/faithful_extended/`](outputs/faithful_extended/). Same plotting code as section 1,
year axes to 2026, four source groups instead of two. 2026 runs to October only; Fig 1a and 4e
mark it with a dotted last segment, an open marker and "2026 (to Oct)" on the axis.

#### Fig 1a: articles per year

![Fig 1a extended](outputs/faithful_extended/fig1a_articles_per_year.png)

AF has 708 posts in 2022 and peaks at 725 in 2023, then 422, 540 and 209 (2026 to October).
LessWrong (non-AF, admitted) rises to 2,072 in 2026, EA Forum to 486. Admitted arXiv papers grow
from 1,309 (2022) to 8,900 (2026), in step with cs.AI itself (14,808 to 53,244 papers).

#### Fig 1b and 1c: researchers

![Fig 1b extended](outputs/faithful_extended/fig1b_articles_per_researcher.png) ![Fig 1c extended](outputs/faithful_extended/fig1c_researchers_per_article.png)

83,183 researchers; 36 have more than 60 articles, all six of the paper's among them. The largest
counts are S. Armstrong 416, Zvi 314, R. Shah 258, J. Wentworth 171, N. Nanda 156. Fig 1c is drawn
on log axes because the largest arXiv author list has 3,435 names; 57 arXiv papers have more than
60 authors. Forum posts now carry co-authors (AF maximum 19), though 97% have 1-4.

#### Fig 2b and 2c: map by source and time

![Fig 2b extended](outputs/faithful_extended/fig2b_umap_source.png) ![Fig 2c extended](outputs/faithful_extended/fig2c_umap_time.png)

Forum posts occupy the upper left of the map and arXiv the rest; EA Forum points sit under the
LessWrong points and are hard to see at this size (the interactive map separates them). The time
gradient runs from the older AF region at the upper left toward the 2025-26 arXiv region at the
lower right. Fig 2c draws one arrow per source group from the centroid of its oldest third to
that of its newest; the EA Forum centroid moves less than 3% of the map's diagonal, so it has no
arrow (`figures.MIN_ARROW_FRAC`).

#### Fig 2d and 3a: clusters

![Fig 2d extended](outputs/faithful_extended/fig2d_umap_clusters.png) ![Fig 3a extended](outputs/faithful_extended/fig3a_umap_labeled.png)

k=5 as in the paper; the max-chord knee of the extended elbow is k=7 (section 3). k-means is very
stable at this size (mean pairwise ARI 0.997 over 10 seeds, minimum 0.995). UMAP layouts of a
10,000-document subsample share 33% of 15 nearest neighbours across seeds.

#### Fig 3b and 3c: clusters over time

![Fig 3b extended](outputs/faithful_extended/fig3b_cluster_counts.png) ![Fig 3c extended](outputs/faithful_extended/fig3c_cluster_fraction.png)

Yearly cluster shares ([`spread.json`](outputs/faithful_extended/spread.json)):

| year | 1 agent | 2 foundations | 3 tool | 4 governance | 6 LLM agent safety (new) |
|---|---|---|---|---|---|
| 2015 | 0.10 | 0.71 | 0.05 | 0.09 | 0.05 |
| 2018 | 0.33 | 0.32 | 0.19 | 0.12 | 0.04 |
| 2021 | 0.25 | 0.24 | 0.25 | 0.20 | 0.06 |
| 2022 | 0.15 | 0.24 | 0.21 | 0.34 | 0.06 |
| 2023 | 0.09 | 0.20 | 0.23 | 0.41 | 0.07 |
| 2024 | 0.12 | 0.14 | 0.31 | 0.32 | 0.11 |
| 2025 | 0.12 | 0.12 | 0.28 | 0.29 | 0.19 |
| 2026 | 0.12 | 0.11 | 0.21 | 0.20 | 0.36 |

#### Fig 3d and 3e: sources and Gini per cluster

![Fig 3d extended](outputs/faithful_extended/fig3d_source_share.png) ![Fig 3e extended](outputs/faithful_extended/fig3e_gini.png)

arXiv share 0.92/0.46/0.83/0.31/0.87 (clusters 1/2/3/4/6); Gini 0.29/0.33/0.27/0.36/0.25.

#### Sup Fig 1: word clouds

![Sup Fig 1 extended](outputs/faithful_extended/supfig1_wordclouds.png)

#### Fig 4d, 4e, 4f: the classifier on the extended set

![Fig 4d extended](outputs/faithful_extended/fig4d_csai_scores.png) ![Fig 4e extended](outputs/faithful_extended/fig4e_articles_per_year.png)

Fig 4d scores every cs.AI paper to the cutoff (210,086; median 0.12, 10.6% admitted; 7.0% up to
2021 and 11.5% from 2022) against the AF group of the extended set (4,676 posts after the same-post
merge; median 0.83, 57.9% at 0.75 or more), the level-0 papers and the quantum baseline. Fig 4e:
without the two classifier routes, arXiv in the set stops at 163 papers in 2022 and 25 in 2023
(level-0 and the frozen StampyAI list); with them it grows to 8,900 in 2026.

![Fig 4f extended](outputs/faithful_extended/fig4f_recluster_2022_docs.png)

Fig 4f places the 3,084 documents shared with the 2022 main set (section 2.1) on the extended map
and cross-tabulates their 2022 and extended clusters (section 2.4). It is 3,084, not 3,085,
because one 2022 document is not in the extended set: arXiv 1910.01913, reviewed `pos` in v1.0
but scored 0.748 by the v1.0 classifier, below the 0.75 of the `v1_classifier` route (section 2.1).

#### Table 2, extended

[`outputs/faithful_extended/table2.md`](outputs/faithful_extended/table2.md):

| | 1 agent alignment | 2 alignment foundations | 3 tool alignment | 4 AI governance (ambiguous) | 6 LLM agent safety and security (new) |
|---|---|---|---|---|---|
| N | 5,963 | 7,691 | 9,065 | 10,038 | 7,222 |
| top 5 | P. Abbeel 102, S. Levine 86, A. Dragan 68, R. Shah 64, C. Finn 43 | S. Armstrong 299, J. Wentworth 128, A. Demski 127, S. Garrabrant 107, J. Taylor 58 | R. Shah 97, N. Nanda 79, Zvi 48, E. Hubinger 43, D. Hendrycks 41 | Zvi 174, Dan H 82, S. Armstrong 71, 80000 Hours 65, R. Shah 61 | Y. Liu 35, Zvi 33, D. Song 28, B. Li 26, X. Hu 25 |
| paper's top 5 found | 3 | 4 | 2 | 1 | (no paper cluster) |

Forum display names are printed as the forums show them ("Zvi", "Dan H", "80000 Hours").

### 2.3 What the comparison table shows

[`outputs/faithful_extended/comparison.md`](outputs/faithful_extended/comparison.md) compares the
extended clusters with the paper's numbers. The Gini column uses the same Fig 3e read-off values
as the 2022 comparison (0.38/0.66/0.30/0.39/0.52). Paper cluster 5 (value alignment) has one row,
"no cluster matched": its one-to-one partner has similarity 0.03, below 0.15, and its slot went
to cluster 6. It gets no arXiv share and no Fig 3d side match; the four matched clusters are all
on the paper's side of 0.5 (4 of 4).

### 2.4 Cluster mapping and what changed

The extended clusters are a new k-means fit on all 39,979 documents, named by the same Hungarian
matching against the paper's Table 2. k-means id to label: 0 tool alignment (similarity 0.46),
1 governance (0.58), 2 agent alignment (0.69), 3 none (paired with value alignment at 0.03, so
cluster 6), 4 foundations (0.84). On the 3,084 documents that are in both the 2022 main set and
the extended set, the two partitions agree at ARI 0.54, and 73.0% of documents keep the same
paper label.

| cluster | N | arXiv | LW + EA | AF | main routes | v1.0 records | from 2025-26 |
|---|---|---|---|---|---|---|---|
| 1 agent alignment | 5,963 | 0.92 | 0.03 | 0.05 | cs.AI classifier 0.58, v1 classifier 0.28 | 0.35 | 0.39 |
| 2 alignment foundations | 7,691 | 0.46 | 0.27 | 0.27 | cs.AI 0.29, forum classifier 0.27, v1 AF 0.16 | 0.37 | 0.29 |
| 3 tool alignment | 9,065 | 0.83 | 0.08 | 0.10 | cs.AI 0.69 | 0.16 | 0.51 |
| 4 AI governance (ambiguous) | 10,038 | 0.31 | 0.58 | 0.11 | forum classifier 0.58, cs.AI 0.25 | 0.13 | 0.46 |
| 6 LLM agent safety and security (new) | 7,222 | 0.87 | 0.09 | 0.03 | cs.AI 0.82 | 0.06 | 0.80 |

What changed relative to 2022:
- **Three clusters keep their identity.** Foundations (similarity 0.84; Armstrong, Wentworth,
  Demski, Garrabrant), agent alignment (0.69; Abbeel, Levine, Dragan) and tool alignment (0.46;
  now with Nanda and Hendrycks) are recognisably the paper's clusters.
- **Governance becomes the forum cluster.** It is the largest cluster, 58% LessWrong and EA Forum
  posts admitted by the forum classifier; its word cloud is AGI, risk, safety, people. Its label
  is marked ambiguous: its top five hold two of the paper's value-alignment five (Armstrong,
  Shah) and one of its governance five.
- **Value alignment has no counterpart.** The cluster paired with it has a similarity of 0.03,
  below the 0.15 threshold, so it is a new cluster, named from its evidence
  ([`cluster_evidence.md`](outputs/faithful_extended/cluster_evidence.md)): **LLM agent safety and
  security (new)**. It is 87% arXiv and 80% from 2025-26; its central titles are LLM-agent safety
  frameworks, agentic-system security surveys and agent benchmarks, and its top researchers
  (Y. Liu, D. Song, B. Li, X. Hu) are none of the paper's. The paper's value-alignment researchers
  now sit mostly in foundations (similarity 0.42) and governance (0.29).
- **Foundations shrinks in share** from 0.71 of the documents in 2015 to 0.11 in 2026, and is no
  longer mostly AF (arXiv 0.46).
- **Concentration falls.** Gini is 0.25-0.36 everywhere; foundations (0.33) is no longer the
  highest (governance 0.36). Many more researchers contribute.
- **Fig 3d** still has agent and tool alignment mostly arXiv and foundations and governance mostly
  forum posts; the new cluster 6 is mostly arXiv.

These differences are partly about the field and partly about admission: the cs.AI classifier
contributes 20,390 papers, half of the set, and it was trained on 2022 data (section 5).

---

## 3. The elbow k on the extended set (k=7)

The paper chose k from its elbow plot. The same rule, the max-chord knee of the k=1..20 inertia
curve, gives **k=7** on the extended set (k=5 on its documents up to 2022, k=6 on those from 2023;
section 4). The k=7 run is in [`outputs/faithful_extended/elbow_k/`](outputs/faithful_extended/elbow_k/)
with its own Table 2, Fig 3a-e, word clouds, evidence and metrics, and as the "cluster (elbow
k=7)" colouring of the extended map. It is as stable as k=5 (seed ARI mean 0.995, minimum 0.991)
and agrees with the k=5 partition at ARI 0.56.

![Fig 3a elbow k](outputs/faithful_extended/elbow_k/fig3a_umap_labeled.png)

| cluster | N | similarity | arXiv | LW + EA | AF | top 5 | central titles |
|---|---|---|---|---|---|---|---|
| 1 agent alignment | 5,173 | 0.67 | 0.93 | 0.02 | 0.05 | P. Abbeel 99, S. Levine 86, A. Dragan 65, R. Shah 52, C. Finn 42 | reinforcement-learning methods and surveys |
| 2 alignment foundations | 5,300 | 0.74 | 0.51 | 0.19 | 0.30 | S. Armstrong 233, A. Demski 111, J. Wentworth 109, S. Garrabrant 105, Diffractor 56 | decision theory, counterfactuals, logical uncertainty |
| 3 tool alignment (ambiguous) | 6,328 | 0.246 | 0.84 | 0.07 | 0.09 | R. Shah 64, N. Nanda 56, E. Perez 37, Y. Liu 33, Zvi 33 | LLM reasoning benchmarks and evaluations |
| 4 AI governance (ambiguous) | 6,427 | 0.32 | 0.34 | 0.56 | 0.10 | Zvi 107, Dan H 75, Z. Stein-Perlman 51, Buck 38, C. Katzke 37 | regulation, fundraisers, risk management |
| 5 value alignment (ambiguous) | 6,902 | 0.362 | 0.32 | 0.53 | 0.15 | Zvi 118, S. Armstrong 116, S. Byrnes 77, R. Shah 63, J. Carlsmith 45 | AI-futures, pause and treaty essays |
| 6 LLM agent safety and security (new) | 5,974 | (tool 0.05) | 0.88 | 0.09 | 0.03 | Y. Liu 28, Zvi 26, D. Song 23, X. Hu 22, D. Liu 21 | LLM-agent safety and security |
| 7 deep learning and robustness (new) | 3,875 | (tool 0.24) | 0.85 | 0.04 | 0.10 | N. Nanda 27, R. Shah 27, D. Hendrycks 26, J. Steinhardt 19, B. Li 15 | deep-learning methods, robustness, classic ML papers |

Three of the k=7 paper labels are near ties and are marked ambiguous
([`elbow_k/table2.md`](outputs/faithful_extended/elbow_k/table2.md)):
- **Tool alignment: cluster 3 vs cluster 7.** Cluster 3 takes the label at 0.246, cluster 7 is at
  0.241. None of the paper's tool top five is in cluster 3's top five; cluster 7 holds Hendrycks
  and Steinhardt and the paper's tool words (neural network, dataset, training, robustness). The
  Hungarian matching gives tool alignment to cluster 3 only because cluster 7's similarity is
  marginally lower; read cluster 7 as the 2022 tool cluster's continuation and cluster 3 as LLM
  evaluation work.
- **Governance vs value: clusters 4 and 5.** Cluster 5 is slightly closer to paper governance
  (0.364) than to paper value alignment (0.362), and closer to paper governance than cluster 4
  (0.323) is. Its top five share three of the paper's value-alignment five (Armstrong, Byrnes,
  Shah), but its central titles are AI-futures, pause and treaty essays. Cluster 4 is the policy
  and organisations side of the same forum discussion.

So the extra clusters at k=7 are the LLM-agent work (as at k=5), a deep-learning and robustness
cluster split off tool alignment, and a split of the forum discussion into a policy side
(cluster 4) and an AI-futures side (cluster 5). On the 3,084 shared 2022 documents the k=7
partition agrees with the 2022 one at ARI 0.59 (58.7% same paper label; the 2022 tool cluster
goes mostly to cluster 7).

---

## 4. Are topics more spread out now?

The hypothesis: alignment topics are much more spread out after 2022 than before. With the paper's
methods the test is limited to its representation (768-d SPECTER embeddings) and its clustering
(k=5 on the extended fit; k=7 as a check). Three measures per publication year
([`spread.json`](outputs/faithful_extended/spread.json), [`spread.png`](outputs/faithful_extended/spread.png)):

- **entropy**: Shannon entropy of the year's distribution over the 5 clusters, divided by ln 5
  (1 = equally spread over all five);
- **centroid distance**: mean cosine distance of the year's documents to the year's mean vector;
- **pairwise distance**: mean pairwise cosine distance of 325 random documents per year (the
  smallest yearly count from 2015), averaged over 50 draws, so that year sizes do not drive the
  measure.

Each is also computed within AF, LW+EA and arXiv (58 documents per group-year, the smallest
group-year count from 2018), and for a **fixed source mix**: per-group values recombined with the
pooled 2015-2026 group weights (AF 0.12, LW+EA 0.24, arXiv 0.64). This removes the effect of the
changing source mix.

![spread](outputs/faithful_extended/spread.png)

Per year (all documents):

| year | n | entropy | centroid dist. | pairwise dist. | AF / LW+EA / arXiv share | fixed-mix pairwise |
|---|---|---|---|---|---|---|
| 2015 | 325 | 0.620 | 0.144 | 0.268 | 0.49 / 0.08 / 0.42 | - |
| 2016 | 396 | 0.797 | 0.163 | 0.299 | 0.31 / 0.02 / 0.67 | - |
| 2017 | 574 | 0.827 | 0.160 | 0.294 | 0.29 / 0.05 / 0.67 | - |
| 2018 | 1,056 | 0.889 | 0.159 | 0.293 | 0.24 / 0.05 / 0.70 | 0.268 |
| 2019 | 1,314 | 0.917 | 0.158 | 0.292 | 0.29 / 0.05 / 0.67 | 0.276 |
| 2020 | 1,806 | 0.943 | 0.165 | 0.302 | 0.24 / 0.10 / 0.66 | 0.281 |
| 2021 | 2,348 | 0.949 | 0.170 | 0.310 | 0.22 / 0.11 / 0.67 | 0.285 |
| 2022 | 3,069 | 0.926 | 0.157 | 0.291 | 0.23 / 0.34 / 0.43 | 0.282 |
| 2023 | 4,132 | 0.888 | 0.152 | 0.281 | 0.18 / 0.45 / 0.37 | 0.280 |
| 2024 | 4,347 | 0.934 | 0.160 | 0.294 | 0.10 / 0.28 / 0.62 | 0.279 |
| 2025 | 7,842 | 0.956 | 0.151 | 0.279 | 0.07 / 0.26 / 0.67 | 0.268 |
| 2026 | 11,667 | 0.940 | 0.142 | 0.265 | 0.02 / 0.22 / 0.76 | 0.261 |

(Before 2018 LW+EA has fewer than 58 documents a year, so those years have no fixed-mix distance.)

2015-2022 vs 2023-2026 (means of the yearly values; "2022 vs 2026" compares the two single years):

| measure | all | 2022 vs 2026 | fixed source mix | AF | LW+EA | arXiv |
|---|---|---|---|---|---|---|
| entropy | 0.859 to 0.929 | 0.926 to 0.940 | 0.906 to 0.947 | 0.658 to 0.889 | 0.564 to 0.659 | 0.870 to 0.910 |
| centroid distance | 0.159 to 0.152 | 0.158 to 0.142 | 0.150 to 0.146 | 0.128 to 0.136 | 0.123 to 0.126 | 0.169 to 0.157 |
| pairwise distance | 0.294 to 0.280 | 0.291 to 0.265 | 0.278 to 0.272 | 0.241 to 0.254 | 0.233 to 0.237 | 0.310 to 0.290 |

With the k=7 clusters, entropy moves the same way (0.865 to 0.940); from 2022 to 2026 it falls
(0.948 to 0.918) as the LLM-agent cluster takes 36% of 2026.

Elbows refitted on subsets ([`spread.json`](outputs/faithful_extended/spread.json)): the max-chord
knee is k=5 for documents up to 2022 (11,991) and k=6 for documents from 2023 on (27,988), also
k=6 on a random 11,991 of them; k=7 for all. The normalized curves nearly overlap (last panel above).

**What the faithful method can say.**
- In SPECTER space the documents of a year are **not more dispersed after 2022**. Both distance
  measures fall slightly, most clearly from 2022 to 2026 (pairwise 0.291 to 0.265). The fall comes
  from arXiv (0.310 to 0.290). With the source mix held fixed the 2015-22 and 2023-26 means are
  nearly flat (0.278 to 0.272), although the fixed-mix yearly series also falls after 2022 (0.282
  in 2022, 0.261 in 2026).
- Within the forums dispersion rises a little: AF pairwise 0.241 to 0.254, LW+EA 0.233 to 0.237.
  AF cluster entropy rises most (0.658 to 0.889): AF posts now spread over all five clusters
  instead of sitting mostly in foundations.
- Cluster entropy rose from 2015 to 2021 (0.62 to 0.95), as the field moved from one dominant
  cluster to several. Since 2019 it stays between 0.89 and 0.96, close to its ceiling of 1.
- More clusters fit the recent documents slightly better (knee 6 vs 5 at equal size). This is weak
  evidence of more structure, not of more spread.

**What it cannot say.**
- Entropy over k=5 clusters measures balance across five fixed bins, not the number of topics. It
  cannot exceed 1 and is near 1 already in 2020, so it cannot register further diversification.
- SPECTER (2020) was trained on citation links between scientific papers that predate most current
  alignment vocabulary. Topics that are distinct to a reader (interpretability, evaluations,
  control, scheming) may lie close together in its space; a falling distance may mean the model
  sees recent LLM papers as similar, not that they are.
- What is measured is what the 2022 classifier admits. It was trained on 2022 level-0 papers, so it
  favours documents that resemble 2022 alignment work; new directions that do not resemble it are
  under-admitted, which biases the test against finding spread.
- arXiv admission is limited to cs.AI. Much recent alignment work is in cs.LG and cs.CL only.
- The source mix changes by an order of magnitude (AF 49% of 2015, 2% of 2026), and 2026 runs only
  to October 31.

The faithful method therefore gives no support for "topics are more spread out now", but it is not
a strong test of it. [docs/MODERN_PROPOSAL.md](docs/MODERN_PROPOSAL.md) sets out a 2x2 design
(paper vs modern methods, 2022 vs 2026 data) that separates the two explanations.

---

## 5. Limitations

Data:
- The v1.0 release lacks 105 of the paper's 707 level-0 papers, has one author per forum post,
  and does not ship the paper's classifier; the quantum baseline was re-collected with our own rule.
- Forum scrapes reflect what the APIs served on 2026-11-01. The tag counts shown by the forums are
  higher than what the APIs return (LessWrong "AI" 22,009 vs 16,112; EA "AI safety" 7,249 vs
  5,471); the difference includes drafts and deleted posts, and may include posts we could not reach.
  Posts whose API record names no user (deleted accounts) have no authors; the maps show them as
  "(no author listed)".
- arXiv is the 2026-10-27 snapshot plus an API gap fill; papers submitted after 2026-10-29 18:00 UTC
  were not yet announced, and metadata revisions after 2026-10-23 are not included.
- LessWrong and EA Forum candidates are prefiltered by one core tag each; alignment posts without
  that tag are not candidates.
- Deduplication leaves one EA/LW title-key pair posted 7.1 days apart (just outside the 7-day
  crosspost window) and 16 same-title LW/AF groups (32 documents) whose texts, authors or dates
  differ: recurring threads, reposted calls and distinct posts by different authors.

Method:
- k=5 is the paper's choice and is kept for comparability; the elbow does not single it out
  (knee 6 in 2022, 7 extended). The 2022 partition is only moderately stable (seed ARI mean 0.73,
  Fig 4f ARI 0.45).
- Cluster naming by top-researcher overlap is weak in places, and those labels are marked
  ambiguous rather than changed: governance and value alignment in 2022 (section 1.4), governance
  in the extended k=5 run, and tool, governance and value alignment at k=7 (section 3). The
  extended k=5 run has no value-alignment cluster at all (similarity 0.03).
- Researcher identity merges name variants by rule and a short alias list. Forum pseudonyms are
  kept as shown (e.g. "Diffractor", "Zvi"); organization accounts ("80000 Hours") count as
  researchers, as they would in the paper's method.
- The extended classifier admits 22,232 cs.AI papers but only a third of the curated level-0
  papers; its precision on 2023-26 papers is unmeasured. The new LLM agent safety and security
  cluster (80% from 2025-26) suggests it admits much general LLM-agent and security work.
- Where the paper gives no numbers (Fig 3d, 3e) its values were read off its figures; the read-off
  values are stated and used in both comparisons.
- Embeddings for the large extended pools are fp16 (31,338 of the 39,979 documents in the set);
  against fp32 the minimum cosine is 0.999999 and classifier scores differ by at most 0.003 on a
  256-document check.

Code: the loaders have no known open bugs; the data issues that remain are listed in
[data/README.md](data/README.md#known-data-issues).

---

## 6. Next step

[docs/MODERN_PROPOSAL.md](docs/MODERN_PROPOSAL.md) proposes the same analysis with current
methods: long-context or summary-based embeddings, clustering in a reduced space with a topic
hierarchy instead of a single k, a validated LLM relevance filter over cs.AI, cs.LG, cs.CL, cs.CY
and stat.ML, and labelled clusters with a human check. It also defines the 2x2 comparison (paper
vs modern methods, on 2022 and 2026 data) that would show whether an answer to the spread question
comes from the field or from the method.
