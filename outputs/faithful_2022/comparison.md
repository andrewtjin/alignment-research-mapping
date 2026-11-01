# Kirchner et al. 2022 vs this replication (2022 data)

Main set: v1 AF non-event (all dates) + v1 level-0 (score 1.0) + v1 classifier-added papers reviewed `pos` (PAPER_SPEC section 2). Classifier rows: `outputs/faithful_2022/classifier/metrics.json`. Figures: `outputs/faithful_2022/` (Fig 1-3, Sup Fig 1, `supfig2_map_2022.html`) and `outputs/faithful_2022/classifier/` (Fig 4).
Verdicts: partially 15, reproduced 12, not reproduced 4, - 1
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
