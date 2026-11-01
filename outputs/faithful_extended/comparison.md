| metric | paper | ours | note |
|---|---|---|---|
| N AF posts (paper) / AF members, v1 + scraped (ours) | 2138 | 4676 | AF group: v1_af + af_member_new |
| N arXiv level-0 (paper) / all admitted arXiv (ours) | 707 | 25844 | arXiv group: level-0 + v1 classifier + StampyAI + cs.AI classifier |
| chosen k | 5 | 5 | max-chord knee of our elbow = 7 |
| sum of cluster sizes | 3201 | 39979 | paper Table 2 sums to 3,201 vs 2,845 docs (unexplained in the paper) |
| cluster 1 (agent alignment) N | 567 | 5963 |  |
| cluster 1 (agent alignment) Gini | 0.38 | 0.29 | paper value read off Fig 3e |
| cluster 1 (agent alignment) arXiv share | mostly arXiv | 0.917 | Fig 3d |
| cluster 1 (agent alignment) top-5 overlap | 5 | 3 | paper top-5 researchers found in our top-5 |
| cluster 2 (alignment foundations) N | 988 | 7691 |  |
| cluster 2 (alignment foundations) Gini | 0.66 | 0.332 | paper value read off Fig 3e |
| cluster 2 (alignment foundations) arXiv share | mostly AF | 0.46 | Fig 3d |
| cluster 2 (alignment foundations) top-5 overlap | 5 | 4 | paper top-5 researchers found in our top-5 |
| cluster 3 (tool alignment) N | 593 | 9065 |  |
| cluster 3 (tool alignment) Gini | 0.3 | 0.274 | paper value read off Fig 3e |
| cluster 3 (tool alignment) arXiv share | mostly arXiv | 0.825 | Fig 3d |
| cluster 3 (tool alignment) top-5 overlap | 5 | 2 | paper top-5 researchers found in our top-5 |
| cluster 4 (AI governance) N | 383 | 10038 |  |
| cluster 4 (AI governance) Gini | 0.39 | 0.359 | paper value read off Fig 3e |
| cluster 4 (AI governance) arXiv share | mostly AF | 0.305 | Fig 3d |
| cluster 4 (AI governance) top-5 overlap | 5 | 1 | paper top-5 researchers found in our top-5 |
| cluster 5 (value alignment) | N 670 | no cluster matched | its one-to-one partner has similarity 0.03, below 0.15; its slot went to cluster 6 LLM agent safety and security (new) |
| researchers with >60 articles (paper's six found) | 6 | 6 | we have 36 over 60 |
