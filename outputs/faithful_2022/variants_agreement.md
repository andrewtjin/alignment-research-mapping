# Sensitivity variants against the paper

Paper: sizes 567/988/593/383/670 (clusters 1-5: agent, foundations, tool, governance, value); Gini foundations > value > rest; agent and tool mostly arXiv, the rest mostly AF.
Score = mean of top-5 overlap/25, Fig 3d sides matched/5, Gini order (foundations first 0.5 + value second 0.5) and 1 - size MAPE.

- `main`: AF all dates non-event + level-0 (score 1.0) + classifier-added pos
- `af_le_2022_03_21`: (a) AF <= 2022-03-21 non-event + level-0 + classifier-added pos
- `no_newsletter`: (b) main set minus Alignment Newsletter digest posts
- `v0_af2022_level0`: reference: AF <= 2022-03-21 + level-0 only (earlier headline set)

| set | n_docs | sizes_1to5 | size_MAE | size_MAPE | top5_overlap_by_cluster | top5_overlap_of_25 | gini_1to5 | gini_order | gini_2_then_5 | gini_rho | arxiv_share_1to5 | share_sides_of_5 | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 3085 | 504/1049/489/612/431 | 139.2 | 0.261 | 4/5/4/1/3 | 17 | 0.31/0.62/0.25/0.36/0.47 | 2>5>4>1>3 | True | 1.0 | 0.55/0.12/0.55/0.41/0.08 | 5 | 0.8549 |
| af_le_2022_03_21 | 2959 | 483/507/597/684/688 | 177.6 | 0.291 | 4/5/4/2/1 | 16 | 0.31/0.61/0.29/0.38/0.54 | 2>5>4>1>3 | True | 1.0 | 0.59/0.14/0.47/0.36/0.12 | 4 | 0.7873 |
| no_newsletter | 2912 | 428/526/586/669/703 | 185.4 | 0.304 | 4/5/4/2/1 | 16 | 0.28/0.61/0.27/0.36/0.54 | 2>5>4>1>3 | True | 1.0 | 0.65/0.14/0.49/0.36/0.11 | 4 | 0.784 |
| v0_af2022_level0 | 2603 | 416/446/514/587/640 | 201.2 | 0.305 | 4/5/4/2/1 | 16 | 0.31/0.61/0.29/0.46/0.64 | 5>2>4>1>3 | False | 0.9 | 0.48/0.05/0.46/0.19/0.05 | 3 | 0.4837 |

Best-matching set (excluding the v0 reference): `main`.
