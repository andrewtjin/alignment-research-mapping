# Interactive alignment maps

| file | role | documents | built from |
|---|---|---|---|
| `alignment_map.html` | canonical map of the extended run | the extended analysis set: v1 (2022) data plus new data to 2026-10-31 | `data/interim/analysis_extended.parquet` + `outputs/faithful_extended/assignments.parquet` (+ `outputs/faithful_extended/elbow_k/assignments.parquet` for the elbow-k colouring) |
| `alignment_map_2022.html` | **canonical 2022 map** | the faithful 2022 main set (v1 AF posts + level-0 + reviewed classifier-added papers), selected by the same rule as `scripts/20_faithful_2022.py` | `data/interim/v1_docs.parquet` + `outputs/faithful_2022/assignments.parquet` |

`outputs/faithful_2022/supfig2_map_2022.html` (written by `scripts/20_faithful_2022.py`) is the
**reproduction of the paper's Sup Fig 2**: the same 2022 main set in the paper's simpler form (one
plotly scatter, title on hover, a cluster / source / year / corpus menu). The two 2022 files show
the same documents, coordinates and clusters; `alignment_map_2022.html` adds search, the admission
route and the compact layout below. The page header of each map gives its document count.

All are single self-contained HTML files (plotly.js and the data are inside the file). They work
offline. Each point is one document, placed by the 2-D UMAP of its SPECTER embedding
(`n_neighbors=250`, seed 42) and coloured by its k=5 k-means cluster on the 768-d embedding. A
cluster carries the name of the paper's Table 2 cluster it matches by top researchers (Hungarian
matching) only when the match similarity is at least 0.15 (`faithful.LABEL_THRESHOLD`); other
clusters are shown as `<name> (new)` with the name from `config/cluster_names.json`, or as
`unnamed cluster N` until one is given. A kept paper label is marked `(ambiguous)` when the
match is weak (another paper cluster is closer, another of our clusters is about as close, or the
top-5 names point to a different paper cluster; `faithful.label_ambiguity`, reasons in the run's
`metrics.json` and `table2.md`). The evidence behind every name is in the run's
`cluster_evidence.md` (see `src/armap/naming.py`).

## Opening

Double-click the file, or drag it onto a browser window (Chrome, Edge or Firefox). Loading takes a
few seconds while the data is parsed. Nothing needs to be installed and no server is required.

## Using

- **Hover** over a point: title, authors (first three, then `+N`; `(no author listed)` for the
  forum posts whose API record names no user, e.g. a deleted account), publication date, source,
  cluster (and, in the extended map, the elbow-k cluster), corpus (`v1_2022` = record from the
  2022 v1.0 dataset, `scrape_2026` = newly collected) and admission route (how the document
  entered the analysis set; see `docs/PAPER_SPEC.md` section 3).
- **Click** a point to open the post or paper in a new tab. Every forum link carries the post id
  and slug (`/posts/<id>/<slug>`); arXiv links go to the abstract page.
- **Colour by** (drop-down): cluster (k=5), cluster (elbow k) in the extended map, where k is the
  max-chord knee of the extended k-means elbow, source (Alignment Forum, LessWrong, EA Forum,
  arXiv), year (documents before 2015 are grouped), corpus, or admission route.
- **Legend**: click an entry to hide or show that group; double-click an entry to show only that
  group (double-click again to show all). Cluster entries carry the cluster names described above.
- **Highlight titles containing**: type part of a title (case-insensitive); matching documents are
  drawn in red on top and everything else is faded. Clear the box to reset.
- Scroll to zoom, drag to pan, double-click on empty space to reset the view.
- URL parameters preset the view, e.g. `alignment_map.html?mode=route&q=interpretability`
  (`mode` is one of `cluster`, `cluster_elbow` (extended map), `source`, `year`, `corpus`,
  `route`).

## Rebuilding

```
uv run python scripts/50_graph.py              # alignment_map.html (after 35_build_corpus.py and 40_extended.py)
uv run python scripts/50_graph.py --run 2022   # alignment_map_2022.html (after 20_faithful_2022.py)
```

To keep the files small, coordinates are stored to 0.01 UMAP units, titles are cut at 150
characters, hover text is assembled in the browser, and forum and arXiv links are stored as a
shared prefix plus the post id and slug / arXiv id.
