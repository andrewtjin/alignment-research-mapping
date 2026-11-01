"""Interactive alignment map (the paper's Sup Fig 2, extended to 2026).

Joins a canonical docs parquet with the assignments.parquet written by
20_faithful_2022.py or 40_extended.py (UMAP coordinates + cluster) and writes
one self-contained HTML (plotly.js inlined, data embedded once, column-wise).
Hover shows title, authors, date, source, cluster(s), corpus and admission
route; a dropdown recolours by cluster / source / year / corpus / admission
route, and for the extended run also by the elbow-k clustering
(outputs/faithful_extended/elbow_k/assignments.parquet, when present). Legend
entries toggle groups and carry the cluster labels of the analysis run
(armap.naming); a search box highlights titles containing a string; clicking a
point opens its canonical URL (forum posts with their slug) in a new tab.

``--run 2022`` maps the 2022 main set, selected from v1_docs.parquet by the
same rule as 20_faithful_2022.py (faithful.v1_main_set); the run stops if the
assignments are for a different set.

Usage:
    uv run python scripts/50_graph.py                # extended set -> outputs/graph/alignment_map.html
    uv run python scripts/50_graph.py --run 2022     # faithful 2022 set -> alignment_map_2022.html
    uv run python scripts/50_graph.py --docs P --assignments P --out P [--title T]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from armap import faithful as F
from armap.graph import build_alignment_map, payload_urls, read_payload

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
GRAPH = ROOT / "outputs" / "graph"
EXTENDED = ROOT / "outputs" / "faithful_extended"
RUNS = {
    "2022": (INTERIM / "v1_docs.parquet", ROOT / "outputs" / "faithful_2022" / "assignments.parquet",
             GRAPH / "alignment_map_2022.html", "Alignment research map, v1 data (2022)"),
    "extended": (INTERIM / "analysis_extended.parquet", EXTENDED / "assignments.parquet",
                 GRAPH / "alignment_map.html",
                 "Alignment research map, v1 2022 + new data to 2026-10-31"),
}
ELBOW = {"extended": EXTENDED / "elbow_k" / "assignments.parquet"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", choices=sorted(RUNS), default="extended", help="preset paths")
    ap.add_argument("--docs", type=Path, default=None)
    ap.add_argument("--assignments", type=Path, default=None)
    ap.add_argument("--elbow-assignments", type=Path, default=None,
                    help="assignments of a second clustering, shown as an extra colour mode")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    explicit = args.docs is not None or args.assignments is not None
    docs, assign, out, title = RUNS[args.run]
    args.preset = None if explicit else args.run
    args.docs = args.docs or docs
    args.assignments = args.assignments or assign
    args.elbow_assignments = args.elbow_assignments or (None if explicit else ELBOW.get(args.run))
    args.out = args.out or out
    args.title = args.title or title
    return args


def load_docs(path: Path, preset: str | None) -> pd.DataFrame:
    """The documents of the analysed set; for the 2022 preset, the main set by 20's rule."""
    df = pd.read_parquet(path)
    if preset == "2022":
        df = F.v1_main_set(df)
    return df.drop_duplicates("doc_id")


def joined(docs: pd.DataFrame, assignments: Path, strict: bool) -> pd.DataFrame:
    """Docs of the analysed set with coordinates, clusters and an admission route.

    ``strict``: the assignments must cover exactly the documents in ``docs``."""
    if not assignments.exists():
        raise SystemExit(f"{assignments} not found; run the analysis (20 or 40) first")
    a = pd.read_parquet(assignments)
    if strict and set(a["doc_id"]) != set(docs["doc_id"]):
        extra = set(a["doc_id"]) - set(docs["doc_id"])
        missing = set(docs["doc_id"]) - set(a["doc_id"])
        raise SystemExit(f"{assignments} is not the 2022 main set: {len(extra)} assigned documents "
                         f"are outside it and {len(missing)} of its documents are unassigned; "
                         f"rerun 20_faithful_2022.py")
    keep = ["doc_id", "umap_x", "umap_y", "cluster", "cluster_label"]
    route = None
    for col in ("admission_route", "paper_set"):
        if col in a and a[col].notna().any():
            route = a[["doc_id", col]].rename(columns={col: "map_route"})
            break
    df = docs.merge(a[keep], on="doc_id", how="inner")
    if route is not None:
        df = df.merge(route, on="doc_id", how="left")
    else:
        df["map_route"] = df.get("admission_route")
    missing = len(a) - len(df)
    if missing:
        raise SystemExit(f"{missing} assigned documents are missing from the docs parquet")
    return df.sort_values("doc_id").reset_index(drop=True)


def cluster_names(frame: pd.DataFrame, metrics: Path | None = None) -> dict[int, str]:
    """Cluster number -> label as written by the analysis run; paper labels that the run's
    metrics.json flags as ambiguous (faithful.label_ambiguity) carry the same marker as its
    figures."""
    amb = {}
    if metrics is not None and metrics.exists():
        amb = json.loads(metrics.read_text(encoding="utf-8")).get("cluster_label_ambiguous", {})
    return {int(c): str(l) + (F.AMBIGUOUS_SUFFIX if str(int(c)) in amb else "")
            for c, l in zip(frame["cluster"], frame["cluster_label"])}


def elbow_mode(df: pd.DataFrame, path: Path | None) -> list[tuple]:
    """The elbow-k clustering as an extra colour mode (empty when not available)."""
    if path is None or not path.exists():
        return []
    e = pd.read_parquet(path, columns=["doc_id", "cluster", "cluster_label"]).set_index("doc_id")
    if set(e.index) != set(df["doc_id"]):
        raise SystemExit(f"{path} covers different documents than the map; rerun 40_extended.py")
    e = e.loc[df["doc_id"]].reset_index()
    metrics = path.parent / "metrics.json"
    k = (json.loads(metrics.read_text(encoding="utf-8"))["k"] if metrics.exists()
         else e["cluster"].nunique())
    return [("cluster_elbow", f"cluster (elbow k={k})", e["cluster"].to_numpy(),
             cluster_names(e, metrics))]


def main() -> int:
    args = parse_args()
    docs = load_docs(args.docs, args.preset)
    df = joined(docs, args.assignments, strict=args.preset == "2022")
    extra = elbow_mode(df, args.elbow_assignments)
    out = build_alignment_map(df, df[["umap_x", "umap_y"]].to_numpy(), df["cluster"].to_numpy(),
                              args.out, cluster_names=cluster_names(df, args.assignments.parent / "metrics.json"),
                              title=args.title,
                              route_col="map_route", extra_clusterings=extra)
    payload = read_payload(out.read_text(encoding="utf-8"))
    urls = payload_urls(payload)
    n_http = sum(u.startswith(("http://", "https://")) for u in urls)
    print(f"wrote {F.repo_relative(out)}: {payload['n']} points, {n_http} with an http(s) url, "
          f"{out.stat().st_size / 1e6:.2f} MB")
    print({m: dict(zip(e["names"], np.bincount(e["codes"], minlength=len(e["names"])).tolist()))
           for m, e in payload["modes"].items() if m != "year"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
