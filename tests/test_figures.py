import matplotlib
import numpy as np

from armap import faithful as F
from armap import figures as G
from armap.embed import input_strings


def test_backend_is_headless():
    assert matplotlib.get_backend().lower() == "agg"


def test_render_analysis_writes_all_panels(docs, tmp_path):
    df, X = docs
    res = F.run_analysis(df, X, tmp_path / "cache", n_neighbors=30, ks=range(1, 8),
                         stability_seeds=[], log=None)
    paths = G.render_analysis(res, input_strings(df), tmp_path / "figs", year_max=2026)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    names = {p.name for p in paths}
    for stem in ["fig1a_articles_per_year", "fig2d_umap_clusters", "fig3e_gini",
                 "supfig1_wordclouds"]:
        assert f"{stem}.png" in names and f"{stem}.svg" in names
    assert "table2.csv" in names and "table2.md" in names


def test_classifier_panels(tmp_path):
    rng = np.random.default_rng(0)
    out = F.train_classifier(rng.normal(2, 1, (100, 8)), rng.normal(-2, 1, (100, 8)))
    scores = {"level-0": rng.random(50), "level-1": rng.random(50), "quantum": rng.random(50) / 4}
    p1 = G.fig4b_scores(scores, tmp_path / "fig4b", out["roc"], out["auc"])
    p2 = G.fig4d_filter_scores({"cs.AI": rng.random(80), "AF": rng.random(30)}, tmp_path / "fig4d")
    p3 = G.fig1a_articles_per_year(rng.integers(2016, 2027, 100), ["AF", "arXiv"] * 50,
                                   tmp_path / "fig4e")
    coords = rng.normal(size=(60, 2))
    labels = np.r_[rng.integers(1, 6, 40), -np.ones(20, int)]
    p4 = G.fig4f_filtered_umap(coords, labels, tmp_path / "fig4f", coords[:40], labels[:40])
    assert all(p.exists() for p in p1 + p2 + p3 + p4)


def test_two_lines_breaks_near_middle():
    assert G._two_lines("agent alignment") == "agent\nalignment"
    assert G._two_lines("LLM agent safety and security (new)") == "LLM agent safety\nand security (new)"
    assert G._two_lines("governance") == "governance"


def test_cluster_labels_do_not_overlap():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    texts = [ax.text(5, 5 + 0.05 * i, f"a long cluster label {i}\nsecond line", fontsize=5.5,
                     ha="center", va="center") for i in range(3)]
    G._separate_labels(fig, ax, texts)
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in texts]
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(3) for j in range(i + 1, 3))
    plt.close(fig)
