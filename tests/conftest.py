"""Synthetic canonical-schema data shared by the tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from armap.faithful import PAPER_TABLE2

FULL_NAMES = {
    "s levine": "Sergey Levine", "p abbeel": "Pieter Abbeel", "a dragan": "Anca Dragan",
    "s russell": "Stuart Russell", "s armstrong": "Stuart Armstrong",
    "s garrabrant": "Scott Garrabrant", "a demski": "Abram Demski", "j wentworth": "John Wentworth",
    "diffractor": "Diffractor", "j steinhardt": "Jacob Steinhardt", "d hendrycks": "Dan Hendrycks",
    "e hubinger": "Evan Hubinger", "p christiano": "Paul Christiano", "p kohli": "Pushmeet Kohli",
    "d kokotajlo": "Daniel Kokotajlo", "a dafoe": "Allan Dafoe", "g worley": "Gordon Worley III",
    "j clark": "Jack Clark", "s byrnes": "Steven Byrnes", "r ngo": "Richard Ngo",
    "r shah": "Rohin Shah",
}


def make_docs(n_per: int = 40, dim: int = 32, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Five well-separated blobs; each blob's authors follow one Table 2 column."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 10, size=(5, dim))
    rows, X = [], []
    for c, spec in enumerate(PAPER_TABLE2):
        names = [FULL_NAMES[k] for k in spec["authors"]]
        weights = np.array(list(spec["authors"].values()), float)
        weights /= weights.sum()
        for i in range(n_per):
            first = names[rng.choice(len(names), p=weights)]
            is_arxiv = rng.random() < (0.8 if c in (0, 2) else 0.2)
            authors = [first] + ([f"Coauthor {c}-{j}" for j in range(rng.integers(0, 4))]
                                 if is_arxiv else [])
            year = int(rng.integers(2015, 2023))
            rows.append({
                "doc_id": f"{'arxiv' if is_arxiv else 'af'}:{c}-{i}",
                "source": "arxiv" if is_arxiv else "alignmentforum",
                "corpus": "v1_2022",
                "title": f"Paper {c}-{i} on {spec['label']}",
                "abstract": f"An abstract about {spec['label']} number {i}." if is_arxiv else None,
                "text": None if is_arxiv else
                f"Intro paragraph about {spec['label']} {i}.\n\nSecond paragraph with more words here.",
                "authors": authors,
                "date_published": pd.Timestamp(f"{year}-06-15", tz="UTC"),
                "url": f"https://example.org/{c}/{i}",
                "af": not is_arxiv,
                "in_v1": True,
            })
            X.append(centers[c] + rng.normal(0, 1, dim))
    return pd.DataFrame(rows), np.asarray(X, dtype=np.float32)


@pytest.fixture(scope="session")
def docs():
    return make_docs()
