import numpy as np
import pandas as pd

from armap import embed as E


def fake_encoder(calls):
    def encode(texts):
        calls.append(len(texts))
        return np.array([[len(t), sum(map(ord, t)) % 97] + [0.0] * 6 for t in texts], np.float32)

    return encode


def test_input_strings_use_forum_rule():
    df = pd.DataFrame({
        "title": ["A", "B"],
        "abstract": ["abs", None],
        "text": [None, "First paragraph is long enough.\n\nSecond paragraph is long enough."],
    })
    out = E.input_strings(df)
    assert out[0] == "A[SEP]abs"
    assert out[1].startswith("B[SEP]First paragraph")


def test_cache_embeds_only_new_docs(tmp_path):
    calls = []
    cache = E.EmbeddingCache(tmp_path)
    ids, inputs = ["d1", "d2", "d3"], ["x", "yy", "zzz"]
    v1 = E.embed_with_cache(ids, inputs, cache, fake_encoder(calls), checkpoint=2)
    assert calls == [2, 1] and v1.shape == (3, 8)
    reopened = E.EmbeddingCache(tmp_path)
    assert len(reopened) == 3
    v2 = E.embed_with_cache(ids + ["d4"], inputs + ["w"], reopened, fake_encoder(calls))
    assert calls == [2, 1, 1]
    assert np.allclose(v2[:3], v1)


def test_changed_input_reembeds(tmp_path):
    calls = []
    cache = E.EmbeddingCache(tmp_path)
    E.embed_with_cache(["d1"], ["old"], cache, fake_encoder(calls))
    E.embed_with_cache(["d1"], ["new text"], cache, fake_encoder(calls))
    assert calls == [1, 1]


def test_missing_without_encoder_raises(tmp_path):
    cache = E.EmbeddingCache(tmp_path)
    try:
        E.embed_with_cache(["d1"], ["x"], cache, None)
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_cosine_rows():
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert np.allclose(E.cosine_rows(a, a), [1.0, 1.0])


def test_ensure_doc_ids_for_arxiv_metadata():
    import pandas as pd

    from armap.embed import ensure_doc_ids

    meta = pd.DataFrame({"arxiv_id": ["2101.00001v2", "cs/9308101"], "title": ["a", "b"]})
    out = ensure_doc_ids(meta)
    assert out["doc_id"].tolist() == ["arxiv:2101.00001", "arxiv:cs/9308101"]
    assert (out["source"] == "arxiv").all()
    canon = pd.DataFrame({"doc_id": ["af:x"], "title": ["t"]})
    assert ensure_doc_ids(canon) is canon
