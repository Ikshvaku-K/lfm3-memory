import math

import numpy as np
import pytest

from lfm3mem.data.episodic import build, build_car
from lfm3mem.memory.store import BM25, MemoryStore, rrf, tokenize


def fake_encoder(texts):
    """Deterministic bag-of-letters embedding, L2-normalised (no model download in tests)."""
    out = np.zeros((len(texts), 26), np.float32)
    for i, t in enumerate(texts):
        for ch in t.lower():
            if "a" <= ch <= "z":
                out[i, ord(ch) - 97] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_tokenize_drops_stopwords():
    assert tokenize("What did I order at the Copper Kettle?") == ["order", "copper", "kettle"]


def test_bm25_hand_computed():
    docs = ["coffee coffee shop", "charging station", "coffee station"]
    bm = BM25(docs)
    s = bm.scores("coffee")
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    avg = 7 / 3
    norm0 = 1.5 * (1 - 0.75 + 0.75 * 3 / avg)
    norm2 = 1.5 * (1 - 0.75 + 0.75 * 2 / avg)
    assert s[0] == pytest.approx(idf * 2 * 2.5 / (2 + norm0))
    assert s[1] == 0
    assert s[2] == pytest.approx(idf * 1 * 2.5 / (1 + norm2))


def test_rrf_prefers_consensus():
    assert rrf([[0, 1, 2], [1, 0, 2]])[:2] in ([0, 1], [1, 0])
    assert rrf([[2, 1, 0], [1, 2, 0], [1, 0, 2]])[0] == 1


def test_store_crud_and_dense_search(tmp_path):
    st = MemoryStore(tmp_path / "m.db", encoder=fake_encoder)
    st.write("m1", "preference coffee order: double espresso", "preference", "coffee_order")
    st.write("m2", "routine commute departure: 07:45 on weekdays", "routine", "commute_departure")
    assert st.search("espresso coffee", k=1) == ["m1"]
    assert st.update("m1", "preference coffee order: chai latte")
    assert st.delete("m2") and not st.delete("m2")
    assert [i for i, _ in st.all()] == ["m1"]
    assert st.search("anything", k=5, mode="bm25") == ["m1"]
    assert st.search("chai", k=5, mode="hybrid") == ["m1"]


def test_episodic_queries_unique_and_answerable():
    import random

    mems, qs = build_car("t00", random.Random(5))
    ids = {m.id for m in mems}
    assert len(ids) == len(mems) > 100
    assert len(qs) == 12
    for q in qs:
        assert q.gold in ids and q.car == "t00"


def test_build_is_deterministic():
    a = build("dev")
    b = build("dev")
    assert [q.text for q in a[1]] == [q.text for q in b[1]]
