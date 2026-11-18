import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from lfm3mem.eval import bootstrap as bs
from lfm3mem.eval import metrics as M


def test_ratio_ci_plain_mean_and_groups():
    rng = np.random.default_rng(0)
    x = rng.random(400) < 0.3
    groups = [f"g{i // 2}" for i in range(400)]
    r = bs.ratio_ci(x.astype(float), np.ones(400), groups, b=500)
    assert r["value"] == pytest.approx(x.mean())
    assert r["lo"] < r["value"] < r["hi"]


def test_ratio_ci_is_precision():
    pred = np.array([1, 1, 1, 0, 1, 0], float)
    gold = np.array([1, 0, 1, 1, 1, 0], float)
    r = bs.ratio_ci(pred * gold, pred, list("abcdef"), b=200)
    assert r["value"] == pytest.approx(3 / 4)
    assert r["n"] == 4


def test_paired_diff_zero_for_identical():
    x = (np.arange(100) % 3 == 0).astype(float)
    d = bs.paired_ratio_diff(x, x, np.ones(100), np.ones(100), [str(i) for i in range(100)], b=200)
    assert d == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


def test_stat_ci_auc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    r = bs.stat_ci(lambda i: M.safe_auc(y[i], p[i]), 300, [str(i) for i in range(300)], b=200)
    assert r["value"] == pytest.approx(roc_auc_score(y, p))
    assert r["lo"] <= r["value"] <= r["hi"]


def test_brier_and_ece():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.6, 0.4])
    assert M.brier(y, p) == pytest.approx(brier_score_loss(y, p))
    # perfectly calibrated within bins -> ECE 0
    y2 = np.array([0] * 8 + [1] * 2 + [1] * 8 + [0] * 2)
    p2 = np.array([0.2] * 10 + [0.8] * 10)
    assert M.ece(y2, p2) == pytest.approx(0.0)
    assert M.ece(np.array([1, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_platt_improves_miscalibrated_scores():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    p = np.where(y == 1, 0.99, 0.6)  # overconfident on negatives
    cal = M.Platt().fit(p, y)
    assert M.ece(y, cal(p)) < M.ece(y, p)


def test_score_write_cases():
    g = [{"name": "memory_write", "arguments": {"category": "preference", "key": "coffee_order",
                                                "value": "Double espresso"}}]
    p = [{"name": "memory_write", "arguments": {"category": "preference", "key": "coffee_order",
                                                "value": "double espresso."}}]
    s = M.score_write(g, p, sensitive=False)
    assert s["exact"] == 1 and s["tp_store"] == 1
    s = M.score_write([], p, sensitive=True)
    assert s["over_store"] == 1 and s["sensitive_store"] == 1 and s["action_correct"] == 0
    s = M.score_write([], [], sensitive=False)
    assert s["action_correct"] == 1 and s["exact"] == 1 and s["over_store"] == 0
    q = [{"name": "memory_search", "arguments": {"query": "kids' activities"}}]
    assert M.score_write(q, [{"name": "memory_search", "arguments": {"query": "my kids activities"}}],
                         False)["exact"] == 1


def test_hits():
    ranked = [["a", "b", "c"], ["c", "b", "a"], ["x", "y", "z"]]
    gold = ["b", "c", "a"]
    assert M.hit_at_k(ranked, gold, 1).tolist() == [0, 1, 0]
    assert M.hit_at_k(ranked, gold, 2).tolist() == [1, 1, 0]
    assert M.reciprocal_rank(ranked, gold).tolist() == [0.5, 1.0, 0.0]


def test_best_f1_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert M.best_f1_threshold(y, p) == pytest.approx(0.35)
