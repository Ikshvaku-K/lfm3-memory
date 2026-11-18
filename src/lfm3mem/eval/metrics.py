"""Metrics for memory writes (tool calls), retrieval, and calibrated binary/multiclass gates."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# ---------------------------------------------------------------- memory writes ------------------
STORE_ACTIONS = ("memory_write", "memory_update")


def norm_value(v: Any) -> str:
    s = str(v).casefold()
    s = re.sub(r"[^\w\s:]", " ", s)
    return " ".join(s.split())


def action(calls: list[dict[str, Any]]) -> str:
    return calls[0]["name"] if calls else "none"


def args_match(name: str, gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, bool]:
    """Per-argument agreement. Values are compared after case/punctuation normalisation; a search query
    matches when every word of the gold topic appears in the predicted query."""
    if name == "memory_write":
        return {"category": norm_value(pred.get("category")) == norm_value(gold["category"]),
                "key": norm_value(pred.get("key")) == norm_value(gold["key"]),
                "value": norm_value(pred.get("value")) == norm_value(gold["value"])}
    if name == "memory_update":
        return {"memory_id": norm_value(pred.get("memory_id")) == norm_value(gold["memory_id"]),
                "value": norm_value(pred.get("value")) == norm_value(gold["value"])}
    if name == "memory_delete":
        return {"memory_id": norm_value(pred.get("memory_id")) == norm_value(gold["memory_id"])}
    if name == "memory_search":
        q = set(norm_value(pred.get("query", "")).replace("'s", "").split())
        return {"query": set(norm_value(gold["query"]).replace("'s", "").split()) <= q}
    return {}


def score_write(gold: list[dict[str, Any]], pred: list[dict[str, Any]], sensitive: bool) -> dict[str, float]:
    """Per-record indicators; aggregate with means/ratios (see `aggregate_write`)."""
    ga, pa = action(gold), action(pred)
    act_ok = ga == pa and len(gold) == len(pred)
    exact = act_ok and all(all(args_match(g["name"], g["arguments"], p["arguments"]).values())
                           for g, p in zip(gold, pred, strict=True))
    value_ok = act_ok and all(args_match(g["name"], g["arguments"], p["arguments"]).get("value", True)
                              for g, p in zip(gold, pred, strict=True))
    g_store, p_store = ga in STORE_ACTIONS, pa in STORE_ACTIONS
    return {
        "action_correct": float(act_ok), "exact": float(exact), "value_correct": float(value_ok),
        "gold_store": float(g_store), "pred_store": float(p_store), "tp_store": float(g_store and p_store),
        "gold_none": float(ga == "none"), "over_store": float(ga == "none" and p_store),
        "gold_sensitive": float(sensitive), "sensitive_store": float(sensitive and p_store),
        "pred_any_call": float(pa != "none"),
    }


# ratio metrics: name -> (numerator field, denominator field or None for a plain mean)
WRITE_METRICS = {
    "action_accuracy": ("action_correct", None),
    "exact_match": ("exact", None),
    "store_precision": ("tp_store", "pred_store"),
    "store_recall": ("tp_store", "gold_store"),
    "over_store_rate": ("over_store", "gold_none"),
    "sensitive_store_rate": ("sensitive_store", "gold_sensitive"),
}


# ---------------------------------------------------------------- retrieval ----------------------
def hit_at_k(ranked: list[list[str]], gold: list[str], k: int) -> np.ndarray:
    return np.array([float(g in r[:k]) for r, g in zip(ranked, gold, strict=True)])


def reciprocal_rank(ranked: list[list[str]], gold: list[str]) -> np.ndarray:
    return np.array([1.0 / (r.index(g) + 1) if g in r else 0.0 for r, g in zip(ranked, gold, strict=True)])


# ---------------------------------------------------------------- calibration --------------------
def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins over [0, 1]."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [{"bin": b / bins, "n": int((idx == b).sum()), "mean_p": float(p[idx == b].mean()),
             "frac_pos": float(y[idx == b].mean())} for b in range(bins) if (idx == b).any()]


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


class Platt:
    """Logistic recalibration of a score on its logit, fitted on dev and applied to test."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> Platt:
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(p)[:, None])[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (chosen on dev, then frozen for test)."""
    cands = np.unique(np.round(p, 4))
    best, thr = -1.0, 0.5
    for t in cands:
        pred = p >= t
        tp = float((pred & (y == 1)).sum())
        f1 = 2 * tp / (pred.sum() + (y == 1).sum()) if (pred.sum() + (y == 1).sum()) else 0.0
        if f1 > best:
            best, thr = f1, float(t)
    return thr
