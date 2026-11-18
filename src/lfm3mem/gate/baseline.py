"""Lightweight gate baseline: a frozen sentence embedding + logistic regression per question.

It sees the same information as d1 (as flat text), is trained on the synthetic train split, and is
recalibrated on dev with Platt scaling, like d1. The learning curve shows how many labelled turns it
needs to reach zero-shot d1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from lfm3mem.data.prompts import gate_text

TASKS = ("surface", "turn_complete", "sensitive", "intent")


def task_rows(records: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    """turn_complete uses complete + partial turns; the other questions use complete turns only."""
    return records if task == "turn_complete" else [r for r in records if r["turn_complete"]]


def task_text(rec: dict[str, Any], task: str) -> str:
    return gate_text(rec) if task == "surface" else rec["utterance_asr"]


def task_label(rec: dict[str, Any], task: str):
    return rec[task] if task == "intent" else int(rec[task])


def fit(x: np.ndarray, y: np.ndarray, c: float = 1.0, seed: int = 0) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=3000, random_state=seed).fit(x, y)


def choose_c(xtr: np.ndarray, ytr: np.ndarray, xdev: np.ndarray, ydev: np.ndarray,
             grid=(0.01, 0.1, 1.0, 10.0, 100.0)) -> float:
    """C with the lowest dev log-loss."""
    from sklearn.metrics import log_loss

    best, best_c = np.inf, 1.0
    for c in grid:
        m = fit(xtr, ytr, c)
        ll = log_loss(ydev, m.predict_proba(xdev), labels=m.classes_)
        if ll < best:
            best, best_c = ll, c
    return best_c
