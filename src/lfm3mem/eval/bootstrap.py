"""Grouped (cluster) percentile bootstrap with paired comparisons.

Records that share a ``dialogue_id`` (a turn and its ASR-partial copy) are resampled together. Every
comparison between two systems uses the *same* resamples for both, so the CI of a difference is paired.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

B_DEFAULT = 2000


def group_index(groups: Sequence[str]) -> tuple[np.ndarray, int]:
    """Map group labels to 0..G-1."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def resample_weights(n_groups: int, b: int = B_DEFAULT, seed: int = 0) -> np.ndarray:
    """(b, G) multinomial counts: how often each group is drawn in each bootstrap replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=b).astype(np.float64)


def ratio_ci(num: np.ndarray, den: np.ndarray, groups: Sequence[str], b: int = B_DEFAULT, seed: int = 0,
             alpha: float = 0.05) -> dict[str, float]:
    """CI for sum(num)/sum(den) (a mean when den == 1, a precision/recall when den is a mask)."""
    inv, g = group_index(groups)
    gn, gd = np.bincount(inv, num, g), np.bincount(inv, den, g)
    point = gn.sum() / gd.sum() if gd.sum() else float("nan")
    w = resample_weights(g, b, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ gn) / (w @ gd)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2]) if len(reps) else (np.nan, np.nan)
    return {"value": float(point), "lo": float(lo), "hi": float(hi), "n": int(gd.sum())}


def paired_ratio_diff(num_a: np.ndarray, num_b: np.ndarray, den_a: np.ndarray, den_b: np.ndarray,
                      groups: Sequence[str], b: int = B_DEFAULT, seed: int = 0, alpha: float = 0.05
                      ) -> dict[str, float]:
    """CI for ratio(B) - ratio(A) on the same resamples."""
    inv, g = group_index(groups)
    na, nb = np.bincount(inv, num_a, g), np.bincount(inv, num_b, g)
    da, db = np.bincount(inv, den_a, g), np.bincount(inv, den_b, g)
    point = nb.sum() / db.sum() - na.sum() / da.sum()
    w = resample_weights(g, b, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ nb) / (w @ db) - (w @ na) / (w @ da)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}


def stat_ci(stat: Callable[[np.ndarray], float], n: int, groups: Sequence[str], b: int = B_DEFAULT,
            seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """CI for a non-decomposable statistic (AUROC, ECE ...) of record indices, resampling groups."""
    inv, g = group_index(groups)
    members = [np.flatnonzero(inv == k) for k in range(g)]
    point = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(b):
        idx = np.concatenate([members[k] for k in rng.integers(0, g, g)])
        v = stat(idx)
        if np.isfinite(v):
            reps.append(v)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"value": float(point), "lo": float(lo), "hi": float(hi), "n": n}


def paired_stat_diff(stat_a: Callable[[np.ndarray], float], stat_b: Callable[[np.ndarray], float], n: int,
                     groups: Sequence[str], b: int = B_DEFAULT, seed: int = 0, alpha: float = 0.05
                     ) -> dict[str, float]:
    inv, g = group_index(groups)
    members = [np.flatnonzero(inv == k) for k in range(g)]
    full = np.arange(n)
    point = stat_b(full) - stat_a(full)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(b):
        idx = np.concatenate([members[k] for k in rng.integers(0, g, g)])
        v = stat_b(idx) - stat_a(idx)
        if np.isfinite(v):
            reps.append(v)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}
