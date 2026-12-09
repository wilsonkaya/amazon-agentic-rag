"""Ranking metrics over judged labels (0 = not relevant, 1 = on topic, 2 = answers)."""
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

ANSWERS = 2


def first_hit_rank(labels: Sequence[int]) -> int:
    """1-based rank of the first answering document, 0 if there is none."""
    for rank, label in enumerate(labels, start=1):
        if label >= ANSWERS:
            return rank
    return 0


def hit_at_k(labels: Sequence[int], k: int) -> float:
    rank = first_hit_rank(labels[:k])
    return 1.0 if rank else 0.0


def reciprocal_rank(labels: Sequence[int], k: int) -> float:
    rank = first_hit_rank(labels[:k])
    return 1.0 / rank if rank else 0.0


def dcg(labels: Sequence[int]) -> float:
    return sum((2**label - 1) / math.log2(rank + 1) for rank, label in enumerate(labels, start=1))


def ndcg_at_k(labels: Sequence[int], pool_labels: Sequence[int], k: int) -> float:
    """nDCG@k, with the ideal ranking built from every judged document in the question's pool."""
    ideal = dcg(sorted(pool_labels, reverse=True)[:k])
    return dcg(labels[:k]) / ideal if ideal else 0.0


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05
) -> Tuple[float, float]:
    """Percentile confidence interval of the mean, resampling questions with replacement."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_resamples, len(arr)))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Need two non-empty label lists of equal length")
    categories = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def kappa_ci(
    a: Sequence[int], b: Sequence[int], n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(a)
    scores = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        try:
            scores.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
        except ZeroDivisionError:
            continue
    scores.sort()
    lo = scores[int(len(scores) * alpha / 2)]
    hi = scores[int(len(scores) * (1 - alpha / 2)) - 1]
    return (lo, hi)


def confusion_matrix(a: Sequence[int], b: Sequence[int], labels: Sequence[int] = (0, 1, 2)) -> List[List[int]]:
    """Rows are `a`, columns are `b`."""
    return [[sum(x == r and y == c for x, y in zip(a, b)) for c in labels] for r in labels]


def summarize(
    rows: List[Dict[str, float]], metrics: Sequence[str], n_resamples: int, seed: int
) -> Dict[str, Dict[str, float]]:
    """Mean and 95% CI of each metric over per-question rows."""
    out = {}
    for m in metrics:
        values = [r[m] for r in rows]
        lo, hi = bootstrap_ci(values, n_resamples, seed)
        out[m] = {"mean": float(np.mean(values)) if values else float("nan"), "ci_low": lo, "ci_high": hi}
    return out


def group_by(rows: List[Dict], key: Callable[[Dict], str]) -> Dict[str, List[Dict]]:
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return groups


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05
) -> Dict[str, float]:
    """Mean of b - a over the same questions, with a percentile interval from resampling questions."""
    if len(a) != len(b):
        raise ValueError("Paired lists must have the same length")
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if len(diff) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(axis=1)
    return {"diff": float(diff.mean()), "ci_low": float(np.quantile(means, alpha / 2)),
            "ci_high": float(np.quantile(means, 1 - alpha / 2))}
