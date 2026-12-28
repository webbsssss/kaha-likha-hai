"""Metrics with 95% bootstrap confidence intervals (questions are resampled with replacement)."""
from __future__ import annotations

import random


def recall_at(ranking: list[str], gold: set[str], k: int) -> float:
    return 1.0 if any(p in gold for p in ranking[:k]) else 0.0


def reciprocal_rank(ranking: list[str], gold: set[str], k: int = 10) -> float:
    for i, p in enumerate(ranking[:k]):
        if p in gold:
            return 1.0 / (i + 1)
    return 0.0


def mean_ci(values: list[float], n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """(mean, low, high) of the 95% percentile bootstrap interval."""
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(values) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def paired_diff_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 7):
    """Mean of a-b over the same questions, with a 95% bootstrap interval."""
    return mean_ci([x - y for x, y in zip(a, b)], n_boot, seed)


def fmt(m: tuple[float, float, float], pct: bool = True) -> str:
    s = 100 if pct else 1
    return f"{m[0] * s:.1f} [{m[1] * s:.1f}, {m[2] * s:.1f}]"
