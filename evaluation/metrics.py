"""Measures that need no model."""

from collections.abc import Collection, Sequence
from decimal import Decimal
from math import ceil, comb, sqrt


def hit_at_k(retrieved: Sequence[str], expected: Collection[str], k: int) -> bool:
    return any(source in expected for source in retrieved[:k])


def reciprocal_rank(retrieved: Sequence[str], expected: Collection[str]) -> float:
    return next((1 / rank for rank, source in enumerate(retrieved, 1) if source in expected), 0.0)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Behaves well for small n and rates near 0 or 1."""
    if n <= 0:
        raise ValueError("a rate needs at least one question")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(before: Sequence[bool], after: Sequence[bool]) -> float:
    """Two-sided p-value for paired pass/fail results on the same questions."""
    gained = sum(a and not b for b, a in zip(before, after, strict=True))
    lost = sum(b and not a for b, a in zip(before, after, strict=True))
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: Sequence[float], percent: float) -> float:
    """The nearest-rank percentile: always a value that was really measured."""
    if not values:
        raise ValueError("percentile needs at least one value")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    ordered = sorted(values)
    # Decimal avoids float rounding bugs such as ceil(7 / 100 * 100) == 8.
    rank = ceil(Decimal(str(percent)) * len(ordered) / 100)
    return ordered[max(0, rank - 1)]


def cohens_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Agreement between two graders beyond what chance alone would give."""
    if not first or not second:
        raise ValueError("cohens_kappa needs at least one pair")
    if len(first) != len(second):
        raise ValueError("cohens_kappa sequences must have the same length")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    labels = set(first) | set(second)
    chance = sum(first.count(label) * second.count(label) for label in labels) / (n * n)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
