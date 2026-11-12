"""Small, dependency-free statistics for benchmark results.

Why bother with statistics on 100 questions? Because 100 is small. If one
strategy scores 72% and another 68%, that 4-point gap may well be noise.

- wilson_interval: a 95% confidence interval for an accuracy. Better than the
  textbook "p ± 1.96·sqrt(p(1-p)/n)" interval, which misbehaves near 0% or
  100% and for small n (it can even go below 0 or above 1).
- mcnemar_exact: are two strategies really different on the SAME questions?
  It ignores questions both got right or both got wrong and asks: of the
  questions where they disagree, is the split (b vs c) more lopsided than a
  fair coin would plausibly produce? Exact binomial version, fine for small
  counts.
"""

from __future__ import annotations

import math


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% (z=1.96) Wilson score interval for a proportion correct/total."""
    if total == 0:
        return (0.0, 1.0)
    p = correct / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value.

    only_a: questions A got right and B got wrong; only_b: the reverse.
    Under "no real difference", each disagreement is a fair coin flip, so
    min(only_a, only_b) follows Binomial(n, 0.5) with n = only_a + only_b.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (q in 0..100), like numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
