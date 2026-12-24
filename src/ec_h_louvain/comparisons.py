"""Summaries and tests for the experiment, as laid down in experiments/PLAN.md."""

import numpy as np

RESAMPLES = 10_000
MARGINS = {"ami": 0.02}
DEFAULT_MARGIN = 0.005
# Differences this small are rounding errors, not results.
TOLERANCE = 1e-9


def mean_interval(values, rng):
    """The mean and its 95% bootstrap interval."""
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (RESAMPLES, len(values))).mean(axis=1)
    return (values.mean(), *np.percentile(means, [2.5, 97.5]))


def compare(a, b, rng, *, paired):
    """The difference of the means of a and b, its 95% interval, and a p-value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    difference = a.mean() - b.mean()
    if paired:
        pairs = a - b
        signs = rng.choice([-1, 1], (RESAMPLES, len(pairs)))
        permuted = (signs * pairs).mean(axis=1)
        resampled = rng.choice(pairs, (RESAMPLES, len(pairs))).mean(axis=1)
    else:
        both = np.tile(np.concatenate([a, b]), (RESAMPLES, 1))
        both = rng.permuted(both, axis=1)
        permuted = both[:, : len(a)].mean(axis=1) - both[:, len(a) :].mean(axis=1)
        resampled = rng.choice(a, (RESAMPLES, len(a))).mean(axis=1) - rng.choice(
            b, (RESAMPLES, len(b))
        ).mean(axis=1)
    extreme = np.count_nonzero(np.abs(permuted) >= abs(difference) - TOLERANCE)
    # Counting the observed order as one permutation keeps p above 0.
    p = (extreme + 1) / (RESAMPLES + 1)
    return (difference, *np.percentile(resampled, [2.5, 97.5]), p)


def holm(p_values):
    """Holm's correction, in the order of the input."""
    corrected, highest = [0.0] * len(p_values), 0.0
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[i]))
        corrected[i] = highest
    return corrected


def verdict(metric, difference, low, high, corrected_p):
    margin = MARGINS.get(metric, DEFAULT_MARGIN)
    if -margin < low and high < margin:
        return "no meaningful difference"
    if corrected_p < 0.05:
        return "higher" if difference > 0 else "lower"
    return "unclear"
