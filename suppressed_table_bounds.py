"""Bounds for summary statistics when a count table contains suppressed cells."""

from dataclasses import dataclass
from itertools import combinations, islice, pairwise
from math import comb, isfinite
from numbers import Integral, Real

import numpy as np

__all__ = ["BoundsResult", "allocation_bounds", "rate_bounds", "rate_metrics"]

_MAX_CASES = 5_000_000
_BATCH_SIZE = 4096


@dataclass(frozen=True)
class BoundsResult:
    """Number of cases, bounds over defined values, and undefined counts by measure."""

    n_allocations: int
    bounds: dict[str, tuple[float, float] | None]
    undefined: dict[str, int]


def rate_metrics(rates):
    """Return one value per row for Gini, P90/P10, CV, and the quintile ratio.

    Each row contains nonnegative rates for at least two regions, with at least
    one positive rate. The regional rates have equal weight. A positive
    numerator divided by zero yields infinity. A zero divided by zero yields NaN.
    """
    rates = np.atleast_2d(np.asarray(rates, dtype=float))
    if rates.ndim != 2 or rates.shape[1] < 2:
        raise ValueError("Each row must contain rates for at least two regions.")
    if not np.all(np.isfinite(rates) & (rates >= 0)):
        raise ValueError("Rates must be finite and nonnegative.")
    row_max = rates.max(axis=1, keepdims=True)
    if np.any(row_max == 0):
        raise ValueError("Each row must contain at least one positive rate.")

    ordered = np.sort(rates / row_max, axis=1)
    n = ordered.shape[1]
    fifth = max(1, (n + 2) // 5)
    p90, p10 = np.percentile(ordered, (90, 10), axis=1)
    top = ordered[:, -fifth:].sum(axis=1)
    bottom = ordered[:, :fifth].sum(axis=1)
    rank_weights = 2 * np.arange(1, n + 1) - n - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "gini": (ordered @ rank_weights) / (n * ordered.sum(axis=1)),
            "p90_p10": p90 / p10,
            "cv": ordered.std(axis=1) / ordered.mean(axis=1),
            "s80_s20": top / bottom,
        }


def _is_count(value):
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, Integral):
        return value >= 0
    return (
        isinstance(value, Real)
        and isfinite(value)
        and value >= 0
        and value == int(value)
    )


def _possible_cases(n_cells, remaining):
    if n_cells <= 1:
        yield () if n_cells == 0 else (remaining,)
    elif n_cells == 2:
        yield from ((first, remaining - first) for first in range(1, remaining))
    else:
        for cuts in combinations(range(1, remaining), n_cells - 1):
            yield tuple(right - left for left, right in pairwise((0, *cuts, remaining)))


def allocation_bounds(counts, *, total, suppressed, evaluate):
    """Compute the extremes of statistics over all possible cases.

    Published counts must be nonnegative integers. Use None or NaN in each
    position marked True in the Boolean suppression mask. These positions are
    assumed to contain positive integers. At least one cell must have a
    published count, and the total must cover the same cells.

    ``evaluate`` receives a two-dimensional integer array with one completed
    table per row. It returns a mapping from statistic names to one-dimensional
    arrays, with one value per row. Use NaN for an undefined value and keep the
    same statistic names across batches. If all values for a statistic are
    undefined, its bounds are None. The calculation raises an error when more
    than five million cases are possible.
    """
    counts = np.asarray(counts, dtype=object)
    suppressed = np.asarray(suppressed)
    if counts.ndim != 1 or not counts.size:
        raise ValueError("Counts must be a nonempty one-dimensional array.")
    if suppressed.shape != counts.shape:
        raise ValueError("Counts and suppression must align by cell.")
    if suppressed.dtype.kind != "b":
        raise ValueError("The suppression mask must contain only booleans.")
    if np.all(suppressed):
        raise ValueError("At least one cell must have a published count.")
    if not _is_count(total) or int(total) > np.iinfo(np.int64).max:
        raise ValueError("The published total must be a nonnegative 64-bit integer.")
    if not all(
        v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))
        for v in counts[suppressed]
    ):
        raise ValueError("Suppressed cells must contain None or NaN.")
    observed = counts[~suppressed]
    if not all(_is_count(value) for value in observed):
        raise ValueError("Published counts must be nonnegative integers.")

    remaining = int(total) - sum(int(value) for value in observed)
    n_cells = np.count_nonzero(suppressed)
    if n_cells == 0 and remaining != 0:
        raise ValueError("Published counts do not sum to the published total.")
    if remaining < n_cells:
        raise ValueError(
            "The remaining count cannot give each suppressed cell a positive count."
        )
    n_cases = comb(remaining - 1, n_cells - 1) if n_cells else 1
    if n_cases > _MAX_CASES:
        raise ValueError("More than five million cases are possible.")

    cases = _possible_cases(n_cells, remaining)
    bounds = {}
    undefined = {}
    while batch := list(islice(cases, _BATCH_SIZE)):
        completed = np.empty((len(batch), counts.size), dtype=np.int64)
        completed[:, ~suppressed] = observed
        completed[:, suppressed] = batch
        statistics = evaluate(completed)
        if not statistics or (bounds and statistics.keys() != bounds.keys()):
            raise ValueError(
                "Supply the same nonempty set of statistics for every batch."
            )
        for measure, values in statistics.items():
            values = np.asarray(values, dtype=float)
            if values.shape != (len(batch),):
                raise ValueError(
                    f"Statistic {measure!r} must return one value per case."
                )
            defined = values[~np.isnan(values)]
            undefined[measure] = undefined.get(measure, 0) + len(values) - len(defined)
            previous = bounds.setdefault(measure, None)
            if defined.size:
                low, high = previous if previous is not None else (np.inf, -np.inf)
                bounds[measure] = (
                    min(low, float(defined.min())),
                    max(high, float(defined.max())),
                )
    return BoundsResult(n_cases, bounds, undefined)


def rate_bounds(counts, *, population, total, suppressed):
    """Compute bounds for Gini, P90/P10, CV, and the quintile ratio of rates.

    Divide each completed count by its population denominator before evaluating
    the measures. This requires at least two regional counts, a positive total,
    and a positive finite population per region. See ``allocation_bounds``
    for the suppression assumptions and result fields.
    """
    counts = np.asarray(counts, dtype=object)
    population = np.asarray(population, dtype=float)
    if counts.ndim != 1 or counts.size < 2:
        raise ValueError("Supply one count per region for at least two regions.")
    if population.shape != counts.shape:
        raise ValueError("Counts and population must align by region.")
    if not np.all(np.isfinite(population) & (population > 0)):
        raise ValueError("Population must contain only finite positive values.")
    if not _is_count(total) or total == 0:
        raise ValueError("The published total must be a positive integer.")
    return allocation_bounds(
        counts,
        total=total,
        suppressed=suppressed,
        evaluate=lambda completed: rate_metrics(completed / population),
    )
