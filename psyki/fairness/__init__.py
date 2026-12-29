"""Group fairness metrics for binary predictions or positive-class probabilities."""

from pathlib import Path

import numpy as np

PATH = Path(__file__).parents[0]
EPSILON: float = 1e-2
DELTA: float = 1e-2


class Strategy:
    """Weight observed groups equally, by frequency, or by its complement."""

    EQUAL = 0
    FREQUENCY = 1
    INVERSE_FREQUENCY = 2


def single_conditional_probability(
    predicted: np.ndarray, protected: np.ndarray, value: int
) -> float:
    """Mean prediction for a group, or zero when absent."""
    selected = np.asarray(predicted)[np.asarray(protected) == value]
    return float(selected.mean()) if selected.size else 0.0


def single_conditional_probability_in_range(
    predicted: np.ndarray,
    protected: np.ndarray,
    min_value: float,
    max_value: float,
    negate: bool = False,
) -> float:
    """Mean prediction in [min_value, max_value), or its complement."""
    p = np.asarray(protected)
    mask = (p >= min_value) & (p < max_value)
    selected = np.asarray(predicted)[~mask if negate else mask]
    return float(selected.mean()) if selected.size else 0.0


def _groups(p, continuous, delta, strategy):
    """Map each observation to a dense index and normalise the group weights."""
    p = np.asarray(p).reshape(-1)
    if not p.size:
        raise ValueError("A fairness metric needs at least one observation")
    if continuous:
        if not 0 < delta <= 1:
            raise ValueError("delta must be in (0, 1]")
        p = p.astype(float)
        # Keep the observed maximum in the last bin, including a partial bin.
        if np.ptp(p):
            bins = np.floor((p - p.min()) / np.ptp(p) / delta)
            p = np.minimum(bins, np.ceil(1 / delta) - 1)
        strategy = Strategy.FREQUENCY
    _, groups, counts = np.unique(p, return_inverse=True, return_counts=True)
    if strategy == Strategy.FREQUENCY:
        weights = counts
    elif strategy == Strategy.INVERSE_FREQUENCY:
        weights = p.size - counts
    elif strategy == Strategy.EQUAL:
        weights = np.ones_like(counts)
    else:
        raise ValueError(f"Unknown weighting strategy {strategy}")
    if len(counts) == 1:
        weights = np.ones_like(counts)
    return groups, counts, weights / weights.sum()


def demographic_parity(
    p: np.ndarray,
    y: np.ndarray,
    continuous: bool = False,
    delta: float = DELTA,
    strategy: int = Strategy.EQUAL,
) -> float:
    """Weighted absolute difference of each group's positive rate from the mean.

    Continuous attributes use frequency-weighted bins spanning the observed
    range. A smaller value indicates less disparity.
    """
    groups, counts, weights = _groups(p, continuous, delta, strategy)
    y = np.asarray(y, dtype=float).reshape(-1)
    rates = np.bincount(groups, weights=y) / counts
    return float(weights @ np.abs(rates - y.mean()))


def disparate_impact(
    p: np.ndarray,
    y: np.ndarray,
    continuous: bool = False,
    delta: float = DELTA,
    strategy: int = Strategy.EQUAL,
) -> float:
    """Weighted symmetric ratio of group and complement positive rates.

    A score of one denotes parity. A single group or two zero rates contribute
    no disparity. TensorFlow training uses the complementary penalty.
    """
    groups, counts, weights = _groups(p, continuous, delta, strategy)
    totals = np.bincount(groups, weights=np.asarray(y).reshape(-1))
    if len(counts) == 1:
        return 1.0
    rates = totals / counts
    others = (totals.sum() - totals) / (len(groups) - counts)
    high = np.maximum(rates, others)
    ratios = np.divide(
        np.minimum(rates, others), high, out=np.ones_like(high), where=high > 0
    )
    return float(weights @ ratios)


def equalized_odds(
    p: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    continuous: bool = False,
    strategy: int = Strategy.EQUAL,
    delta: float = DELTA,
) -> float:
    """Sum the group-weighted deviations conditional on each binary label.

    Following FaUCI Algorithm 3, each label uses the same marginal group
    weights. Absent group-label combinations contribute zero.
    """
    groups, counts, weights = _groups(p, continuous, delta, strategy)
    labels = np.asarray(y_true).reshape(-1)
    scores = np.asarray(y_pred, dtype=float).reshape(-1)
    if not (labels.size == scores.size == groups.size):
        raise ValueError("Protected attributes, labels and scores must align")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Equalized odds requires binary labels")
    differences = np.zeros(len(counts))
    for label in (0, 1):
        mask = labels == label
        if not mask.any():
            continue
        n = np.bincount(groups[mask], minlength=len(counts))
        total = np.bincount(groups[mask], weights=scores[mask], minlength=len(counts))
        present = n > 0
        differences[present] += np.abs(
            total[present] / n[present] - scores[mask].mean()
        )
    return float(weights @ differences)
