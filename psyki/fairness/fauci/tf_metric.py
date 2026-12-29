"""Differentiable FaUCI penalties for binary classification, lower is better."""

import tensorflow as tf

from psyki.fairness import DELTA, Strategy


def _scores(values):
    values = tf.reshape(values, [-1])
    return values if values.dtype == tf.float64 else tf.cast(values, tf.float32)


def _masked_mean(predicted, mask):
    selected = tf.boolean_mask(_scores(predicted), tf.reshape(mask, [-1]))
    return tf.math.divide_no_nan(
        tf.reduce_sum(selected), tf.cast(tf.size(selected), selected.dtype)
    )


def single_conditional_probability(
    predicted: tf.Tensor, protected: tf.Tensor, value: int, equal: bool = True
) -> tf.Tensor:
    """Mean prediction for a group or its complement, zero when absent."""
    return _masked_mean(predicted, tf.equal(tf.equal(protected, value), equal))


def _in_range(protected, min_value, max_value):
    protected = tf.reshape(protected, [-1])
    return (protected >= min_value) & (protected < max_value)


def single_conditional_probability_in_range(
    predicted: tf.Tensor,
    protected: tf.Tensor,
    min_value: float,
    max_value: float,
    inside: bool = True,
) -> tf.Tensor:
    """Mean prediction in [min_value, max_value), or its complement."""
    mask = _in_range(protected, min_value, max_value)
    return _masked_mean(predicted, tf.equal(mask, inside))


def double_conditional_probability(
    predicted: tf.Tensor,
    protected: tf.Tensor,
    ground_truth: tf.Tensor,
    first_value: int,
    second_value: int,
) -> tf.Tensor:
    """Mean prediction for a given group and ground truth."""
    group = tf.equal(tf.reshape(protected, [-1]), first_value)
    label = tf.equal(tf.reshape(ground_truth, [-1]), second_value)
    return _masked_mean(predicted, group & label)


def double_conditional_probability_in_range(
    predicted: tf.Tensor,
    protected: tf.Tensor,
    ground_truth: tf.Tensor,
    min_value: float,
    max_value: float,
    second_value: int,
    inside: bool = True,
) -> tf.Tensor:
    """Mean prediction for a given interval and label, or their complement."""
    group = _in_range(protected, min_value, max_value)
    label = tf.equal(tf.reshape(ground_truth, [-1]), second_value)
    return _masked_mean(predicted, tf.equal(group & label, inside))


def _bins(protected, delta):
    """Build disjoint bins, including the maximum in the last one."""
    if not 0 < delta <= 1:
        raise ValueError("delta must be in (0, 1]")
    p = tf.cast(protected, tf.float64)
    shifted = p - tf.reduce_min(p)
    unit = tf.math.divide_no_nan(shifted, tf.reduce_max(shifted))
    return tf.minimum(
        tf.floor(unit / delta), tf.math.ceil(1 / tf.constant(delta, tf.float64)) - 1
    )


def _groups(protected, strategy, dtype):
    values, group = tf.unique(tf.reshape(protected, [-1]))
    tf.debugging.assert_positive(tf.size(values), "Expected at least one group")
    counts = tf.math.unsorted_segment_sum(
        tf.ones_like(group, dtype=dtype), group, tf.size(values)
    )
    if strategy == Strategy.EQUAL:
        weights = tf.ones_like(counts)
    elif strategy == Strategy.FREQUENCY:
        weights = counts
    elif strategy == Strategy.INVERSE_FREQUENCY:
        weights = tf.reduce_sum(counts) - counts
    else:
        raise ValueError(f"Unknown weighting strategy {strategy}")
    return group, counts, tf.math.divide_no_nan(weights, tf.reduce_sum(weights))


def discrete_demographic_parity(
    protected: tf.Tensor, y_pred: tf.Tensor, weights_strategy: int = Strategy.EQUAL
) -> tf.Tensor:
    """Weighted absolute difference of group and overall positive rates."""
    scores = _scores(y_pred)
    group, counts, weights = _groups(protected, weights_strategy, scores.dtype)
    totals = tf.math.unsorted_segment_sum(scores, group, tf.size(counts))
    mean = tf.reduce_sum(totals) / tf.reduce_sum(counts)
    return tf.reduce_sum(weights * tf.abs(totals / counts - mean))


def continuous_demographic_parity(
    protected: tf.Tensor, y_pred: tf.Tensor, delta: float = DELTA
) -> tf.Tensor:
    """Frequency-weighted demographic parity on nonempty intervals."""
    return discrete_demographic_parity(
        _bins(protected, delta), y_pred, Strategy.FREQUENCY
    )


def discrete_disparate_impact(
    protected: tf.Tensor, y_pred: tf.Tensor, weights_strategy: int = Strategy.EQUAL
) -> tf.Tensor:
    """One minus the symmetric impact ratio, with zero cost for tied rates."""
    scores = _scores(y_pred)
    group, counts, weights = _groups(protected, weights_strategy, scores.dtype)
    totals = tf.math.unsorted_segment_sum(scores, group, tf.size(counts))
    rest = tf.reduce_sum(counts) - counts
    rates = totals / counts
    others = tf.math.divide_no_nan(tf.reduce_sum(totals) - totals, rest)
    # |a - b| / max(a, b) avoids reciprocal ratios and gives zero at a = b = 0.
    costs = tf.math.divide_no_nan(tf.abs(rates - others), tf.maximum(rates, others))
    return tf.reduce_sum(weights * tf.where(rest > 0, costs, 0.0))


def continuous_disparate_impact(
    protected: tf.Tensor, y_pred: tf.Tensor, delta: float = DELTA
) -> tf.Tensor:
    """Frequency-weighted impact penalty on nonempty intervals."""
    return discrete_disparate_impact(
        _bins(protected, delta), y_pred, Strategy.FREQUENCY
    )


def discrete_equalized_odds(
    protected: tf.Tensor,
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    weights_strategy: int = Strategy.EQUAL,
) -> tf.Tensor:
    """Sum conditional deviations with marginal group weights (Algorithm 3)."""
    scores = _scores(y_pred)
    labels = tf.cast(tf.reshape(y_true, [-1]), scores.dtype)
    tf.debugging.assert_equal(tf.shape(labels), tf.shape(scores))
    tf.debugging.assert_equal(
        tf.reduce_all((labels == 0) | (labels == 1)),
        True,
        message="Equalized odds requires binary labels",
    )
    group, counts, weights = _groups(protected, weights_strategy, scores.dtype)
    masks = tf.stack([1 - labels, labels], axis=1)
    sizes = tf.math.unsorted_segment_sum(masks, group, tf.size(counts))
    totals = tf.math.unsorted_segment_sum(
        masks * scores[:, None], group, tf.size(counts)
    )
    rates = tf.math.divide_no_nan(totals, sizes)
    means = tf.math.divide_no_nan(
        tf.reduce_sum(totals, axis=0), tf.reduce_sum(sizes, axis=0)
    )
    deviations = tf.where(sizes > 0, tf.abs(rates - means), 0.0)
    return tf.reduce_sum(weights * tf.reduce_sum(deviations, axis=1))


def continuous_equalized_odds(
    protected: tf.Tensor, y_true: tf.Tensor, y_pred: tf.Tensor, delta: float = DELTA
) -> tf.Tensor:
    """Frequency-weighted equalized odds on nonempty intervals."""
    return discrete_equalized_odds(
        _bins(protected, delta), y_true, y_pred, Strategy.FREQUENCY
    )
