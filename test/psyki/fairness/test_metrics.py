import numpy as np
import pytest
import tensorflow as tf

from psyki.fairness import (
    Strategy,
    demographic_parity,
    disparate_impact,
    equalized_odds,
)
from psyki.fairness.fauci import tf_metric


@pytest.mark.parametrize(
    "strategy, weights",
    [
        (Strategy.EQUAL, [1 / 3, 1 / 3, 1 / 3]),
        (Strategy.FREQUENCY, [1 / 4, 1 / 2, 1 / 4]),
        (Strategy.INVERSE_FREQUENCY, [3 / 8, 1 / 4, 3 / 8]),
    ],
)
def test_group_weights_and_zero_rate(strategy, weights):
    groups = [0, 0, 1, 1, 1, 1, 2, 2]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    scores = np.array([0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1])[:, None]
    # Group rates are 0, 1/2 and 1 for both labels. Complement rates are
    # 2/3, 1/2 and 1/3 respectively.
    dp = np.dot(weights, [0.5, 0, 0.5])
    di = np.dot(weights, [0, 1, 1 / 3])
    eo = 2 * dp
    assert demographic_parity(groups, scores, strategy=strategy) == pytest.approx(dp)
    assert disparate_impact(groups, scores, strategy=strategy) == pytest.approx(di)
    assert equalized_odds(groups, labels, scores, strategy=strategy) == pytest.approx(
        eo
    )
    assert float(
        tf_metric.discrete_demographic_parity(groups, scores, strategy)
    ) == pytest.approx(dp)
    assert float(
        tf_metric.discrete_disparate_impact(groups, scores, strategy)
    ) == pytest.approx(1 - di)
    assert float(
        tf_metric.discrete_equalized_odds(groups, labels, scores, strategy)
    ) == pytest.approx(eo)


@pytest.mark.parametrize("delta", [0.5, 0.3, 0.01])
def test_endpoints_and_absent_label_intersections(delta):
    p = [-10, -10, -10, 10]
    labels = [0, 0, 1, 0]
    scores = [0.0, 0.0, 1.0, 1.0]
    # First bin has rate 1/3 and second bin 1. For label zero the deviations
    # are 1/3 and 2/3. Label one occurs only in the first bin.
    dp = 0.75 * (0.5 - 1 / 3) + 0.25 * 0.5
    di = 1 / 3
    eo = 0.75 * (1 / 3) + 0.25 * (2 / 3)
    assert demographic_parity(p, scores, True, delta) == pytest.approx(dp)
    assert disparate_impact(p, scores, True, delta) == pytest.approx(di)
    assert equalized_odds(p, labels, scores, True, delta=delta) == pytest.approx(eo)
    assert float(
        tf_metric.continuous_demographic_parity(p, scores, delta)
    ) == pytest.approx(dp)
    assert float(
        tf_metric.continuous_disparate_impact(p, scores, delta)
    ) == pytest.approx(1 - di)
    assert float(
        tf_metric.continuous_equalized_odds(p, labels, scores, delta)
    ) == pytest.approx(eo)


@pytest.mark.parametrize("p", [[5, 5, 5], [0, 1, 1]])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_single_class_and_tied_rates_are_neutral_with_finite_gradients(p, value):
    y = tf.Variable([[value]] * 3)
    labels = tf.constant([1, 1, 1])
    with tf.GradientTape() as tape:
        cost = (
            tf_metric.continuous_demographic_parity(p, y)
            + tf_metric.continuous_disparate_impact(p, y)
            + tf_metric.continuous_equalized_odds(p, labels, y)
        )
    assert float(cost) == 0
    np.testing.assert_array_equal(tape.gradient(cost, y).numpy(), np.zeros((3, 1)))
    assert demographic_parity(p, y, continuous=True) == 0
    assert disparate_impact(p, y, continuous=True) == 1
    assert equalized_odds(p, labels, y, continuous=True) == 0


@pytest.mark.parametrize("delta", [0, -0.5, 2])
def test_reject_invalid_bin_width(delta):
    with pytest.raises(ValueError):
        demographic_parity([1], [1], True, delta)
    with pytest.raises(ValueError):
        tf_metric.continuous_demographic_parity([1], [1], delta)
