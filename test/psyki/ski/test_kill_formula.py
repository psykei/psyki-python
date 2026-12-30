import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from tensorflow import keras

from psyki.logic import Theory
from psyki.ski import Injector


@pytest.fixture
def theory():
    # Rule order, mapping insertion order and network output order all differ.
    return Theory(
        """
        label(X, large) :- X = 2.
        label(X, even) :- X = 0.
        label(X, odd) :- X = 1.
        label(X, even) :- X = 2.
        """,
        pd.DataFrame(columns=["X", "label"]),
        {"odd": 1, "large": 2, "even": 0},
    )


def predictor(probabilities=(0.2, 0.7, 0.1)):
    inputs = keras.Input(shape=(1,))
    scores = keras.layers.Dense(
        3,
        activation="softmax",
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(np.log(probabilities)),
        name="scores",
    )(inputs)
    return keras.Model(inputs, scores)


def test_default_penalty_survives_negligible_unrelated_probability(theory):
    base = predictor((0.2, 0.8, 1e-10))
    x = tf.constant([[0.0]])
    model = Injector.kill(base).inject(theory)
    np.testing.assert_allclose(model(x)[0, 1], 1.6, atol=1e-7)
    legacy = Injector.kill(base, formula="legacy").inject(theory)
    np.testing.assert_allclose(legacy(x)[0, 1], base(x)[0, 1], atol=1e-7)


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("additive", [[0.2, 1.4, 0.2], [0.2, 1.4, 0.1], [0.2, 1.15, 0.2]]),
        ("legacy", [[0.2, 0.77, 0.12], [0.2, 0.77, 0.1], [0.2, 0.7, 0.12]]),
    ],
)
def test_overlapping_clauses_and_fractional_cost_survive_copy(
    theory, formula, expected
):
    base = predictor()
    model = Injector.kill(base, "lukasiewicz", formula=formula).inject(theory)
    # At 2 both even and large hold. At 0.25 the odd body costs 0.75.
    x = tf.constant([[0.0], [2.0], [0.25]])
    for candidate in (model, model.copy()):
        np.testing.assert_allclose(candidate(x), expected, atol=1e-7)
        np.testing.assert_array_equal(candidate.remove_constraints()(x), base(x))


@pytest.mark.parametrize("formula", ["additive", "legacy"])
def test_sparse_crossentropy_gradient(theory, formula):
    p = np.array([0.5, 0.4, 0.1])
    model = Injector.kill(predictor(p), formula=formula).inject(theory)
    with tf.GradientTape() as tape:
        scores = model(tf.constant([[0.0]]))
        loss = keras.losses.sparse_categorical_crossentropy(tf.constant([0]), scores)
    gradient = tape.gradient(loss, model.get_layer("scores").bias)
    target = np.array([1.0, 0.0, 0.0])
    if formula == "additive":
        # Both incorrect scores double and all scores remain below one.
        expected = np.array([0.5, 0.8, 0.2]) / 1.5 - target
    else:
        # The two incorrect scores each gain p[1]*p[2], adding log(1+extra) to CE.
        extra = 2 * p[1] * p[2]
        expected = p - target + extra / (1 + extra) * ([0, 1, 1] - 2 * p)
    np.testing.assert_allclose(gradient, expected, atol=1e-7)


def test_rejects_unknown_formula():
    with pytest.raises(ValueError, match="formula"):
        Injector.kill(predictor(), formula="unknown")
