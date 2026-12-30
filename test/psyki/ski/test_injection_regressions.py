import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from tensorflow import keras

from psyki.fuzzifiers import Fuzzifier
from psyki.logic import Theory
from psyki.qos.utils import EarlyStopping
from psyki.ski import Injector


@pytest.fixture
def theory():
    data = pd.DataFrame({"X": [0.0, 3.0], "label": [0, 1]})
    return Theory(
        "label(X, high) :- X > 2. label(X, low) :- X =< 2.",
        data,
        {"low": 0, "high": 1},
    )


def network():
    keras.utils.set_random_seed(42)
    inputs = keras.Input(shape=(1,))
    x = keras.layers.Dense(4, name="hidden")(inputs)
    return keras.Model(
        inputs, keras.layers.Dense(2, activation="softmax", name="scores")(x)
    )


@pytest.mark.parametrize("index", [0, 1])
def test_kins_transfers_weights_without_aliasing(index, theory):
    original = network()
    injector = Injector.kins(original, injection_layer=index)
    educated = injector.inject(theory)
    for name in ("hidden", "scores"):
        kernel, bias = original.get_layer(name).get_weights()
        new_kernel, new_bias = educated.get_layer(name).get_weights()
        np.testing.assert_array_equal(new_kernel[: len(kernel)], kernel)
        np.testing.assert_array_equal(new_bias, bias)
    copy = educated.copy()
    copy.get_layer("scores").bias.assign([1.0, 2.0])
    for model in (original, educated, injector.inject(theory)):
        np.testing.assert_array_equal(
            model.get_layer("scores").bias.numpy(), [0.0, 0.0]
        )


def test_kill_removes_only_the_constraint_layer(theory):
    original = network()
    model = Injector.kill(original).inject(theory)
    x = tf.constant([[1.0], [3.0]])
    np.testing.assert_array_equal(model.remove_constraints()(x), original(x))
    model.get_layer("scores").bias.assign([1.0, 2.0])
    np.testing.assert_array_equal(
        model.remove_constraints().get_layer("scores").bias, [1.0, 2.0]
    )
    np.testing.assert_array_equal(original.get_layer("scores").bias, [0.0, 0.0])


def test_kill_can_reuse_a_theory_with_bound_and_unbound_assignments():
    rules = Theory(
        r"""
        identity(A, R) :- R is A.
        label(X, Y, equal) :- identity(X, Y).
        label(X, Y, different) :- identity(X, Z), \+ (Y = Z).
        """,
        pd.DataFrame(columns=["X", "Y", "label"]),
        {"equal": 0, "different": 1},
    )
    before = str(rules)
    inputs = keras.Input(shape=(2,))
    outputs = keras.layers.Dense(2, activation="softmax", kernel_initializer="zeros")(
        inputs
    )
    injector = Injector.kill(keras.Model(inputs, outputs))
    x = tf.constant([[0.0, 0.0], [0.0, 1.0]])
    first = injector.inject(rules)(x)
    second = injector.inject(rules)(x)
    np.testing.assert_array_equal(first, second)
    # From a uniform softmax only the conflicting class gets a penalty.
    np.testing.assert_array_equal(tf.argmin(second, axis=1), [0, 1])
    assert str(rules) == before


def test_strict_greater_than_has_opposite_direction_to_less_than(theory):
    functions = Fuzzifier.get("lukasiewicz")(
        [theory.class_mapping, theory.feature_mapping]
    ).visit(theory.formulae)
    x = tf.constant([[1.0], [3.0]])
    np.testing.assert_array_equal(
        functions["high"](x, tf.constant([[0.0, 1.0], [0.0, 1.0]])), [1.0, 0.0]
    )


def test_early_stopping_waits_for_consecutive_epochs():
    callback = EarlyStopping(0.9, patience=2)
    model = network()
    model.stop_training = False
    callback.set_model(model)
    for epoch, accuracy in enumerate([0.95, 0.8, 0.98, 0.96]):
        callback.on_epoch_end(epoch, {"val_accuracy": accuracy})
        assert model.stop_training == (epoch == 3)
