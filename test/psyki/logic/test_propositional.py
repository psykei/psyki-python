import numpy as np
import pytest
from tensorflow import keras

from psyki.logic import Theory
from psyki.ski import Injector

LABELS = {"cat": 0, "dog": 1, "pet": 2}


def predictor():
    x = keras.Input(shape=(3,))
    return keras.Model(x, keras.layers.Activation("linear")(x))


@pytest.mark.parametrize("first", ["cat -> pet", "cat -> (pet)", "(cat -> pet)"])
def test_hierarchy(first):
    rules = Theory.from_propositional(first + "\ndog -> pet", LABELS)
    model = Injector.max_constraint(predictor()).inject(rules)
    x = np.array([[0.7, 0.3, 0.2], [0.2, 0.4, 0.8]])
    np.testing.assert_allclose(model(x), [[0.7, 0.3, 0.7], [0.2, 0.4, 0.8]])


@pytest.mark.parametrize(
    "formula, mass",
    [
        ("(cat | dog) -> pet\n!(cat & dog)", 0.25 + 0.5 * 0.2),
        ("cat | dog & !pet", 0.5 + 0.25 * 0.8),
        ("cat -> dog -> pet", 1 - 0.25 * 0.8),
        ("!(cat -> dog)", 0.25),
    ],
)
def test_probability(formula, mass):
    model = Injector.semantic_loss(predictor()).inject(
        Theory.from_propositional(formula, LABELS)
    )
    model(np.array([[0.5, 0.5, 0.2]]))
    assert float(model.losses[0]) == pytest.approx(-np.log(mass), abs=1e-6)


@pytest.mark.parametrize(
    "formula", ["", "fox", "cat |", "dog cat", "(cat", "pet()", "!" * 257]
)
def test_invalid_formula(formula):
    with pytest.raises(ValueError):
        Theory.from_propositional(formula, LABELS)
