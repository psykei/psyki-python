import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from psyki.logic import Theory
from psyki.ski import Injector


def theory(rules, labels=None):
    if labels is None:
        labels = {"pet": 2, "dog": 0, "cat": 1}
    return Theory(rules, pd.DataFrame(), labels)


def predictor(width=3, activation="linear"):
    inputs = keras.Input(shape=(width,))
    outputs = keras.layers.Dense(
        width, activation=activation, kernel_initializer="identity", use_bias=False
    )(inputs)
    return keras.Model(inputs, outputs)


class TestOutputConstraints(unittest.TestCase):
    def setUp(self):
        self.model = predictor()
        self.x = np.array([[0.7, 0.4, 0.1], [0.2, 0.5, 0.8]], dtype=np.float32)

    def test_semantic_loss_is_joint_probability(self):
        # Both implications share the same consequent. Repeating one has no effect.
        rules = theory("pet(X) :- cat(X). pet(X) :- dog(X). pet(X) :- cat(X).")
        model = Injector.semantic_loss(self.model, weight=0.5).inject(rules)
        np.testing.assert_array_equal(model(self.x), self.x)
        dog, cat, pet = self.x.T
        mass = pet + (1 - pet) * (1 - dog) * (1 - cat)
        self.assertAlmostEqual(float(model.losses[0]), -0.5 * np.log(mass).mean(), 6)

    def test_semantic_loss_exactly_one(self):
        rules = theory(r"false :- dog(X), cat(X). false :- \+ (dog(X) ; cat(X)).")
        model = Injector.semantic_loss(self.model).inject(rules)
        model(self.x)
        dog, cat, _ = self.x.T
        mass = dog * (1 - cat) + (1 - dog) * cat
        self.assertAlmostEqual(float(model.losses[0]), -np.log(mass).mean(), 6)

    def test_semantic_gradient_and_boundary_probabilities(self):
        rules = theory("pet(X) :- dog(X).")
        model = Injector.semantic_loss(self.model).inject(rules)
        x = tf.Variable([[1.0, 0.2, 0.0], [0.8, 0.1, 0.3]])
        with tf.GradientTape() as tape:
            model(x)
            loss = model.losses[0]
        self.assertTrue(np.isfinite(loss))
        gradients = tape.gradient(loss, x).numpy()
        self.assertTrue(np.all(np.isfinite(gradients)))
        self.assertTrue(np.all(gradients[:, 0] > 0))
        self.assertTrue(np.all(gradients[:, 2] < 0))
        np.testing.assert_array_equal(gradients[:, 1], 0)

    def test_maximum_is_transitive_and_independent_of_clause_order(self):
        labels = {"pet": 2, "dog": 0, "animal": 3, "cat": 1}
        clauses = [
            "animal(X) :- pet(X).",
            "pet(X) :- cat(X).",
            "pet(X) :- dog(X).",
        ]
        x = np.column_stack((self.x, [0.1, 0.9]))
        injector = Injector.max_constraint(predictor(4))
        for order in (clauses, reversed(clauses)):
            model = injector.inject(theory(" ".join(order), labels))
            self.assertEqual(model.output_shape, (None, 4))
            y = model(x)
            np.testing.assert_allclose(y, [[0.7, 0.4, 0.7, 0.7], [0.2, 0.5, 0.8, 0.9]])
            np.testing.assert_array_equal(model(y), y)

    def test_max_constraint_loss_uses_true_descendants_for_positive_labels(self):
        rules = theory("pet(X) :- dog(X). pet(X) :- cat(X).")
        loss = Injector.max_constraint(self.model).loss(rules)
        # A false dog prediction must not count as evidence for a true pet.
        labels = np.array([[0, 1, 1], [0, 0, 0]], dtype=np.float32)
        expected = -np.log([0.3, 0.4, 0.4, 0.8, 0.5, 0.2]).mean()
        self.assertAlmostEqual(float(loss(labels, self.x)), expected, 6)

    def test_training_and_keras_round_trip(self):
        rules = theory("pet(X) :- dog(X).")
        y = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.float32)
        for factory in (Injector.semantic_loss, Injector.max_constraint):
            with self.subTest(factory=factory), tempfile.TemporaryDirectory() as tmp:
                base = predictor(activation="sigmoid")
                path = Path(tmp) / "model.keras"
                injector = factory(base)
                if factory is Injector.max_constraint:
                    base.compile("sgd", loss=injector.loss(rules))
                    self.assertTrue(np.isfinite(base.train_on_batch(self.x, y)))
                    base.save(path)
                    restored = keras.models.load_model(path)
                    self.assertTrue(np.isfinite(restored.train_on_batch(self.x, y)))
                initial = base(self.x).numpy()
                model = injector.inject(rules)
                model.compile("sgd", loss="binary_crossentropy")
                self.assertTrue(np.isfinite(model.train_on_batch(self.x, y)))
                np.testing.assert_array_equal(base(self.x), initial)
                expected = model(self.x)
                model.save(path)
                restored = keras.models.load_model(path)
                np.testing.assert_array_equal(restored(self.x), expected)
                np.testing.assert_allclose(restored.losses, model.losses)

    def test_reject_invalid_knowledge(self):
        semantic = Injector.semantic_loss(self.model)
        maximum = Injector.max_constraint(self.model)
        for injector, rules in [
            (semantic, "dog(X). false :- dog(X)."),
            (semantic, "cat(X) :- X > 0."),
            (semantic, "cat(X) :- mouse(X)."),
            (maximum, "cat(X) :- dog(Y)."),
            (maximum, "cat(X) :- dog(X), pet(X)."),
            (maximum, "dog(X) :- pet(X). pet(X) :- dog(X)."),
        ]:
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                injector.inject(theory(rules))
        with self.assertRaises(ValueError):
            maximum.inject(theory("dog(X) :- cat(X).", {"dog": 0, "cat": 1}))
        with self.assertRaises(ValueError):
            Injector.semantic_loss(self.model, weight=-1)

    def test_limit_applies_only_to_labels_in_the_rules(self):
        labels = {f"label{i}": i for i in range(13)}
        injector = Injector.semantic_loss(predictor(13))
        injector.inject(theory("label12(X) :- label0(X).", labels))
        rules = " ".join(f"{name}(X)." for name in labels)
        with self.assertRaisesRegex(ValueError, "at most 12"):
            injector.inject(theory(rules, labels))
