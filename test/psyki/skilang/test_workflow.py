from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from tensorflow import keras

from psyki import skilang

EXAMPLES = Path(__file__).parent
ADULT = (EXAMPLES / "adult.yml").read_text(encoding="utf-8")
ROWS = pd.DataFrame(
    {
        "age": [20, 45, 50, 25],
        "race": ["White", "Black", "Black", "White"],
        "income": ["<=50K", ">50K", ">50K", "<=50K"],
    }
)


class TestSKILang(unittest.TestCase):
    def test_exact_category_codes(self):
        codes = "[White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black]"
        text = ADULT.replace(codes, "{White: 16777216, Black: 16777217}")
        with self.assertRaisesRegex(ValueError, "float32"):
            skilang.loads(text)
        workflow = skilang.loads(text.replace("16777217", "16777218"))
        np.testing.assert_array_equal(
            workflow.transform(ROWS)[:, 1], [16777216, 16777218, 16777218, 16777216]
        )

    def test_mixed_precision_preserves_protected_groups(self):
        policy = keras.mixed_precision.global_policy()
        self.addCleanup(keras.mixed_precision.set_global_policy, policy)
        keras.mixed_precision.set_global_policy("mixed_float16")
        original = skilang.load(EXAMPLES / "adult.yml")
        self.assertTrue(np.isfinite(original.evaluate(ROWS)))
        self.assertTrue(np.isfinite(original.fit(ROWS).history["loss"]).all())
        # These codes collide in float16. Scores come entirely from age.
        text = ADULT.replace(
            "[White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black]",
            "{White: 2048, Black: 2049}",
        ).replace("        - {type: dense, size: 128, activation: relu}\n", "")
        workflow = skilang.loads(text)
        workflow.model.set_weights(
            [np.array([[2 * np.log(4)], [0.0]]), np.array([-np.log(4)])]
        )
        loss = workflow.evaluate(ROWS.assign(age=[0, 1, 1, 0]))
        self.assertAlmostEqual(loss, (-np.log(0.8) + 0.5) / 2, places=3)

    def test_literal_target_classes(self):
        text = ADULT.split("  - global:")[0].replace(
            "        - {type: dense, size: 128, activation: relu}\n", ""
        )
        for literal in ("'>50K'", "1"):
            with self.subTest(literal=literal):
                spec = text.replace("adult.income", literal)
                data = ROWS
                if literal == "1":
                    spec = spec.replace("['<=50K', '>50K']", "[0, 1]")
                    data = ROWS.assign(income=[0, 1, 1, 0])
                workflow = skilang.loads(spec)
                workflow.model.set_weights([np.zeros((2, 1)), np.array([np.log(4)])])
                self.assertAlmostEqual(workflow.evaluate(data), -np.log(0.8), places=6)

    def test_listing_2_determinism_and_portable_predictor(self):
        first = skilang.load(EXAMPLES / "adult.yml")
        second = skilang.loads(ADULT)
        self.assertEqual(first.optimization.batch_size, 256)
        self.assertEqual(first.model.output_shape, (None, 1))
        np.testing.assert_array_equal(first.transform(ROWS)[:, 1], [0, 4, 4, 0])
        before = first.model.get_weights()
        for workflow in (first, second):
            self.assertTrue(np.isfinite(workflow.fit(ROWS).history["loss"]).all())
        self.assertTrue(
            any(
                not np.array_equal(a, b)
                for a, b in zip(first.model.get_weights(), before)
            )
        )
        x = ROWS.drop(columns=["income"])
        scores = first.predict(x)
        np.testing.assert_array_equal(second.predict(x), scores)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "income.keras"
            first.model.save(path)
            restored = keras.models.load_model(path)
            np.testing.assert_allclose(restored(first.transform(x)), scores, atol=1e-6)

    def test_threshold_uses_only_excess_disparity(self):
        text = ADULT.replace(
            "        - {type: dense, size: 128, activation: relu}\n", ""
        )
        # Group probabilities are .2 for White, .8 for Black.
        for threshold, penalty in ((0.1, 0.5), (0.7, 0.0)):
            workflow = skilang.loads(text.replace("<=0.1", f"<={threshold}"))
            workflow.model.set_weights(
                [np.array([[0.0], [np.log(4) / 2]]), np.array([-np.log(4)])]
            )
            expected = (-np.log(0.8) + penalty) / 2
            self.assertAlmostEqual(workflow.evaluate(ROWS), expected, places=6)

    def test_listing_1_all_ordered_pairs(self):
        workflow = skilang.load(EXAMPLES / "mnist.yml")
        data = {"image": np.zeros((2, 28, 28)), "value": [0, 1]}
        # Uniform scores give masses .01, .02, .02, .03 for sums 0,1,1,2.
        masses = np.array([0.01, 0.02, 0.02, 0.03])
        expected = -np.log(masses + keras.backend.epsilon() * (1 - masses)).mean()
        self.assertAlmostEqual(workflow.evaluate(data), expected, places=5)
        self.assertTrue(np.isfinite(workflow.fit(data).history["loss"]).all())
        self.assertEqual(workflow.predict(data).shape, (2, 10))

    def test_listing_3_guarded_weighted_constraints(self):
        workflow = skilang.load(EXAMPLES / "poker.yml")
        data = pd.DataFrame(
            [
                [1, 2, 3, 4, 5, "nothing"],
                [2, 2, 3, 4, 5, "one_pair"],
                [1, 1, 2, 2, 5, "two_pairs"],
            ],
            columns=["rank1", "rank2", "rank3", "rank4", "rank5", "Class"],
        )
        # Ground truth applies three times, Pair twice and TwoPairs once.
        workflow.model.set_weights([np.zeros((5, 3)), np.zeros(3)])
        expected = (3 + 2 + 9) * np.log(3) / (3 * 11)
        self.assertAlmostEqual(workflow.evaluate(data), expected, places=6)
        self.assertTrue(np.isfinite(workflow.fit(data).history["loss"]).all())

    def test_reject_unsupported_data_and_formulas(self):
        for text in (
            "!!python/object/apply:print [invalid]",
            ADULT.replace("age, type: int", "age, type: int, type: float"),
            ADULT.replace(
                "instances:", "train: {file: /tmp/untrusted}\n    instances:"
            ),
            ADULT.replace("batch_size: 256", "batch_size: -1"),
            ADULT.replace("batch_size: 256", "learning_rate: true"),
            ADULT.replace("adult.income", "'unknown'"),
            ADULT.replace("adult.income", "1 + 1"),
            ADULT.replace(
                "over50k(adult.features) == adult.income",
                "unknown(adult.features) == adult.income",
            ),
            ADULT.replace("adult.income", "__import__('os').getcwd()"),
            ADULT.replace("adult.race", "adult.other"),
            ADULT.replace("ordinal", "ohe"),
            ADULT.replace("<=0.1", "<=0.1\n    weight: -1"),
            ADULT.replace("<=0.1", "<=0.1\n    goal: maximize"),
            ADULT.replace("relu", "custom_function"),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                skilang.loads(text)
        workflow = skilang.loads(ADULT)
        for data in (
            ROWS.drop(columns=["age"]),
            ROWS.assign(race="Unknown"),
            ROWS.assign(age=np.nan),
        ):
            with self.assertRaises(ValueError):
                workflow.transform(data)
