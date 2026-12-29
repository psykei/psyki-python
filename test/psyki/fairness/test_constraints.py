"""Global constraints as scores, trainable objectives and reusable Keras models."""

import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from psyki.fairness.constraints import (
    DI,
    DP,
    EO,
    SP,
    FairnessConstraint,
    create_constrained_network,
    penalty,
)
from psyki.fairness.fauci import create_fauci_network


def classifier():
    return keras.Sequential(
        [
            keras.Input((2,)),
            keras.layers.Dense(1, activation="sigmoid", kernel_initializer="ones"),
        ]
    )


def test_batch_scores_have_explicit_orientations():
    protected = [0, 0, 1, 1]
    labels = [0, 1, 0, 1]
    scores = [[0.10], [0.30], [0.70], [0.90]]
    assert float(SP(protected, scores)) == pytest.approx(0.6)
    assert float(DP(protected, scores)) == pytest.approx(0.3)
    assert float(DI(protected, scores)) == pytest.approx(0.25)
    assert float(EO(protected, labels, scores)) == pytest.approx(0.6)


@pytest.mark.parametrize(
    "goal,threshold,expected,derivative",
    [
        ("<=", 0.1, 0.3, 1),
        (">=", 0.7, 0.3, -1),
        ("<=", 0.5, 0, 0),
        (">=", 0.4, 0, 0),
        ("minimize", None, 0.4, 1),
        ("maximize", None, -0.4, -1),
    ],
)
def test_directed_penalty_and_gradient(goal, threshold, expected, derivative):
    value = tf.Variable(0.4)
    with tf.GradientTape() as tape:
        objective = penalty(value, goal, threshold)
    assert float(objective) == pytest.approx(expected)
    assert float(tape.gradient(objective, value)) == derivative


def test_normalized_constraints_share_the_same_batch():
    features = tf.constant([[1.0, 0.0], [1.0, 1.0]])
    labels = tf.constant([[0.0], [1.0]])
    predictions = tf.constant([[0.25], [0.75]])
    constraints = [
        FairnessConstraint("SP", 1, "<=", 0.1, weight=2),
        FairnessConstraint("DI", 1, ">=", 0.8, weight=3),
        FairnessConstraint("EO", 0, "minimize", weight=0),
    ]
    model = create_constrained_network(classifier(), constraints, supervised_weight=5)
    loss = model.compute_loss(features, labels, predictions)
    assert float(loss) == pytest.approx(
        (-5 * np.log(0.75) + 2 * 0.4 + 3 * (0.8 - 1 / 3)) / 10
    )
    weighted = model.compute_loss(
        features, labels, predictions, tf.constant([1.0, 0.0])
    )
    assert float(weighted) == pytest.approx(float(loss) / 2)


def test_single_dp_matches_fauci():
    x = tf.constant([[0, 0], [1, 1]], dtype=tf.float32)
    y = tf.constant([[0.0], [1.0]])
    predictions = tf.constant([[0.2], [0.7]])
    original = create_fauci_network(
        classifier(), 0, "discrete", "demographic_parity", 0.25
    )
    weighted = create_constrained_network(
        classifier(), [FairnessConstraint("DP", 0, "minimize")], supervised_weight=3
    )
    assert float(weighted.compute_loss(x, y, predictions)) == pytest.approx(
        float(original.compute_loss(x, y, predictions))
    )


@pytest.mark.parametrize("name,goal", [("SP", "minimize"), ("DI", "maximize")])
def test_gradient_step_moves_towards_parity(name, goal):
    x = np.array([[0, 0], [1, 0]], dtype="float32")
    y = np.array([0, 1], dtype="float32")
    constraint = FairnessConstraint(name, 0, goal)
    model = create_constrained_network(
        classifier(),
        [constraint],
        supervised_weight=0,
        optimizer=keras.optimizers.SGD(0.1),
    )
    before = float(SP(x[:, 0], model(x)))
    model.train_on_batch(x, y)
    assert float(SP(x[:, 0], model(x))) < before


def test_multi_constraint_round_trip(tmp_path):
    rules = [
        FairnessConstraint("DI", np.int64(0), "maximize", weight=0.1),
        FairnessConstraint("EO", 1, "minimize"),
        FairnessConstraint("SP", -1, "<=", 0.1, weight=2, continuous=True, delta=0.5),
    ]
    x = np.array([[0, -2], [1, -1], [1, 2], [0, 1]], dtype="float32")
    y = np.array([0, 1, 0, 1], dtype="float32")
    model = create_constrained_network(classifier(), rules, supervised_weight=3)
    model.train_on_batch(x, y)
    path = tmp_path / "constraints.keras"
    model.save(path)
    restored = keras.models.load_model(path)
    assert restored.fairness_constraints == tuple(rules)
    assert restored.supervised_weight == 3
    np.testing.assert_allclose(restored(x), model(x))
    np.testing.assert_allclose(
        restored.train_on_batch(x, y), model.train_on_batch(x, y)
    )
    np.testing.assert_allclose(restored(x), model(x))


@pytest.mark.parametrize(
    "params",
    [
        ("SP", 0, "<="),
        ("SP", 0, "maximize", 0.9),
        ("DP", 0, "<=", float("nan")),
        ("DI", 0, ">=", 1.1),
        ("SP", 0, "minimize", None, -1),
        ("EO", 0, "minimize", None, float("inf")),
        ("unknown", 0, "minimize"),
        ("SP", 0, "equal"),
    ],
)
def test_invalid_constraint(params):
    with pytest.raises(ValueError):
        FairnessConstraint(*params)


def test_missing_or_unusable_constraints():
    with pytest.raises(ValueError):
        create_constrained_network(classifier(), [])
    with pytest.raises(ValueError):
        create_constrained_network(
            classifier(), [FairnessConstraint("DP", 2, "minimize")]
        )
    with pytest.raises(ValueError):
        create_constrained_network(
            classifier(),
            [FairnessConstraint("EO", 0, "minimize", weight=0)],
            supervised_weight=0,
        )


def test_reference_compares_one_category_with_all_other_observations():
    protected = [0, 0, 1, 2, 2]
    predictions = [0.1, 0.3, 0.4, 0.9, 0.8]
    # Group rates are 0.2, 0.4, 0.85. Complement of group zero has rate 0.7.
    assert float(SP(protected, predictions)) == pytest.approx(0.65)
    assert float(SP(protected, predictions, reference=0)) == pytest.approx(0.5)
    assert float(SP(protected, predictions, reference=3)) == 0
    rule = FairnessConstraint("SP", 0, "<=", 0.1, reference=0)
    x = np.asarray(protected, dtype="float32")[:, None]
    assert float(rule.objective(x, None, predictions)) == pytest.approx(0.4)


def test_string_reference_compares_labels_without_numeric_conversion():
    assert float(SP(["A", "B"], [0.0, 1.0], reference="A")) == 1
    labels = tf.constant(["A", "B", "C"])
    scores = tf.constant([0.1, 0.6, 0.8])
    assert float(tf.function(SP)(labels, scores, reference="A")) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="reference"):
        SP(labels, scores, reference=0)
    with pytest.raises(ValueError, match="reference"):
        SP([0, 1, 2], scores, reference="A")


@pytest.mark.parametrize("name,continuous", [("DP", False), ("SP", True)])
def test_reference_needs_discrete_sp(name, continuous):
    with pytest.raises(ValueError):
        FairnessConstraint(name, 0, "minimize", reference=0, continuous=continuous)


def test_skilang_and_keras_agree_on_global_objective():
    from psyki import skilang

    workflow = skilang.loads("""
        data:
          people:
            instances: [p]
            features: [{name: group, values: [A, B, C]}]
            targets: [{name: label, values: [negative, positive]}]
        learnables:
          labeler:
            inputs: [people.features]
            outputs: [{source: people.targets, transform: ordinal}]
            structure:
              type: neural_network
              layers: [{type: dense, size: 1, activation: sigmoid}]
        constraints:
          - always: labeler(people.features) == people.label
            weight: 4
          - global: SP(people.group, labeler(people.features)) <= 0.1
            weight: 2
            reference: A
          - global: DI(people.group, labeler(people.features))
            goal: maximize
          - global: EO(people.group, people.label, labeler(people.features))
            goal: minimize
        """)
    workflow.model.set_weights([np.array([[1.0]]), np.array([-1.0])])
    data = {
        "group": ["A", "B", "C", "A", "B", "C"],
        "label": ["negative"] * 3 + ["positive"] * 3,
    }
    rules = [
        FairnessConstraint("SP", 0, "<=", 0.1, weight=2, reference=0),
        FairnessConstraint("DI", 0, "maximize"),
        FairnessConstraint("EO", 0, "minimize"),
    ]
    model = create_constrained_network(workflow.model, rules, supervised_weight=4)
    x = workflow.transform(data)
    y = tf.constant([[0.0]] * 3 + [[1.0]] * 3)
    loss = model.compute_loss(x, y, model(x))
    assert workflow.evaluate(data) == pytest.approx(float(loss), abs=1e-6)
