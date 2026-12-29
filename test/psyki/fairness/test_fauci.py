import numpy as np
import pytest
import tensorflow as tf

from psyki.fairness import demographic_parity, disparate_impact, equalized_odds
from psyki.fairness.fauci import create_fauci_network
from test.resources.data.loader import load_dataset
from test.utils import create_predictor


@pytest.fixture(scope="module")
def adult():
    train, test = load_dataset("adult")
    return (
        train.iloc[:, :-1].to_numpy(dtype="float32"),
        train.iloc[:, -1].to_numpy(dtype="float32"),
        test.iloc[:, :-1].to_numpy(dtype="float32"),
        test.iloc[:, -1].to_numpy(dtype="float32"),
        train.columns.get_loc("Sex"),
    )


def train_and_predict(adult, metric=None):
    x, y, x_test, _, column = adult
    # Compare identical initial weights and exactly the same mini-batches.
    tf.keras.utils.set_random_seed(17)
    model = create_predictor(x.shape[1], 1, [64, 64], "relu", "sigmoid")
    if metric:
        model = create_fauci_network(model, column, "discrete", metric, 0.5)
    else:
        model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    model.fit(x, y, epochs=5, batch_size=512, shuffle=False, verbose=0)
    return model(x_test, training=False).numpy().ravel()


@pytest.fixture(scope="module")
def baseline(adult):
    return train_and_predict(adult)


@pytest.mark.parametrize(
    "metric", [demographic_parity, disparate_impact, equalized_odds]
)
def test_fauci_on_adult(adult, baseline, metric):
    _, _, x_test, labels, column = adult
    protected = x_test[:, column]
    fair = train_and_predict(adult, metric.__name__)
    if metric is equalized_odds:
        # Ground truth compared with itself has exactly zero conditional disparity.
        assert metric(protected, labels, labels) == 0
        assert metric(protected, labels, fair) < metric(protected, labels, baseline)
    elif metric is demographic_parity:
        assert metric(protected, fair) < min(
            metric(protected, y) for y in (labels, baseline)
        )
    else:
        assert metric(protected, fair) > max(
            metric(protected, y) for y in (labels, baseline)
        )


@pytest.mark.parametrize("mix", [0.0, 0.25, 1.0])
def test_batch_loss_includes_sample_weights(mix):
    x = tf.constant([[1.0, 0.0], [1.0, 1.0]])
    labels = tf.constant([[0.0], [1.0]])
    scores = tf.constant([[0.25], [0.75]])
    weights = tf.constant([1.0, 0.0])
    model = create_fauci_network(
        create_predictor(2, 1, [], "relu", "sigmoid"),
        1,
        "discrete",
        "demographic_parity",
        mix,
    )
    loss = model.compute_loss(x, labels, scores, sample_weight=weights)
    expected = ((1 - mix) * -np.log(0.75) + mix * 0.25) / 2
    assert float(loss) == pytest.approx(expected)


def test_save_and_resume_continuous_model(tmp_path):
    inputs = np.array([[0, -2], [1, 0], [2, 5]], dtype="float32")
    labels = np.array([0, 0, 1], dtype="float32")
    model = create_fauci_network(
        create_predictor(2, 1, [], "relu", "sigmoid"),
        1,
        "continuous",
        "equalized_odds",
        0.4,
    )
    model.train_on_batch(inputs, labels)
    path = tmp_path / "fair.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path)
    np.testing.assert_allclose(model(inputs), restored(inputs))
    assert restored.fairness_metric == "equalized_odds"
    assert restored.type_protected_attribute == "continuous"
    assert restored.lambda_value == 0.4
    expected = model.train_on_batch(inputs, labels)
    actual = restored.train_on_batch(inputs, labels)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(restored(inputs), model(inputs))


@pytest.mark.parametrize(
    "arguments",
    [
        (2, "continuous", "demographic_parity", 0.5),
        (0, "unsupported", "equalized_odds", 0.5),
        (0, "discrete", "unsupported", 0.5),
        (0, "discrete", "demographic_parity", 1.5),
    ],
)
def test_invalid_fauci_configuration(arguments):
    with pytest.raises(ValueError):
        create_fauci_network(create_predictor(2, 1, [], "relu", "sigmoid"), *arguments)


def test_sequential_binary_classifier_uses_batch_features():
    base = tf.keras.Sequential(
        [tf.keras.Input((2,)), tf.keras.layers.Dense(1, activation="sigmoid")]
    )
    fair = create_fauci_network(base, -1, "binary", "demographic_parity", 1.0)
    y = tf.constant([[0.0], [1.0]])
    scores = tf.constant([[0.1], [0.9]])
    first = tf.constant([[1.0, 0.0], [1.0, 1.0]])
    second = tf.constant([[1.0, 0.0], [1.0, 0.0]])
    assert float(fair.compute_loss(first, y, scores)) == pytest.approx(0.4)
    assert float(fair.compute_loss(second, y, scores)) == 0
    assert fair.weights[0] is base.weights[0]
