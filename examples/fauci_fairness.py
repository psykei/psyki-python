"""Compare a binary classifier with and without a FaUCI penalty on synthetic data.

Group membership affects the synthetic labels by design. Matching these labels
can therefore conflict with demographic parity. This is a demonstration of one
metric on one split, not evidence that a system is fair.
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras

from psyki.fairness import demographic_parity
from psyki.fairness.fauci import create_fauci_network


def make_data(seed):
    rng = np.random.default_rng(seed)
    group = np.repeat([0, 1], 500)
    signal = rng.normal(size=len(group))
    noise = rng.normal(scale=0.4, size=len(group))
    x = np.column_stack([signal, group]).astype("float32")
    y = (signal + 1.5 * (group - 0.5) + noise > 0).astype("float32")
    return train_test_split(x, y, test_size=0.2, stratify=group, random_state=seed)


def report(name, model, x, y):
    groups = x[:, 1]
    scores = model(x, training=False).numpy().ravel()
    decisions = scores >= 0.5
    accuracy = np.mean(decisions == y)
    rates = [decisions[groups == g].mean() for g in (0, 1)]
    # PSyKI averages absolute deviations of the two group means from the overall mean.
    print(f"\n{name}")
    print(f"  Accuracy: {accuracy:.1%}")
    print(f"  Positive rates: group 0 = {rates[0]:.1%}, group 1 = {rates[1]:.1%}")
    print(f"  Disparity on scores:    {demographic_parity(groups, scores):.3f}")
    print(f"  Disparity on decisions: {demographic_parity(groups, decisions):.3f}")


def main():
    keras.utils.set_random_seed(17)
    tf.config.experimental.enable_op_determinism()
    x_train, x_test, y_train, y_test = make_data(seed=17)

    baseline = keras.Sequential(
        [keras.Input(shape=(2,)), keras.layers.Dense(1, activation="sigmoid")]
    )
    # FaUCI shares weights with its argument. Use an independent copy for comparison.
    copy = keras.models.clone_model(baseline)
    copy.set_weights(baseline.get_weights())
    baseline.compile(optimizer="adam", loss="binary_crossentropy", jit_compile=False)
    constrained = create_fauci_network(
        copy,
        protected_attribute=1,
        type_protected_attribute="discrete",
        fairness_metric="demographic_parity",
        lambda_value=0.6,
    )

    # Both models see identical full batches, so both groups are always present.
    print(f"Training examples: {len(x_train)}")
    print(f"Test examples per group: {np.bincount(x_test[:, 1].astype(int))}")
    for name, model in [("Baseline", baseline), ("FaUCI", constrained)]:
        model.optimizer.learning_rate.assign(0.03)
        for _ in range(150):
            model.train_on_batch(x_train, y_train)
        report(name, model, x_test, y_test)


if __name__ == "__main__":
    main()
