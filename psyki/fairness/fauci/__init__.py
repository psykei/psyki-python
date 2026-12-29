"""Fairness Under Constraints Injection for binary Keras classifiers."""

from operator import index
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from psyki.fairness.fauci.tf_metric import (
    continuous_demographic_parity,
    continuous_disparate_impact,
    continuous_equalized_odds,
    discrete_demographic_parity,
    discrete_disparate_impact,
    discrete_equalized_odds,
)

PATH = Path(__file__).parents[0]

_PENALTIES = {
    "discrete": {
        "demographic_parity": discrete_demographic_parity,
        "disparate_impact": discrete_disparate_impact,
        "equalized_odds": discrete_equalized_odds,
    },
    "continuous": {
        "demographic_parity": continuous_demographic_parity,
        "disparate_impact": continuous_disparate_impact,
        "equalized_odds": continuous_equalized_odds,
    },
}


@keras.utils.register_keras_serializable(package="psyki")
class FauciModel(keras.Model):
    """Use the current batch's protected column to compute a fairness penalty."""

    def __init__(
        self,
        model: keras.Model,
        protected_attribute: int,
        type_protected_attribute: str,
        fairness_metric: str,
        lambda_value: float,
    ):
        if type_protected_attribute in ("binary", "categorical"):
            type_protected_attribute = "discrete"
        if type_protected_attribute not in _PENALTIES:
            raise ValueError(
                f"Unknown protected attribute type {type_protected_attribute}"
            )
        if fairness_metric not in _PENALTIES[type_protected_attribute]:
            raise ValueError(f"Unknown fairness metric {fairness_metric}")
        if not 0 <= lambda_value <= 1:
            raise ValueError("lambda_value must be in [0, 1]")
        if not getattr(model, "inputs", None):
            raise ValueError("FaUCI requires a built classifier with symbolic inputs")
        if len(model.inputs) != 1 or len(model.inputs[0].shape) != 2:
            raise ValueError("FaUCI requires a single tabular input")
        if len(model.outputs) != 1 or model.outputs[0].shape[1:] != (1,):
            raise ValueError("FaUCI requires one positive-class probability per row")
        protected_attribute = index(protected_attribute)
        width = model.inputs[0].shape[1]
        if width is not None and not -width <= protected_attribute < width:
            raise ValueError("protected_attribute is outside the input columns")

        super().__init__(
            inputs=model.inputs[0], outputs=model.outputs[0], name=model.name
        )
        self.protected_attribute = protected_attribute
        self.type_protected_attribute = type_protected_attribute
        self.fairness_metric = fairness_metric
        self.lambda_value = float(lambda_value)

    def compute_loss(
        self, x=None, y=None, y_pred=None, sample_weight=None, training=True
    ):
        loss = super().compute_loss(
            x=x, y=y, y_pred=y_pred, sample_weight=sample_weight, training=training
        )
        if self.lambda_value == 0:
            return loss
        protected = tf.nest.flatten(x)[0][:, self.protected_attribute]
        penalty = _PENALTIES[self.type_protected_attribute][self.fairness_metric]
        if self.fairness_metric == "equalized_odds":
            cost = penalty(protected, y, y_pred)
        else:
            cost = penalty(protected, y_pred)
        if sample_weight is not None:
            cost *= tf.reduce_mean(tf.cast(sample_weight, cost.dtype))
        return loss + self.lambda_value * tf.cast(cost, loss.dtype)

    def get_config(self):
        model = keras.Model(self.inputs[0], self.outputs[0], name=self.name)
        return {
            "model": keras.utils.serialize_keras_object(model),
            "protected_attribute": self.protected_attribute,
            "type_protected_attribute": self.type_protected_attribute,
            "fairness_metric": self.fairness_metric,
            "lambda_value": self.lambda_value,
        }

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config["model"] = keras.utils.deserialize_keras_object(config["model"])
        return cls(**config)


def create_fauci_network(
    model: keras.Model,
    protected_attribute: int,
    type_protected_attribute: str,
    fairness_metric: str,
    lambda_value: float,
) -> keras.Model:
    """Return a compiled FaUCI model sharing the input classifier's weights.

    The objective is (1 - lambda_value) * binary cross-entropy + lambda_value
    * disparity, plus any layer regularizers. Use the returned model for
    training. Sample weights scale the prediction loss per example and the
    batch penalty by their mean. The group rates use all rows in the batch.
    """
    fair = FauciModel(
        model,
        protected_attribute,
        type_protected_attribute,
        fairness_metric,
        lambda_value,
    )
    fair.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        loss_weights=1.0 - fair.lambda_value,
        metrics=["accuracy"],
        jit_compile=False,
    )
    return fair
