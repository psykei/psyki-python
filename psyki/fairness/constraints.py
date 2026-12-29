"""Differentiable group scores and weighted global constraints for SKI-lang."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from operator import index

import tensorflow as tf
from tensorflow import keras

from psyki.fairness import DELTA
from psyki.fairness.fauci import tf_metric


def SP(
    protected, scores, *, continuous=False, delta=DELTA, reference=None
) -> tf.Tensor:
    """Largest gap between group means, optionally one group against the rest."""
    if reference is not None:
        if continuous:
            raise ValueError("A reference group requires a discrete attribute")
        # Compare the selected category to a pooled complement. A batch that
        # only contains one side of the comparison has zero observable gap.
        protected = tf.convert_to_tensor(protected)
        reference = tf.convert_to_tensor(reference, dtype_hint=protected.dtype)
        if (reference.dtype == tf.string) != (protected.dtype == tf.string):
            raise ValueError(
                "The reference and group labels must both be strings or both be numeric"
            )
        if reference.dtype != protected.dtype:
            protected = tf.cast(protected, tf.float64)
            reference = tf.cast(reference, tf.float64)
        protected = tf.cast(
            tf.equal(protected, tf.ensure_shape(reference, [])), tf.int32
        )
    elif continuous:
        protected = tf_metric._bins(protected, delta)
    scores = tf_metric._scores(scores)
    _, groups, counts = tf.unique_with_counts(tf.reshape(protected, [-1]))
    tf.debugging.assert_positive(tf.size(counts), "Expected at least one group")
    rates = tf.math.unsorted_segment_mean(scores, groups, tf.size(counts))
    return tf.reduce_max(rates) - tf.reduce_min(rates)


def DP(protected, scores, *, continuous=False, delta=DELTA) -> tf.Tensor:
    """FaUCI mean absolute deviation of group rates from the overall rate."""
    if continuous:
        return tf_metric.continuous_demographic_parity(protected, scores, delta)
    return tf_metric.discrete_demographic_parity(protected, scores)


def DI(protected, scores, *, continuous=False, delta=DELTA) -> tf.Tensor:
    """Symmetric disparate impact score. Larger values indicate greater parity."""
    if continuous:
        cost = tf_metric.continuous_disparate_impact(protected, scores, delta)
    else:
        cost = tf_metric.discrete_disparate_impact(protected, scores)
    return 1 - cost


def EO(protected, labels, scores, *, continuous=False, delta=DELTA) -> tf.Tensor:
    """FaUCI equalized odds deviation, conditional on both binary labels."""
    if continuous:
        return tf_metric.continuous_equalized_odds(protected, labels, scores, delta)
    return tf_metric.discrete_equalized_odds(protected, labels, scores)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _validate_goal(goal, threshold):
    if goal in ("<=", ">="):
        return _number(threshold, "threshold")
    if goal not in ("minimize", "maximize"):
        raise ValueError("goal must be <=, >=, minimize or maximize")
    if threshold is not None:
        raise ValueError("Only <= and >= take a threshold")


def penalty(value, goal: str, threshold: float | None = None) -> tf.Tensor:
    """Turn a score into a minimisation objective or one-sided violation."""
    threshold = _validate_goal(goal, threshold)
    value = tf.convert_to_tensor(value)
    if not value.dtype.is_floating:
        value = tf.cast(value, tf.float32)
    if goal == "minimize":
        return value
    if goal == "maximize":
        return -value
    return tf.nn.relu(value - threshold if goal == "<=" else threshold - value)


_METRICS = {"SP": SP, "DP": DP, "DI": DI, "EO": EO}


@dataclass(frozen=True)
class FairnessConstraint:
    """One reusable global constraint on a column of a tabular input batch."""

    metric: str
    protected_attribute: int
    goal: str
    threshold: float | None = None
    weight: float = 1.0
    continuous: bool = False
    delta: float = DELTA
    reference: float | None = None

    def __post_init__(self):
        if self.metric not in _METRICS:
            raise ValueError("metric must be SP, DP, DI or EO")
        if isinstance(self.protected_attribute, bool):
            raise ValueError("protected_attribute must be a column index")
        column = index(self.protected_attribute)
        threshold = _validate_goal(self.goal, self.threshold)
        if threshold is not None and not 0 <= threshold <= (
            2 if self.metric == "EO" else 1
        ):
            raise ValueError("threshold is outside the metric range")
        weight = _number(self.weight, "weight")
        if weight < 0:
            raise ValueError("weight must be non-negative")
        if not isinstance(self.continuous, bool):
            raise ValueError("continuous must be boolean")
        if self.reference is not None:
            if self.metric != "SP" or self.continuous:
                raise ValueError("A reference group requires a discrete SP constraint")
            object.__setattr__(self, "reference", _number(self.reference, "reference"))
        delta = _number(self.delta, "delta")
        if not 0 < delta <= 1:
            raise ValueError("delta must be in (0, 1]")
        # Store Python scalars for round-tripping e.g. NumPy column indices.
        object.__setattr__(self, "protected_attribute", column)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "delta", delta)

    def score(self, x, y, y_pred) -> tf.Tensor:
        """Evaluate the raw score on a batch or complete evaluation set."""
        protected = tf.convert_to_tensor(x)[:, self.protected_attribute]
        if self.reference is not None:
            return SP(protected, y_pred, reference=self.reference)
        args = (protected, y, y_pred) if self.metric == "EO" else (protected, y_pred)
        return _METRICS[self.metric](
            *args, continuous=self.continuous, delta=self.delta
        )

    def objective(self, x, y, y_pred) -> tf.Tensor:
        """Evaluate the unweighted, directed objective before aggregation."""
        return penalty(self.score(x, y, y_pred), self.goal, self.threshold)


@keras.utils.register_keras_serializable(package="psyki")
class ConstrainedModel(keras.Model):
    """Keras binary classifier with normalized prediction and fairness weights."""

    def __init__(
        self,
        model: keras.Model,
        constraints: Iterable[FairnessConstraint],
        supervised_weight: float = 1.0,
    ):
        rules = tuple(constraints)
        if not rules or not all(isinstance(rule, FairnessConstraint) for rule in rules):
            raise ValueError("Provide at least one FairnessConstraint")
        supervised_weight = _number(supervised_weight, "supervised_weight")
        total = supervised_weight + sum(rule.weight for rule in rules)
        if supervised_weight < 0 or not isfinite(total) or total <= 0:
            raise ValueError("Weights must be non-negative with a finite positive sum")
        if (
            not getattr(model, "inputs", None)
            or len(model.inputs) != 1
            or len(model.inputs[0].shape) != 2
        ):
            raise ValueError("Expected a built classifier with one tabular input")
        if len(model.outputs) != 1 or model.outputs[0].shape[1:] != (1,):
            raise ValueError("Expected one positive-class probability per row")
        width = model.inputs[0].shape[1]
        if width is not None and any(
            not -width <= rule.protected_attribute < width for rule in rules
        ):
            raise ValueError("protected_attribute is outside the input columns")

        super().__init__(
            inputs=model.inputs[0], outputs=model.outputs[0], name=model.name
        )
        self.fairness_constraints = rules
        self.supervised_weight = supervised_weight
        self.total_weight = total

    def compute_loss(
        self, x=None, y=None, y_pred=None, sample_weight=None, training=True
    ):
        loss = super().compute_loss(
            x=x, y=y, y_pred=y_pred, sample_weight=sample_weight, training=training
        )
        features = tf.nest.flatten(x)[0]
        cost = tf.zeros_like(loss)
        for rule in self.fairness_constraints:
            if rule.weight:
                term = tf.cast(rule.objective(features, y, y_pred), loss.dtype)
                cost += (rule.weight / self.total_weight) * term
        if sample_weight is not None:
            cost *= tf.reduce_mean(tf.cast(sample_weight, cost.dtype))
        return loss + cost

    def get_config(self):
        model = keras.Model(self.inputs[0], self.outputs[0], name=self.name)
        return {
            "model": keras.utils.serialize_keras_object(model),
            "constraints": [asdict(rule) for rule in self.fairness_constraints],
            "supervised_weight": self.supervised_weight,
        }

    @classmethod
    def from_config(cls, config):
        return cls(
            keras.utils.deserialize_keras_object(config["model"]),
            [FairnessConstraint(**rule) for rule in config["constraints"]],
            config["supervised_weight"],
        )


def create_constrained_network(
    model: keras.Model,
    constraints: Iterable[FairnessConstraint],
    *,
    supervised_weight: float = 1.0,
    optimizer="adam",
) -> ConstrainedModel:
    """Compile a model sharing the classifier's weights with weighted constraints.

    Binary cross-entropy and all constraint terms are normalized by the sum of
    their weights. Layer regularizers are added separately. During training each
    global constraint uses the current batch, including rows with zero sample
    weight. Sample weights scale the batch penalty by their mean.
    """
    fair = ConstrainedModel(model, constraints, supervised_weight)
    fair.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        loss_weights=fair.supervised_weight / fair.total_weight,
        metrics=["accuracy"],
        jit_compile=False,
    )
    return fair
