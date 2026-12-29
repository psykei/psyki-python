"""Inject rules about labels into Keras classifiers with independent sigmoid outputs."""

from __future__ import annotations

import math
from graphlib import TopologicalSorter
from numbers import Integral

import numpy as np
import tensorflow as tf
from tensorflow import keras

from psyki.logic import (
    Boolean,
    DefinitionFormula,
    Expression,
    Nary,
    Negation,
    Theory,
    Variable,
)
from psyki.logic.operators import Conjunction, Disjunction
from psyki.ski import Injector
from psyki.utils import model_deep_copy


def _rules(model: keras.Model, theory: Theory):
    """Check that the rules and output columns refer to the same set of labels."""
    mapping = theory.class_mapping
    if not theory.formulae:
        raise ValueError("At least one output rule is required.")
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Expected one input and one output tensor.")
    shape = model.outputs[0].shape
    if len(shape) != 2 or shape[1] != len(mapping):
        raise ValueError("Expected one output column per class.")
    if any(not isinstance(i, Integral) for i in mapping.values()) or set(
        mapping.values()
    ) != set(range(len(mapping))):
        raise ValueError("Class indices must be consecutive and start at zero.")
    for rule in theory.formulae:
        if not isinstance(rule, DefinitionFormula):
            raise ValueError("Expected a rule with a head and a body.")
        yield rule.lhs, rule.rhs


def _variable(args) -> str:
    if (
        args is None
        or args.args is not None
        or not isinstance(args.term, Variable)
        or args.term.name == "_"
    ):
        raise ValueError("Each label must take one named variable, e.g. cat(X).")
    return args.term.name


def _index(theory: Theory, name: str) -> int:
    if name not in theory.class_mapping:
        raise ValueError(f"Unknown output label {name!r}.")
    return int(theory.class_mapping[name])


def _body_index(theory: Theory, atom, variable: str) -> int:
    if not isinstance(atom, Nary) or _variable(atom.args) != variable:
        raise ValueError(f"Expected a single label applied to {variable}.")
    return _index(theory, atom.predicate)


def _attach(model: keras.Model, layer: keras.layers.Layer) -> keras.Model:
    clone = model_deep_copy(model)
    return keras.Model(clone.inputs[0], layer(clone.outputs[0]))


class SemanticLoss(Injector):
    """Xu et al. (ICML 2018), Definition 1, for small propositional constraints."""

    MAX_LABELS = 12

    def __init__(self, predictor: keras.Model, weight: float = 1.0):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Semantic loss weight must be non-negative and finite.")
        self._predictor = predictor
        self.weight = float(weight)

    def inject(self, theory: Theory) -> keras.Model:
        """Conjoin implications and denials ('false :- ...') for each example."""
        columns = {}

        def label(index):
            # One independent Boolean axis per distinct label. Broadcasting
            # combines subexpressions, including repeated uses of the same label.
            if index not in columns:
                if len(columns) >= self.MAX_LABELS:
                    raise ValueError(
                        f"Semantic loss supports at most {self.MAX_LABELS} "
                        "distinct labels in the rules."
                    )
                shape = (2,) + (1,) * len(columns)
                columns[index] = np.array([False, True]).reshape(shape)
            return columns[index]

        def evaluate(body, variable):
            if isinstance(body, Boolean):
                return body.value
            if isinstance(body, Negation):
                return np.logical_not(evaluate(body.predicate, variable))
            if isinstance(body, Expression):
                if isinstance(body.op, Conjunction):
                    op = np.logical_and
                elif isinstance(body.op, Disjunction):
                    op = np.logical_or
                else:
                    raise ValueError("Expected a conjunction or a disjunction.")
                return op(evaluate(body.lhs, variable), evaluate(body.rhs, variable))
            return label(_body_index(theory, body, variable))

        valid = True
        for head, body in _rules(self._predictor, theory):
            if head.predication == "false" and head.args is None:
                clause = np.logical_not(evaluate(body, "X"))
            else:
                target = label(_index(theory, head.predication))
                premise = evaluate(body, _variable(head.args))
                clause = np.logical_or(np.logical_not(premise), target)
            valid = np.logical_and(valid, clause)
        if not np.any(valid):
            raise ValueError("The output rules are unsatisfiable.")
        if not columns:
            raise ValueError("Expected at least one output label.")
        layer = SemanticLossLayer(
            list(columns),
            valid.reshape(-1).tolist(),
            self.weight,
            dtype=self._predictor.outputs[0].dtype,
        )
        return _attach(self._predictor, layer)


@keras.utils.register_keras_serializable(package="psyki")
class SemanticLossLayer(keras.layers.Layer):
    """Marginalize the Boolean truth table one label at a time."""

    def __init__(self, indices, valid, weight, **kwargs):
        super().__init__(**kwargs)
        self.indices = indices
        self.valid = valid
        self.weight = weight

    def call(self, inputs):
        dtype = tf.float64 if inputs.dtype == tf.float64 else tf.float32
        probabilities = tf.cast(tf.gather(inputs, self.indices, axis=1), dtype)
        tf.debugging.assert_greater_equal(probabilities, tf.cast(0, dtype))
        tf.debugging.assert_less_equal(probabilities, tf.cast(1, dtype))
        mass = tf.constant(self.valid, dtype=tf.bool)[None, :]
        mass = tf.cast(mass, dtype)
        for p in tf.split(probabilities, len(self.indices), axis=1):
            # The last axis of the original table represents the first label.
            mass = (1 - p) * mass[:, ::2] + p * mass[:, 1::2]
        # Bound the cost at zero mass while retaining a gradient for rare events.
        loss = -tf.math.log(mass + keras.backend.epsilon() * (1 - mass))
        self.add_loss(self.weight * tf.reduce_mean(loss))
        return inputs

    def get_config(self):
        return {
            **super().get_config(),
            "indices": self.indices,
            "valid": self.valid,
            "weight": self.weight,
        }


class MaxConstraint(Injector):
    """Hierarchical multi-label classification (Giunchiglia & Lukasiewicz, 2020)."""

    def __init__(self, predictor: keras.Model):
        self._predictor = predictor

    def _descendants(self, theory: Theory) -> list[list[int]]:
        children = {i: set() for i in range(len(theory.class_mapping))}
        for head, body in _rules(self._predictor, theory):
            parent = _index(theory, head.predication)
            child = _body_index(theory, body, _variable(head.args))
            children[parent].add(child)
        # Process children before their parents. TopologicalSorter rejects cycles.
        for parent in TopologicalSorter(children).static_order():
            descendants = {parent}
            for child in children[parent]:
                descendants.update(children[child])
            children[parent] = descendants
        return [sorted(group) for group in children.values()]

    def loss(self, theory: Theory) -> keras.losses.Loss:
        """Return MCLoss for training the original, unconstrained predictor."""
        return MaxConstraintLoss(self._descendants(theory))

    def inject(self, theory: Theory) -> keras.Model:
        """Apply the max constraint module to a copy of the current predictor."""
        layer = MaxConstraintLayer(
            self._descendants(theory), dtype=self._predictor.outputs[0].dtype
        )
        return _attach(self._predictor, layer)


def _maximum(scores, descendants):
    # Gather only ancestor-descendant pairs rather than building a dense
    # (batch, labels, labels) tensor. Each group includes its own label.
    columns = [i for group in descendants for i in group]
    groups = [i for i, group in enumerate(descendants) for _ in group]
    values = tf.gather(tf.transpose(scores), columns)
    result = tf.transpose(tf.math.segment_max(values, groups))
    return tf.ensure_shape(result, scores.shape)


@keras.utils.register_keras_serializable(package="psyki")
class MaxConstraintLayer(keras.layers.Layer):
    def __init__(self, descendants, **kwargs):
        super().__init__(**kwargs)
        self.descendants = descendants

    def call(self, inputs):
        return _maximum(inputs, self.descendants)

    def get_config(self):
        return {**super().get_config(), "descendants": self.descendants}


@keras.utils.register_keras_serializable(package="psyki")
class MaxConstraintLoss(keras.losses.Loss):
    def __init__(self, descendants, **kwargs):
        super().__init__(**kwargs)
        self.descendants = descendants

    def call(self, y_true, y_pred):
        # For a positive target only true descendants may contribute evidence.
        positive = _maximum(y_pred * y_true, self.descendants)
        negative = _maximum(y_pred, self.descendants)
        scores = tf.where(tf.equal(y_true, 1), positive, negative)
        return keras.losses.binary_crossentropy(y_true, scores)

    def get_config(self):
        return {**super().get_config(), "descendants": self.descendants}
