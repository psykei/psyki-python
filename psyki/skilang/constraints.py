"""Compile a closed subset of SKI-lang formulas into tensor operations.

The weighted constraint representation adapts skilang/specification/constraints
from gciatto/skilang at 5a1e455 (Apache-2.0) to Keras and batch constraints.
"""

import ast
from dataclasses import dataclass
import math
import re
from typing import Callable

import tensorflow as tf
from tensorflow import keras

from psyki.fairness.constraints import FairnessConstraint
from .specification import Dataset, fields, one


def _expression(text):
    """Parse only for syntax and whitespace normalization. Never execute input."""
    if not isinstance(text, str) or len(text) > 2048:
        raise ValueError("Expected a short symbolic expression")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, RecursionError, ValueError) as error:
        raise ValueError("Invalid SKI-lang expression") from error


def _formula(text):
    return ast.unparse(_expression(text))


def _class_index(node, dataset, names):
    """Resolve class symbols and scalar literals without evaluating expressions."""
    if isinstance(node, ast.Attribute) and ast.unparse(node) in (
        f"{name}.{dataset.target.name}" for name in names
    ):
        return None
    if isinstance(node, ast.Name):
        label = node.id
    elif isinstance(node, ast.Constant) and type(node.value) in (str, int, float):
        label = node.value
    else:
        raise ValueError("Expected the target column or a declared class")
    if label not in dataset.target.values:
        raise ValueError(f"Unknown target class {label!r}")
    return dataset.target.values[label]


def _pair_loss(x, labels, scores):
    """Probability of the observed sum under two independent class draws."""
    width = scores.shape[-1]
    labels = tf.reshape(tf.cast(labels, tf.int32), [-1])
    truth = labels[:, None] + labels[None, :]
    # For each ordered pair (i,j), sum P_i(truth-d) * P_j(d) over valid d.
    complement = truth[:, :, None] - tf.range(width)
    valid = (complement >= 0) & (complement < width)
    left = tf.gather(scores, tf.clip_by_value(complement, 0, width - 1), batch_dims=1)
    mass = tf.reduce_sum(tf.where(valid, left, 0.0) * scores[None, :, :], axis=2)
    return tf.reduce_mean(-tf.math.log(mass + keras.backend.epsilon() * (1 - mass)))


def _repetitions(columns, minimum, pairs):
    def predicate(x):
        values = tf.gather(x, columns, axis=1)
        equal = tf.equal(values[:, :, None], values[:, None, :])
        counts = tf.reduce_sum(tf.cast(equal, tf.int32), axis=-1)
        if pairs:
            # Remove diagonal matches and count each unordered pair once.
            count = tf.reduce_sum(counts - 1, axis=-1) // 2
        else:
            count = tf.reduce_max(counts, axis=-1)
        return count >= minimum

    return predicate


def _knowledge(spec, dataset, columns):
    predicates = {}
    if not isinstance(spec, dict):
        raise ValueError("Expected a mapping of named predicates")
    for name, rule in spec.items():
        fields(rule, "args clause")
        arg = one(rule["args"], "rule argument")
        if not arg.isidentifier() or not name.isidentifier():
            raise ValueError("Invalid predicate or argument")
        clause = _formula(rule["clause"])
        repeated = re.fullmatch(rf"min_repetitions\((\d+), {arg}\.(\w+)\)", clause)
        pairs = re.fullmatch(
            rf"(\d+) <= sum\(\((\w+) == (\w+) for \2, \3 in combs\({arg}\.(\w+), 2\)\)\)",
            clause,
        )
        if repeated or pairs:
            match = repeated or pairs
            group = match.groups()[-1]
            indices = [columns[f.name] for f in dataset.features if f.group == group]
            if not indices:
                raise ValueError(f"Unknown group {group}")
            if len(indices) > 128:
                raise ValueError("Too many features for a repetition predicate")
            predicates[name] = (_repetitions(indices, int(match[1]), bool(pairs)),)
        elif both := re.fullmatch(rf"(\w+)\({arg}\) & (\w+)\({arg}\)", clause):
            first, second = predicates[both[1]], predicates[both[2]]
            predicates[name] = tuple(dict.fromkeys(first + second))
        else:
            raise ValueError(f"Unsupported predicate {name}")
    return predicates


@dataclass
class Constraint:
    clause: Callable
    weight: float


class Objective:
    """Compile declarations once and normalize weights across all constraints."""

    def __init__(self, dataset: Dataset, learnable, spec, batch_size, binary):
        self.binary = binary
        columns = {}
        width = 0
        for feature in dataset.features:
            if not feature.shape:
                columns[feature.name] = width
            width += math.prod(feature.shape)
        predicates = _knowledge(spec.get("knowledge", {}), dataset, columns)
        rules = []
        for raw in spec["constraints"]:
            weight = raw.get("weight", 1.0)
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError("Expected a non-negative, finite weight")
            if len(dataset.instances) == 2:
                fields(raw, "always weight")
                a, b = dataset.instances
                target = dataset.target.name
                expected = f"{learnable}({a}) + {learnable}({b}) == {a}.{target} + {b}.{target}"
                if (
                    _formula(raw["always"]) != expected
                    or self.binary
                    or set(dataset.target.values.items())
                    != {(i, i) for i in range(len(dataset.target.values))}
                ):
                    raise ValueError(
                        "Expected a sum of two digits with zero-based classes"
                    )
                if batch_size**2 * len(dataset.target.values) > 8_000_000:
                    raise ValueError("Reduce batch_size for pairwise constraints")
                clause = _pair_loss
            elif "global" in raw:
                fields(raw, "global weight reference goal continuous delta")
                clause = self._global(raw, dataset, learnable, columns)
            else:
                clause = self._example(raw, dataset, learnable, predicates)
            rules.append(Constraint(clause, weight))
        total = sum(rule.weight for rule in rules)
        if not math.isfinite(total) or not total > 0:
            raise ValueError("Expected a finite positive total constraint weight")
        self.rules = [Constraint(r.clause, r.weight / total) for r in rules if r.weight]

    def _global(self, raw, dataset, learnable, columns):
        name = dataset.name
        match = re.fullmatch(
            rf"(SP|DP|DI|EO)\({name}\.(\w+), ({name}\.\w+, )?"
            rf"{learnable}\({name}\.features\)\)(?: (<=|>=) ([0-9.e+-]+))?",
            _formula(raw["global"]),
        )
        if not self.binary or not match:
            raise ValueError("Expected a global binary fairness constraint")
        metric, column, label, sign, threshold = match.groups()
        if label != (f"{name}.{dataset.target.name}, " if metric == "EO" else None):
            raise ValueError("Invalid fairness metric arguments")
        if sign and "goal" in raw:
            raise ValueError("Choose either a threshold or a goal")
        reference = None
        if "reference" in raw:
            categories = {f.name: f.values for f in dataset.features}
            reference = categories[column][raw["reference"]]
        rule = FairnessConstraint(
            metric,
            columns[column],
            sign or raw.get("goal"),
            float(threshold) if sign else None,
            reference=reference,
            continuous=raw.get("continuous", False),
            delta=raw.get("delta", 0.01),
        )
        return rule.objective

    def _example(self, raw, dataset, learnable, predicates):
        instance = dataset.instances[0]
        if "if" in raw:
            fields(raw, "if then weight")
            guard = re.fullmatch(rf"(\w+)\({instance}\)", _formula(raw["if"]))
            if not guard or guard[1] not in predicates:
                raise ValueError("Expected a declared guard")
            conditions = predicates[guard[1]]
            text = raw["then"]
        else:
            fields(raw, "always weight")
            conditions = ()
            text = raw["always"]
        names = [instance, dataset.name]
        lhs = [f"{learnable}({n}.features)" for n in names] + [
            f"{learnable}({instance})"
        ]
        expression = _expression(text)
        if (
            not isinstance(expression, ast.Compare)
            or len(expression.ops) != 1
            or not isinstance(expression.ops[0], ast.Eq)
            or ast.unparse(expression.left) not in lhs
        ):
            raise ValueError("Expected prediction of the declared features")
        index = _class_index(expression.comparators[0], dataset, names)

        def objective(x, labels, scores):
            if index is not None:
                labels = tf.fill(tf.shape(labels), index)
            if self.binary:
                cost = keras.losses.binary_crossentropy(
                    tf.reshape(labels, [-1, 1]), scores
                )
            else:
                cost = keras.losses.sparse_categorical_crossentropy(
                    tf.reshape(labels, [-1]), scores
                )
            for predicate in conditions:
                cost *= tf.cast(predicate(x), cost.dtype)
            return tf.reduce_mean(cost)

        return objective

    def __call__(self, x, labels, scores):
        # Keep group identifiers in the original float32 input matrix. Mixed
        # precision only affects the predictor, not the constraint reductions.
        scores = tf.cast(scores, tf.float32)
        return tf.add_n(
            [rule.weight * rule.clause(x, labels, scores) for rule in self.rules]
        )
