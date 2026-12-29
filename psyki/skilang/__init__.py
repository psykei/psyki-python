"""A declarative SKI-lang frontend for Keras. See wiki/skilang.md."""

import math
from pathlib import Path

import numpy as np
from tensorflow import keras

from .constraints import Objective
from .specification import Dataset, Optimization, fields, named, one, parse

__all__ = ["Workflow", "load", "loads"]


def _network(spec, dataset, seed):
    name, model = named(spec, "learnable")
    fields(model, "inputs outputs structure")
    output = one(model["outputs"], "output")
    fields(output, "source transform")
    if (
        model["inputs"] != [f"{dataset.name}.features"]
        or output["source"] != f"{dataset.name}.targets"
    ):
        raise ValueError("Expected references to the declared features and targets")
    binary = output["transform"] == "ordinal"
    classes = len(dataset.target.values)
    if (binary and classes != 2) or output["transform"] not in ("ordinal", "ohe"):
        raise ValueError("Expected ordinal for binary classification or ohe")
    structure = model["structure"]
    fields(structure, "type layers")
    if structure["type"] != "neural_network" or not structure["layers"]:
        raise ValueError("Expected a neural network with at least one layer")
    width = sum(math.prod(f.shape) for f in dataset.features)
    inputs = keras.Input(shape=(width,), dtype="float32")
    x = inputs
    params = 0
    for i, layer in enumerate(structure["layers"]):
        fields(layer, "type size activation")
        size, activation = layer["size"], layer["activation"]
        if layer["type"] != "dense" or type(size) is not int or size < 1:
            raise ValueError("Expected a dense layer with a positive integer size")
        if activation not in ("relu", "sigmoid", "softmax", "linear", "tanh"):
            raise ValueError("Unsupported activation")
        params += (width + 1) * size
        if params > 10_000_000 or i >= 128:
            raise ValueError("Network specification too large")
        init = keras.initializers.GlorotUniform(seed=seed + i)
        x = keras.layers.Dense(size, activation=activation, kernel_initializer=init)(x)
        width = size
    expected = (1, "sigmoid") if binary else (classes, "softmax")
    if (width, activation) != expected:
        raise ValueError(f"Expected output size and activation {expected}")
    return keras.Model(inputs, x, name=name), binary


class _Trainer(keras.Model):
    """Reuse the predictor's layers without embedding a Python loss in its graph."""

    def __init__(self, model, objective):
        super().__init__(inputs=model.input, outputs=model.output, name="ski_trainer")
        self.objective = objective

    def compute_loss(
        self, x=None, y=None, y_pred=None, sample_weight=None, training=True
    ):
        return self.objective(x, y, y_pred)


class Workflow:
    """One SKI-lang workflow. The portable Keras predictor is available as model."""

    def __init__(self, spec):
        self.dataset = Dataset.from_spec(spec["data"])
        self.optimization = options = Optimization(**spec.get("optimization", {}))
        self.model, binary = _network(spec["learnables"], self.dataset, options.seed)
        objective = Objective(
            self.dataset, self.model.name, spec, options.batch_size, binary
        )
        self._trainer = _Trainer(self.model, objective)
        optimizer = {"adam": keras.optimizers.Adam, "sgd": keras.optimizers.SGD}[
            options.optimizer
        ]
        self._trainer.compile(
            optimizer=optimizer(learning_rate=float(options.learning_rate))
        )

    def transform(self, data) -> np.ndarray:
        """Encode a DataFrame or column mapping in the declared feature order."""
        return np.concatenate([f.encode(data) for f in self.dataset.features], axis=1)

    def fit(self, data, *, verbose=0) -> keras.callbacks.History:
        """Train on the supplied rows in their original order."""
        return self._trainer.fit(
            self.transform(data),
            self.dataset.target.encode(data),
            epochs=self.optimization.epochs,
            batch_size=self.optimization.batch_size,
            shuffle=False,
            verbose=verbose,
        )

    def evaluate(self, data) -> float:
        """Return the sample-weighted mean of the per-batch objectives."""
        return self._trainer.evaluate(
            self.transform(data),
            self.dataset.target.encode(data),
            batch_size=self.optimization.batch_size,
            verbose=0,
        )

    def predict(self, data) -> np.ndarray:
        """Predict probabilities without requiring a target column."""
        return self.model.predict(
            self.transform(data), batch_size=self.optimization.batch_size, verbose=0
        )


def loads(text: str) -> Workflow:
    """Validate a YAML specification and build its model without loading data."""
    try:
        return Workflow(parse(text))
    except (
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as error:
        raise ValueError(f"Invalid SKI-lang declaration: {error}") from error


def load(path: str | Path) -> Workflow:
    """Read one UTF-8 SKI-lang document from an explicit local path."""
    return loads(Path(path).read_text(encoding="utf-8"))
