"""SKI-lang schemas adapted from gciatto/skilang (Apache-2.0).

Adapted from skilang/specification/{data,optimization} at 5a1e455.
PSyKI uses explicit, in-memory columns, checked tensor shapes and Keras options.
"""

from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd
import yaml


class _Loader(yaml.SafeLoader):
    """Allow anchors for column templates, reject ambiguous duplicate fields."""

    def flatten_mapping(self, node):
        # A merge may reference one flat template. Nested merges could expand
        # exponentially before normal schema validation receives the mapping.
        for key, source in node.value:
            if key.tag == "tag:yaml.org,2002:merge" and (
                not isinstance(source, yaml.MappingNode)
                or any(k.tag == key.tag for k, _ in source.value)
            ):
                raise ValueError("Expected one flat merge template")
        super().flatten_mapping(node)

    def construct_mapping(self, node, deep=False):
        keys = [key.value for key, _ in node.value]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate YAML field")
        return super().construct_mapping(node, deep)


def parse(text: str) -> dict:
    try:
        # Limit the size and number of merged mappings before construction.
        if (
            len(text) > 1_000_000
            or sum(isinstance(t, yaml.tokens.AliasToken) for t in yaml.scan(text)) > 256
        ):
            raise ValueError("SKI-lang document too large")
        document = yaml.load(text, Loader=_Loader)
    except (yaml.YAMLError, RecursionError, TypeError) as error:
        raise ValueError("Invalid SKI-lang YAML") from error
    fields(document, "data learnables learnable optimization knowledge constraints")
    if "learnable" in document:
        if "learnables" in document:
            raise ValueError("Expected one learnable")
        document["learnables"] = document.pop("learnable")
    return document


def fields(obj, allowed):
    if not isinstance(obj, dict) or set(obj).difference(allowed.split()):
        raise ValueError(f"Expected a mapping with fields from {allowed}")


def one(items, name):
    if not isinstance(items, list) or len(items) != 1:
        raise ValueError(f"Expected one {name}")
    return items[0]


def named(items, name):
    if not isinstance(items, dict) or len(items) != 1:
        raise ValueError(f"Expected one {name}")
    key, value = next(iter(items.items()))
    if (
        not isinstance(key, str)
        or not key.isidentifier()
        or not key[0].isalpha()
        or not key.isascii()
    ):
        raise ValueError(f"Invalid {name} name")
    return key, value


@dataclass
class Feature:
    name: str
    type: str
    values: dict
    group: str | None
    shape: tuple[int, ...]

    @classmethod
    def from_spec(cls, spec):
        fields(spec, "name type values group")
        name, values = spec["name"], spec.get("values")
        kind = spec.get("type", "categorical")
        shape = ()
        if not isinstance(name, str) or not name:
            raise ValueError("Missing column name")
        if kind == "categorical":
            if isinstance(values, str) and re.fullmatch(r"0\.\.\d+", values):
                last = int(values[3:])
                if last > 65535:
                    raise ValueError("Category range too large")
                values = list(range(last + 1))
            if isinstance(values, list):
                encoded = {value: i for i, value in enumerate(values)}
                if len(encoded) != len(values):
                    raise ValueError(f"Duplicate values for {name}")
                values = encoded
            if (
                not isinstance(values, dict)
                or not values
                or len(set(values.values())) != len(values)
                or any(type(i) is not int for i in values.values())
            ):
                raise ValueError(f"Expected unique category codes for {name}")
            # Distinct integer codes must stay distinct in the feature matrix.
            with np.errstate(over="ignore"):
                for code in values.values():
                    encoded = np.float32(code)
                    if not np.isfinite(encoded) or int(encoded) != code:
                        raise ValueError(
                            f"Category code for {name} is not exactly representable in float32"
                        )
        elif values is not None:
            raise ValueError(f"Unexpected values for {name}")
        elif kind not in ("int", "float"):
            tensor = re.fullmatch(r"tensor2d\((\d+),\s*(\d+)\)", kind)
            if not tensor or min(map(int, tensor.groups())) <= 0:
                raise ValueError(f"Unsupported type for {name}")
            shape = tuple(map(int, tensor.groups()))
        return cls(name, kind, values or {}, spec.get("group"), shape)

    def encode(self, data):
        if self.name not in data:
            raise ValueError(f"Missing column {self.name}")
        raw = np.asarray(data[self.name])
        if self.shape and raw.ndim == 1:
            raw = np.stack(raw)
        if raw.ndim == 0 or raw.shape[1:] != self.shape or not len(raw):
            raise ValueError(f"Invalid shape for {self.name}")
        if self.values:
            raw = pd.Series(raw).map(self.values).to_numpy()
        values = np.asarray(raw, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Unknown category or non-finite value in {self.name}")
        if self.type == "int" and (values != np.trunc(values)).any():
            raise ValueError(f"Expected integers in {self.name}")
        return values.reshape(len(raw), -1)


@dataclass
class Dataset:
    name: str
    instances: list[str]
    features: list[Feature]
    target: Feature

    @classmethod
    def from_spec(cls, spec):
        name, data = named(spec, "dataset")
        fields(data, "instances instance_name features targets target")
        if (
            "instances" in data
            and "instance_name" in data
            or "targets" in data
            and "target" in data
        ):
            raise ValueError("Duplicate dataset declarations")
        instances = data.get("instances", [data.get("instance_name")])
        if (
            not isinstance(instances, list)
            or len(instances) not in (1, 2)
            or not all(isinstance(s, str) and s.isidentifier() for s in instances)
            or len(set(instances)) != len(instances)
            or name in instances
        ):
            raise ValueError("Expected one or two distinct instance names")
        target = Feature.from_spec(
            one(data.get("targets", [data.get("target")]), "target")
        )
        features = [Feature.from_spec(f) for f in data["features"]]
        if (
            not features
            or len({f.name for f in features + [target]}) != len(features) + 1
        ):
            raise ValueError("Expected distinct features and target")
        if len(target.values) < 2 or set(target.values.values()) != set(
            range(len(target.values))
        ):
            raise ValueError("Target values must encode consecutive classes from zero")
        return cls(name, instances, features, target)


@dataclass
class Optimization:
    epochs: int = 10
    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 128
    seed: int = 0

    def __post_init__(self):
        if self.optimizer not in ("sgd", "adam"):
            raise ValueError("Expected optimizer adam or sgd")
        if any(type(n) is not int or n <= 0 for n in (self.epochs, self.batch_size)):
            raise ValueError("Expected positive integer epochs and batch size")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("Invalid seed")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Invalid learning rate")
