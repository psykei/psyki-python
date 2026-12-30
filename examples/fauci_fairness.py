"""Reproduce the Adult validation frontier and held-out FaUCI comparison."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras

from psyki.fairness import demographic_parity
from psyki.fairness.fauci import create_fauci_network

UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
SHA256 = {
    "adult.data": "e79308ee8c53e6acfb1f74e63ed2d934287e76dcd22e6064f22156b3280b9105",
    "adult.test": "cc8cfe0b4431a52f4a47a89d976281da3993f5dddddc354eacd5810cfefaba67",
}
COLUMNS = """Age WorkClass Fnlwgt Education EducationNumeric MaritalStatus Occupation
Relationship Ethnicity Sex CapitalGain CapitalLoss HoursPerWeek NativeCountry income""".split()
NUMERIC = [
    "Age",
    "Fnlwgt",
    "EducationNumeric",
    "CapitalGain",
    "CapitalLoss",
    "HoursPerWeek",
]
CATEGORICAL = [
    "WorkClass",
    "MaritalStatus",
    "Occupation",
    "Relationship",
    "Ethnicity",
    "NativeCountry",
]
SPLIT_SEED = 17
SEEDS = (17, 29, 43)
WIDTHS = (32, 64)
LAMBDAS = (0.0, 0.10, 0.20, 0.35, 0.50)
EPOCHS = 8
BATCH_SIZE = 512
THRESHOLD = 0.5
MIN_ACCURACY = 0.80
MAX_ACCURACY_LOSS = 0.02


def load_adult(cache, name):
    """Read PSyKI's cached CSV or retrieve the same records directly from UCI."""
    path = cache / f"{name}.csv"
    if path.is_file():
        frame = pd.read_csv(path)
    else:
        with urlopen(UCI + name, timeout=60) as source:
            frame = pd.read_csv(
                source,
                names=COLUMNS,
                skipinitialspace=True,
                skiprows=int(name == "adult.test"),
            )
    csv = frame.to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(csv).hexdigest() != SHA256[name]:
        raise ValueError(f"{name} differs from the reference UCI Adult data")
    frame["income"] = frame["income"].str.rstrip(".").eq(">50K").astype("float32")
    frame["Sex"] = frame["Sex"].map({"Female": 0, "Male": 1})
    return frame


def preprocessing(train):
    # The protected attribute remains a single unscaled input in column zero.
    return ColumnTransformer(
        [
            ("protected", "passthrough", ["Sex"]),
            ("numeric", StandardScaler(), NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    ).fit(train)


def transform(encoder, frame):
    return encoder.transform(frame).astype("float32"), frame["income"].to_numpy()


def classifier(n_features, width):
    return keras.Sequential(
        [
            keras.Input((n_features,)),
            keras.layers.Dense(width, activation="relu"),
            keras.layers.Dense(width, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def train_model(train, width, mix, seed):
    x, y = train
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    base = classifier(x.shape[1], width)
    model = create_fauci_network(base, 0, "discrete", "demographic_parity", mix)
    # Pair model initialization and batch order across penalty strengths.
    order = np.random.default_rng(seed).permutation(len(y))
    model.fit(
        x[order],
        y[order],
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        verbose=0,
    )
    return model


def measure(model, split):
    x, y = split
    scores = model(x, training=False).numpy().ravel()
    decisions = scores >= THRESHOLD
    groups = x[:, 0]
    female, male = (float(decisions[groups == g].mean()) for g in (0, 1))
    return {
        "accuracy": float(np.mean(y == decisions)),
        "dp": demographic_parity(groups, decisions),
        "gap": abs(female - male),
        "female_rate": female,
        "male_rate": male,
        "score_dp": demographic_parity(groups, scores),
        "f1": float(f1_score(y, decisions)),
    }


def summarize(width, mix, runs):
    metrics = {k: [r[k] for r in runs] for k in runs[0] if k != "seed"}
    return {
        "id": f"w{width}-l{mix:.2f}",
        "width": width,
        "lambda": mix,
        "mean": {k: float(np.mean(values)) for k, values in metrics.items()},
        "std": {k: float(np.std(values, ddof=1)) for k, values in metrics.items()},
        "runs": runs,
    }


def dominates(first, second):
    return (
        first["accuracy"] >= second["accuracy"]
        and first["dp"] <= second["dp"]
        and (first["accuracy"] > second["accuracy"] or first["dp"] < second["dp"])
    )


def select(validation):
    """Freeze model selection before loading any held-out test data."""
    for row in validation:
        row["pareto"] = not any(
            dominates(other["mean"], row["mean"]) for other in validation
        )
    baseline = min(
        (row for row in validation if row["lambda"] == 0),
        key=lambda r: (-r["mean"]["accuracy"], r["mean"]["dp"], r["width"]),
    )
    floor = max(MIN_ACCURACY, baseline["mean"]["accuracy"] - MAX_ACCURACY_LOSS)
    eligible = [r for r in validation if r["pareto"] and r["mean"]["accuracy"] >= floor]
    if not eligible:
        raise ValueError("No validation configuration reached the accuracy floor")
    choice = min(
        eligible,
        key=lambda r: (
            r["mean"]["dp"],
            -r["mean"]["accuracy"],
            r["width"],
            r["lambda"],
        ),
    )
    return {
        "baseline": baseline["id"],
        "selected": choice["id"],
        "accuracy_floor": floor,
        "min_accuracy": MIN_ACCURACY,
        "max_accuracy_loss": MAX_ACCURACY_LOSS,
        "criterion": "Minimum mean validation DP among Pareto points at or above the accuracy floor",
    }


def report(label, row):
    m = row["mean"]
    print(
        f"{label:10} {row['id']}  accuracy {m['accuracy']:.2%}  DP {m['dp']:.4f}  "
        f"gap {m['gap']:.2%}  Female {m['female_rate']:.2%}  Male {m['male_rate']:.2%}",
        flush=True,
    )


def benchmark(cache):
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    official_train = load_adult(cache, "adult.data")
    train, valid = train_test_split(
        official_train,
        test_size=0.2,
        random_state=SPLIT_SEED,
        stratify=official_train[["income", "Sex"]],
    )
    encoder = preprocessing(train)
    training = transform(encoder, train)
    validation = transform(encoder, valid)
    weights = {}
    rows = []
    for width, mix in product(WIDTHS, LAMBDAS):
        runs = []
        for seed in SEEDS:
            model = train_model(training, width, mix, seed)
            runs.append({"seed": seed, **measure(model, validation)})
            weights[width, mix, seed] = model.get_weights()
        row = summarize(width, mix, runs)
        report("Validation", row)
        rows.append(row)

    selection = select(rows)
    print(
        "Selected", selection["selected"], "against", selection["baseline"], flush=True
    )
    test = load_adult(cache, "adult.test")
    held_out = transform(encoder, test)
    results = []
    for row in rows:
        if not row["pareto"] and row["id"] != selection["baseline"]:
            continue
        width, mix = row["width"], row["lambda"]
        model = classifier(training[0].shape[1], width)
        runs = []
        for seed in SEEDS:
            model.set_weights(weights[width, mix, seed])
            runs.append({"seed": seed, **measure(model, held_out)})
        result = summarize(width, mix, runs)
        result["pareto"] = row["pareto"]
        results.append(result)
        report("Test", result)

    metadata = {
        "dataset": "UCI Adult",
        "source": "https://doi.org/10.24432/C5XW20",
        "sha256_csv": SHA256,
        "split_seed": SPLIT_SEED,
        "stratify": ["income", "Sex"],
        "groups": {
            name: {
                "Female": int((frame.Sex == 0).sum()),
                "Male": int((frame.Sex == 1).sum()),
            }
            for name, frame in (("train", train), ("validation", valid), ("test", test))
        },
        "protected": "Sex",
        "decision_threshold": THRESHOLD,
        "seeds": SEEDS,
        "widths": WIDTHS,
        "lambdas": LAMBDAS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in ("psyki", "tensorflow", "keras", "numpy", "pandas", "scikit-learn")
        },
    }
    return {
        "metadata": metadata,
        "validation": rows,
        "selection": selection,
        "test": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("test/resources/data/cache"))
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("adult_pareto.json")
    )
    args = parser.parse_args()
    result = benchmark(args.cache)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved", args.output)


if __name__ == "__main__":
    main()
