"""Reproduce the PSyKI Poker Hand example with Python 3.11 and JDK 17.

Set JAVA_HOME to your JDK. In a fresh virtual environment, run

    python -m pip install psyki==0.7.0 tensorflow==2.22.1 keras==3.16.0 numpy==2.3.5 pandas==3.1.2
    PYTHONHASHSEED=0 python poker_comparison.py

For one matched run of all three methods, add --first-seed. This writes
poker_preview.json separately from the full 30-seed report.

Local files in --resources (default test/resources) take precedence. Missing
files are fetched in memory from UCI and the tagged PSyKI repository.
See the output JSON for the complete run settings and package versions.
Scores can vary across hardware and numerical library builds.

Data by R. Cattral & F. Oppacher, Poker Hand, UCI Machine Learning Repository
https://doi.org/10.24432/C5KW38 (https://creativecommons.org/licenses/by/4.0/).
Training, evaluation and the viewer use the original UCI card order.

Adapted from the WOA 2022 experiment driver at
https://github.com/MatteoMagnini/kill-experiments-woa-2022/tree/bd1da84a38dd936c86618fd7f75cce70f855cbcc
The driver constructs three hidden layers. Use its seed sequence and stopping
rules with matched initial weights, PSyKI 0.7.0 and an extra KINS comparison.
"""

import argparse
import hashlib
import io
import itertools
import json
import platform
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from psyki.logic import Theory
from psyki.ski import Injector

SEEDS = tuple(42 + i * (i + 1) // 2 for i in range(30))
METHODS = ("baseline", "kill", "kins")
EPOCHS, BATCH = 100, 32
CLASSES = [
    "High card",
    "One pair",
    "Two pair",
    "Three of a kind",
    "Straight",
    "Flush",
    "Full house",
    "Four of a kind",
    "Straight flush",
    "Royal flush",
]
PREDICATES = (
    "nothing pair two three straight flush full four straight_flush royal_flush".split()
)
COLUMNS = [f"{c}{i}" for i in range(1, 6) for c in "SR"] + ["class"]
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/poker/"
SOURCES = {
    "data/poker-train.csv": (
        UCI + "poker-hand-training-true.data",
        "865e3ddab86a461d6d556ae339ca0c13b602d8be9088281abe8b2accd75a9f69",
    ),
    "data/poker-test.csv": (
        UCI + "poker-hand-testing.data",
        "4ee9045b4f6abbb0cba4e4bb7895622f764209d27c8be883c0bf70f260f62c9c",
    ),
    "knowledge/poker.pl": (
        "https://raw.githubusercontent.com/psykei/psyki-python/0.7.0/test/resources/knowledge/poker.pl",
        "244fc3ed44849fb138d48fa804e19afbd7c828822983bcadf6b1b1771d60eaa5",
    ),
}


def read(root, name):
    url, digest = SOURCES[name]
    path = root / name
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=120) as response:
            raw = response.read()
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected content in {name}. Verify against {url}")
    return raw


# Independent reference digests from each CSV row's ten input fields in file
# order, packed as little-endian float32. Never include the class label.
INPUT_SHA256 = {
    "train": "6c400cf68fb3bf9b525faccd6a7ad162d56375c0152816f8821efe2f4af63fe4",
    "test": "76644d989dbee10114b9bc2f7c641993c4e718cd61d438dad27677ce28fec3c9",
}


def check_inputs(features, split):
    digest = hashlib.sha256(features.astype("<f4", copy=False).tobytes()).hexdigest()
    if digest != INPUT_SHA256[split]:
        raise ValueError(
            f"{split} inputs differ from the original UCI card order or values"
        )


def load(root, split):
    data = read(root, f"data/poker-{split}.csv")
    frame = pd.read_csv(io.BytesIO(data), names=COLUMNS, header=None, dtype=np.int16)
    # Preserve S1, R1, ..., S5, R5 exactly as dealt, also for the rule inputs.
    features = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    check_inputs(features, split)
    return frame, features


class TrainingStop(keras.callbacks.Callback):
    """Apply the WOA driver criteria to training outputs, including KILL costs."""

    def __init__(self, features, labels):
        super().__init__()
        self.x = features
        self.targets = keras.utils.to_categorical(labels, 10)
        self.best = 0.0
        self.best_epoch = 0
        self.wait = 0
        self.reason = "epoch limit"
        self.selected = EPOCHS

    def on_train_begin(self, logs=None):
        self.weights = self.model.get_weights()

        @tf.function(input_signature=[tf.TensorSpec((None, 10), tf.float32)])
        def score(batch):
            return self.model(batch, training=False)

        self.score = score

    def on_epoch_end(self, epoch, logs=None):
        accuracy = logs["accuracy"]
        if not np.isfinite(accuracy) or not np.isfinite(logs["loss"]):
            raise ValueError("Non-finite training metrics")
        if accuracy > self.best:
            self.best = accuracy
            self.best_epoch = epoch + 1
            self.weights = self.model.get_weights()
            self.wait = 0
        elif accuracy > 0.90:
            self.wait += 1

        # On either stopping condition restore the best training-accuracy weights.
        if self.wait >= 5:
            self.reason = "plateau"
        else:
            outputs = np.concatenate(
                [
                    self.score(self.x[i : i + 4096]).numpy()
                    for i in range(0, len(self.x), 4096)
                ]
            )
            close = np.all(np.abs(outputs - self.targets) <= 0.25, axis=1)
            if close.mean() <= 0.99:
                return
            self.reason = "tolerance"
        self.model.stop_training = True
        self.model.set_weights(self.weights)
        self.selected = self.best_epoch


def train(method, seed, frame, features, rules):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    inputs = keras.Input((10,))
    x = inputs
    for _ in range(3):
        x = keras.layers.Dense(128, activation="relu")(x)
    base = keras.Model(inputs, keras.layers.Dense(10, activation="softmax")(x))
    model = base
    if method != "baseline":
        theory = Theory(rules, frame, dict(zip(PREDICATES, range(10))))
        theory.set_all_formulae_static()
        injector = (
            Injector.kill(base, formula="additive")
            if method == "kill"
            else Injector.kins(base)
        )
        model = injector.inject(theory)

    # Check the inherited weights, including KINS's original dense inputs.
    if method == "kins":
        for original, injected in zip(base.layers[-4:], model.layers[-4:], strict=True):
            for w, v in zip(
                original.get_weights(), injected.get_weights(), strict=True
            ):
                np.testing.assert_array_equal(w, v[: len(w)])
    if method == "kill":
        for w, v in zip(base.get_weights(), model.get_weights(), strict=True):
            np.testing.assert_array_equal(w, v)

    initial = hashlib.sha256(
        b"".join(w.tobytes() for w in base.get_weights())
    ).hexdigest()
    keras.utils.set_random_seed(seed)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False,
        steps_per_execution=16,
    )
    labels = frame["class"].to_numpy(dtype=np.int32)
    stop = TrainingStop(features, labels)
    history = model.fit(
        features,
        labels,
        batch_size=BATCH,
        epochs=EPOCHS,
        shuffle=True,
        verbose=0,
        callbacks=[stop],
    )
    info = dict(
        seed=seed,
        initial_sha256=initial,
        epochs=len(history.epoch),
        selected_epoch=stop.selected,
        stop=stop.reason,
    )
    return (model.remove_constraints() if method == "kill" else model), info


def predict(model, x):
    @tf.function(input_signature=[tf.TensorSpec((None, 10), tf.float32)])
    def score(batch):
        return model(batch, training=False)

    probabilities = np.empty((len(x), 10), dtype=np.float32)
    for i in range(0, len(x), 8192):
        chunk = slice(i, i + 8192)
        probabilities[chunk] = score(x[chunk]).numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    return probabilities


def metrics(y, predictions):
    confusion = np.bincount(10 * y + predictions, minlength=100).reshape(10, 10)
    correct = np.diag(confusion)
    support = confusion.sum(axis=1)
    f1 = 2 * correct / (support + confusion.sum(axis=0))
    return dict(
        accuracy=float(correct.sum() / len(y)),
        macro_f1=float(f1.mean()),
        weighted_f1=float(np.average(f1, weights=support)),
        recall=(correct / support).tolist(),
        confusion=confusion.tolist(),
    )


def summarize(runs):
    summary = {"runs": runs}
    for key, stat in (("mean", np.mean), ("std", np.std)):
        summary[key] = {
            m: stat([run[m] for run in runs], axis=0).tolist()
            for m in ("accuracy", "macro_f1", "weighted_f1", "recall")
        }
    return summary


def examples(frame, scores):
    truth = frame["class"].to_numpy()
    correct = {m: scores[m].argmax(axis=1) == truth for m in METHODS}
    selected = set(range(20))
    for label in range(10):
        selected.update(np.flatnonzero(truth == label)[:3])
    for a, b in itertools.permutations(METHODS, 2):
        selected.update(np.flatnonzero(correct[a] & ~correct[b])[:3])

    hands = []
    for i in sorted(selected):
        hand = dict(
            row=int(i) + 1,
            cards=frame.iloc[i, :-1].to_numpy().reshape(5, 2).tolist(),
            actual=int(truth[i]),
        )
        for method in METHODS:
            p = scores[method][i]
            hand[method] = dict(predicted=int(p.argmax()), scores=p.tolist())
        hands.append(hand)
    return hands


def split_overlap(train, test):
    """Count test rows whose unordered set of cards occurs in training."""

    def hand_keys(frame):
        cards = frame.iloc[:, :-1].to_numpy().reshape(-1, 5, 2)
        card_ids = (cards[:, :, 0] - 1) * 13 + (cards[:, :, 1] - 1)
        return np.bitwise_or.reduce(np.int64(1) << card_ids.astype(np.int64), axis=1)

    repeated = np.isin(hand_keys(test), hand_keys(train))
    return dict(
        description="Rows in the official test split with the same five cards as a training row, ignoring card order. All rows retained for evaluation.",
        rows=int(repeated.sum()),
        by_class=np.bincount(test["class"].to_numpy()[repeated], minlength=10).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, default=Path("test/resources"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--first-seed", action="store_true", help="Only train seed 42")
    options = parser.parse_args()
    seeds = SEEDS[:1] if options.first_seed else SEEDS
    filename = "poker_preview.json" if options.first_seed else "poker_comparison.json"
    output = options.output or Path(__file__).with_name(filename)
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    rules = read(options.resources, "knowledge/poker.pl").decode()
    train_data, x_train = load(options.resources, "train")
    test_data, x_test = load(options.resources, "test")
    truth = test_data["class"].to_numpy()
    runs = {m: [] for m in METHODS}
    sample = {}
    for seed in seeds:
        for method in METHODS:
            print(f"Training {method}, seed {seed}", flush=True)
            model, info = train(method, seed, train_data, x_train, rules)
            probabilities = predict(model, x_test)
            run = metrics(truth, probabilities.argmax(axis=1))
            runs[method].append(dict(**info, parameters=model.count_params(), **run))
            print(json.dumps(runs[method][-1]), flush=True)
            if seed == SEEDS[0]:
                sample[method] = probabilities
            del model, probabilities
    report = make_report(train_data, test_data, runs, sample, seeds)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def make_report(train_data, test_data, runs, sample, seeds):
    truth = test_data["class"].to_numpy()
    for method in METHODS:
        assert [r["seed"] for r in runs[method]] == list(seeds)
        assert (
            metrics(truth, sample[method].argmax(axis=1))["confusion"]
            == runs[method][0]["confusion"]
        )
    for group in zip(*(runs[m] for m in METHODS), strict=True):
        if len({r["initial_sha256"] for r in group}) != 1:
            raise ValueError(f"Initial weights differ for seed {group[0]['seed']}")
    metadata = dict(
        dataset="UCI Poker Hand",
        doi="https://doi.org/10.24432/C5KW38",
        attribution="R. Cattral & F. Oppacher. CC BY 4.0.",
        sources={
            path: dict(url=url, sha256=digest)
            for path, (url, digest) in SOURCES.items()
        },
        seeds=seeds,
        sample_seed=seeds[0],
        input_sha256=INPUT_SHA256,
        classes=CLASSES,
        train_rows=len(train_data),
        test_rows=len(test_data),
        support=np.bincount(truth).tolist(),
        sample_policy="One-based test rows 1–20 plus the first three per true class and the first three where one method is right and another wrong, for each ordered pair when available. Unique rows in file order.",
        cards="UCI order [suit, rank]. Suits 1–4 are hearts, spades, diamonds, clubs. Rank 1 is Ace.",
        preprocessing="Original UCI card order and values. No rank sorting or rescaling.",
        architecture="3 x 128 ReLU, 10 softmax",
        kill_formula="additive",
        injection="KILL adds the rule cost to each output during training. Constraints removed before scoring. KINS static rules joined before the first dense layer.",
        optimizer="Adam",
        learning_rate=0.001,
        loss="sparse_categorical_crossentropy",
        protocol="WOA driver with paired initial weights",
        max_epochs=EPOCHS,
        stopping="WOA training accuracy plateau or output tolerance",
        steps_per_execution=16,
        batch_size=BATCH,
        std="Population standard deviation across seeds",
        confusion="Rows are true labels, columns are predictions. Class indices 0 through 9.",
        python=platform.python_version(),
        machine=platform.machine(),
        versions={
            p: version(p)
            for p in ("psyki", "tensorflow", "keras", "2ppy", "pandas", "numpy")
        },
    )
    metadata["overlap"] = split_overlap(train_data, test_data)
    return dict(
        metadata=metadata,
        models={m: summarize(runs[m]) for m in METHODS},
        hands=examples(test_data, sample),
    )


if __name__ == "__main__":
    main()
