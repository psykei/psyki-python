"""Check the published benchmark without installing the ML stack or retraining."""

import csv
import hashlib
import struct
from html import unescape
import json
import re
import sys
from math import isclose
from pathlib import Path
from statistics import mean, pstdev

root = Path(__file__).resolve().parents[1]
report = json.loads((root / "poker_comparison.json").read_text(encoding="utf-8"))
meta = report["metadata"]
hands = report["hands"]
models = report["models"]
classes = range(10)

assert meta["kill_formula"] == "additive"
assert meta["versions"]["psyki"] == "0.7.0"
html = (root / "index.html").read_text(encoding="utf-8")
example = (root / "poker.py").read_text(encoding="utf-8")
assert example in [
    unescape(block) for block in re.findall(r"<code>(.*?)</code>", html, re.S)
]
assert 'formula="additive"' in example
assert html.count("psyki==" + meta["versions"]["psyki"]) == 2

assert meta["seeds"] == [42 + i * (i + 1) // 2 for i in range(30)]
assert meta["sample_seed"] == 42
assert meta["train_rows"] == 25_010
assert meta["batch_size"] == 32 and meta["max_epochs"] == 100
assert meta["loss"] == "sparse_categorical_crossentropy"
assert meta["overlap"]["rows"] == 9_491
assert meta["overlap"]["by_class"][9] == 3
assert "seed 42" in html and "30 runs" in html and "--first-seed" in html
assert sum(meta["support"]) == meta["test_rows"] == 1_000_000
assert len(meta["classes"]) == 10
assert {hand["actual"] for hand in hands} == set(classes)
assert [hand["row"] for hand in hands] == sorted({hand["row"] for hand in hands})
assert set(models) == {"baseline", "kill", "kins"}
starting_weights = [r["initial_sha256"] for r in models["baseline"]["runs"]]
assert len(set(starting_weights)) == len(meta["seeds"])
for name, model in models.items():
    runs = model["runs"]
    assert [run["seed"] for run in runs] == meta["seeds"]
    assert [r["initial_sha256"] for r in runs] == starting_weights
    for run in runs:
        assert run["parameters"] == (38_791 if name == "kins" else 35_722)
        assert 1 <= run["selected_epoch"] <= run["epochs"] <= meta["max_epochs"]
        assert run["stop"] in {"tolerance", "plateau", "epoch limit"}
        if name == "kins":
            assert run["stop"] == "tolerance" and run["epochs"] == 1
        if run["stop"] == "epoch limit":
            assert run["selected_epoch"] == meta["max_epochs"]
        matrix = run["confusion"]
        assert [sum(row) for row in matrix] == meta["support"]
        hits = [matrix[i][i] for i in classes]
        assert isclose(sum(hits) / meta["test_rows"], run["accuracy"])
        f1 = []
        for i in classes:
            assert isclose(hits[i] / meta["support"][i], run["recall"][i])
            predicted = sum(row[i] for row in matrix)
            f1.append(2 * hits[i] / (meta["support"][i] + predicted))
        assert isclose(mean(f1), run["macro_f1"])
        assert isclose(
            sum(v * n for v, n in zip(f1, meta["support"])) / meta["test_rows"],
            run["weighted_f1"],
        )
    for key in ["accuracy", "macro_f1", "weighted_f1"]:
        values = [run[key] for run in runs]
        assert isclose(model["mean"][key], mean(values))
        assert isclose(model["std"][key], pstdev(values), abs_tol=1e-14)
    for i in classes:
        recalls = [run["recall"][i] for run in runs]
        assert isclose(model["mean"]["recall"][i], mean(recalls))
        assert isclose(model["std"]["recall"][i], pstdev(recalls), abs_tol=1e-14)
    for hand in hands:
        scores = hand[name]["scores"]
        assert len(scores) == 10 and all(0 <= score <= 1 for score in scores)
        assert isclose(sum(scores), 1, abs_tol=1e-6)
        assert scores.index(max(scores)) == hand[name]["predicted"]

# Hand links and accompanying descriptions must match the recorded predictions.
linked_rows = [int(i) for i in re.findall(r'data-hand-row="(\d+)"', html)]
assert linked_rows == [161, 44]
by_row = {hand["row"]: hand for hand in hands}
pair, high = (by_row[i] for i in linked_rows)
assert [card[1] for card in pair["cards"]] == [12, 6, 11, 6, 3]
assert pair["kill"]["predicted"] == pair["actual"] == 1
assert pair["baseline"]["predicted"] == 0
assert high["baseline"]["predicted"] == high["actual"] == 0
assert high["kill"]["predicted"] == 1
assert hands[2]["row"] == 3 and [card[1] for card in hands[2]["cards"]] == [
    9,
    6,
    4,
    2,
    9,
]


def verify_input(path, split):
    """Independently reconstruct the matrix digest from the UCI CSV."""
    digest = hashlib.sha256()
    pending = {hand["row"]: hand for hand in hands} if split == "test" else {}
    pairs = adjacent = count = 0
    with path.open(newline="") as stream:
        for count, row in enumerate(csv.reader(stream), 1):
            values = list(map(int, row))
            digest.update(struct.pack("<10f", *values[:-1]))
            if values[-1] == 1:
                pairs += 1
                ranks = values[1:10:2]
                adjacent += any(a == b for a, b in zip(ranks, ranks[1:]))
            if count in pending:
                hand = pending.pop(count)
                assert values[-1] == hand["actual"]
                assert [v for card in hand["cards"] for v in card] == values[:-1]
    assert not pending and count == meta[split + "_rows"]
    assert digest.hexdigest() == meta["input_sha256"][split]
    if split == "test":
        assert (pairs, adjacent) == (422_498, 168_463)
        assert f"{100 * adjacent / pairs:.2f}%" in html


for split, argument in zip(("test", "train"), sys.argv[1:]):
    verify_input(Path(argument), split)
print(
    f"Verified {len(hands)} hands and {len(models)} models across {len(meta['seeds'])} seeds."
)
