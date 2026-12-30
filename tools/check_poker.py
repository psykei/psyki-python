"""Check the published benchmark without installing the ML stack or retraining."""

import csv
import json
import sys
from math import isclose
from pathlib import Path
from statistics import mean

report = json.loads((Path(__file__).resolve().parents[1] / "poker_comparison.json").read_text())
meta = report["metadata"]
hands = report["hands"]
models = report["models"]
classes = range(10)

assert meta["seeds"] == [17, 29, 43] and meta["sample_seed"] == 17
assert sum(meta["support"]) == meta["test_rows"] == 1_000_000
assert len(meta["classes"]) == 10
assert {hand["actual"] for hand in hands} == set(classes)
assert [hand["row"] for hand in hands] == sorted({hand["row"] for hand in hands})
assert set(models) == {"baseline", "kill", "kins"}
for name, model in models.items():
    runs = model["runs"]
    assert [run["seed"] for run in runs] == meta["seeds"]
    for run in runs:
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
    for key in ["accuracy", "macro_f1"]:
        assert isclose(model["mean"][key], mean(run[key] for run in runs))
    for i in classes:
        assert isclose(model["mean"]["recall"][i], mean(run["recall"][i] for run in runs))
    for hand in hands:
        scores = hand[name]["scores"]
        assert len(scores) == 10 and all(0 <= score <= 1 for score in scores)
        assert isclose(sum(scores), 1, abs_tol=1e-6)
        assert scores.index(max(scores)) == hand[name]["predicted"]

# Optionally compare the saved examples to the original UCI file, in one pass.
if len(sys.argv) > 1:
    pending = {hand["row"]: hand for hand in hands}
    with Path(sys.argv[1]).open(newline="") as stream:
        for index, row in enumerate(csv.reader(stream), 1):
            if index in pending:
                hand = pending.pop(index)
                values = [int(value) for value in row]
                assert values[-1] == hand["actual"]
                assert [v for card in hand["cards"] for v in card] == values[:-1]
    assert not pending
print(f"Verified {len(hands)} hands and {len(models)} models across {len(meta['seeds'])} seeds.")
