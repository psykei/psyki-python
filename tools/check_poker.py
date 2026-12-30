"""Check the published benchmark without installing the ML stack or retraining."""

import csv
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
assert example in [unescape(block) for block in re.findall(r"<code>(.*?)</code>", html, re.S)]
assert 'formula="additive"' in example
assert html.count("psyki==" + meta["versions"]["psyki"]) == 2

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

# Keep the guide's selection and rare-class claims tied to the measured runs.
assert any(h["kill"]["predicted"] == h["actual"] != h["baseline"]["predicted"] for h in hands)
assert any(h["baseline"]["predicted"] == h["actual"] != h["kill"]["predicted"] for h in hands)
assert models["kill"]["runs"][2]["recall"][7] == 0
assert meta["support"][5] == 1996
assert all(models[m]["mean"]["recall"][5] == 0 for m in ("kill", "baseline"))
assert models["kins"]["mean"]["accuracy"] == 1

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
