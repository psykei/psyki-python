"""Check the published Adult experiment without downloading data or retraining."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from examples import fauci_fairness as experiment

RESULT = Path(experiment.__file__).with_name("adult_pareto.json")


def test_recorded_adult_frontier_and_selection():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    rows = result["validation"]
    assert [(r["width"], r["lambda"]) for r in rows] == list(
        product(experiment.WIDTHS, experiment.LAMBDAS)
    )
    frontier = {r["id"] for r in rows if r["pareto"]}
    assert experiment.select(rows) == result["selection"]
    assert frontier == {r["id"] for r in rows if r["pareto"]}
    assert result["selection"]["selected"] in frontier
    assert {r["id"] for r in result["test"]} == frontier | {
        result["selection"]["baseline"]
    }


def test_recorded_adult_metrics():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        for row in result[split]:
            assert [r["seed"] for r in row["runs"]] == list(experiment.SEEDS)
            for run in row["runs"]:
                assert run["gap"] == pytest.approx(
                    abs(run["female_rate"] - run["male_rate"])
                )
                assert run["dp"] == pytest.approx(run["gap"] / 2)
            for metric, mean in row["mean"].items():
                values = [r[metric] for r in row["runs"]]
                assert np.mean(values) == pytest.approx(mean)
                assert np.std(values, ddof=1) == pytest.approx(row["std"][metric])
