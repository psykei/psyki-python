<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/psykei/psyki-python/main/.img/logo-wide-dark.svg">
    <img src="https://raw.githubusercontent.com/psykei/psyki-python/main/.img/logo-wide.svg" alt="PSyKI" width="301">
  </picture>
</h1>

<h2 align="center">Platform for Symbolic Knowledge Injection</h2>

[![PyPI version](https://badge.fury.io/py/psyki.svg)](https://badge.fury.io/py/psyki)
[![Test](https://github.com/psykei/psyki-python/actions/workflows/check.yml/badge.svg?event=push)](https://github.com/psykei/psyki-python/actions/workflows/check.yml)
[![Codecov](https://img.shields.io/codecov/c/github/psykei/psyki-python)](https://codecov.io/gh/psykei/psyki-python)
[![Release](https://github.com/psykei/psyki-python/actions/workflows/deploy.yml/badge.svg?event=push)](https://github.com/psykei/psyki-python/actions/workflows/deploy.yml)
[![Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/StandWithUkraine.svg)](https://stand-with-ukraine.pp.ua)

**Teach a Keras model what you already know.** PSyKI (Platform for Symbolic Knowledge Injection) turns domain rules into neural network components or training penalties. You can also enforce a hierarchy of output labels and measure how a fairness penalty affects predictions.

[Interactive demo](https://psykei.github.io/psyki-python/) · [Fairness example](https://github.com/psykei/psyki-python/blob/main/examples/fauci_fairness.py) · [Research guide](https://github.com/psykei/psyki-python/blob/main/RESEARCH.md) · [Cite PSyKI](https://github.com/psykei/psyki-python/blob/main/CITATION.md) · [Issues](https://github.com/psykei/psyki-python/issues)

## Install

Use **Python 3.11 or 3.12** in a virtual environment and **JDK 17** for the [tuProlog bridge](https://github.com/tuProlog/2ppy). Set `JAVA_HOME` to the JDK directory before starting Python.

```bash
python -m pip install "psyki==0.6.0"
```

This release uses TensorFlow 2.21 and Keras 3. See [pyproject.toml](https://github.com/psykei/psyki-python/blob/main/pyproject.toml) for dependency ranges.

## Inject your first rule

Suppose a reading of 2 or higher should be classified as `high`. Write the rule in Prolog, give each class its output index, then inject the rule with **KINS**.

```python
import pandas as pd
from tensorflow import keras
from psyki.logic import Theory
from psyki.ski import Injector

keras.utils.set_random_seed(42)
data = pd.DataFrame({"X": [0., 1., 2., 3.], "label": [0, 0, 1, 1]})
rules = Theory("label(X, high) :- X >= 2.", data, {"low": 0, "high": 1})

inputs = keras.Input(shape=(1,))
base = keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(inputs))
model = Injector.kins(base).inject(rules)
model.compile(optimizer=keras.optimizers.Adam(0.05), loss="sparse_categorical_crossentropy")
x = data[["X"]].to_numpy()
for _ in range(50):
    model.train_on_batch(x, data.label.to_numpy())
print(model(x).numpy().argmax(axis=1))
```

This prints `[0 0 1 1]` on the four training examples. The last column of `data` holds the target. The feature column `X` matches the variable in the rule. KINS adds a signal the network can learn to use, so the example demonstrates the API without guaranteeing that future predictions will obey the rule.

## Choose a rule language

Use the Prolog dialect above for input rules. For relationships between output labels, [propositional logic](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#propositional-rules) is enough. Here a cat or a dog must also be a pet.

```python
from psyki.logic import Theory

labels = {"cat": 0, "dog": 1, "pet": 2}
rules = Theory.from_propositional("cat -> pet\ndog -> pet", labels)
```

Use [SKI-lang](https://github.com/psykei/psyki-python/blob/main/wiki/skilang.md) to describe features, dense neural layers and training objectives in YAML. This excerpt from the [complete example](https://github.com/psykei/psyki-python/blob/main/wiki/fairness_constraints.md#ski-lang-example) combines supervision, a statistical parity threshold and a goal of maximizing a symmetric disparate impact score.

```yaml
constraints:
  - always: over50k(adult.features) == adult.income
    weight: 4
  - global: SP(adult.race, over50k(adult.features)) <= 0.1
    weight: 2
  - global: DI(adult.race, over50k(adult.features))
    goal: maximize
```

The SP term penalizes gaps above 0.1 between the highest and lowest mean predicted probabilities in each batch. These are soft objectives. Evaluate group outcomes again on held-out data. The [Python API](https://github.com/psykei/psyki-python/blob/main/wiki/fairness_constraints.md) also supports DP and equalized odds, upper and lower bounds, continuous attributes and explicit reference groups for SP.

## Choose a method

| What you want to do | Start with | What to check |
| --- | --- | --- |
| Add rule signals to an existing network | `Injector.kins` | Use a single chain of layers and choose the injection layer. |
| Build a network from rules | `Injector.kbann` | Set the initial weight strength with `omega`. |
| Adjust outputs during training | `Injector.kill` | Call `remove_constraints()` to evaluate or save the trained base model. |
| Penalize violations among multiple labels | [Semantic Loss](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#semantic-loss) | Use sigmoid outputs and at most 12 distinct labels in the rules. |
| Enforce child-to-parent implications | [Max Constraint](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#max-constraint-module-and-loss) | Use an acyclic hierarchy and a common decision threshold. |
| Reduce group disparity in a binary classifier | [FaUCI](https://github.com/psykei/psyki-python/blob/main/wiki/fauci.md) | Train the model returned by `create_fauci_network`. |

## Compare accuracy and group disparity

Run [the offline FaUCI example](https://github.com/psykei/psyki-python/blob/main/examples/fauci_fairness.py) from a checkout. It trains two independent classifiers with identical initial weights and 800 synthetic examples. Group membership influences the labels by design.

```bash
python examples/fauci_fairness.py
```

One run on 100 held-out examples per group gave the following results at a decision threshold of 0.5.

| Model | Accuracy | Group 0 positive rate | Group 1 positive rate | Disparity |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 90.5% | 34% | 65% | 0.155 |
| FaUCI (`lambda_value=0.6`) | 73.5% | 52% | 45% | 0.035 |

Here `demographic_parity` measures the average absolute distance of each group's positive rate from the overall rate. The penalty reduced that distance at a cost of 17 percentage points in accuracy. A single metric on synthetic data cannot establish fairness in practice.

## Research and development

The [research guide](https://github.com/psykei/psyki-python/blob/main/RESEARCH.md) connects algorithms to experiments and explains how to compare data efficiency, latency, energy and model cost. To extract rules from a trained model, see [PSyKE](https://psykei.github.io/psyke-python/).

From a checkout, download the UCI datasets once and run the test suite.

```bash
python -m pip install -e ".[test]"
python -m test.resources.data
python -m pytest
python -m black --check psyki
```

Use a `feature/` branch and [Conventional Commits](https://www.conventionalcommits.org/). Include a reproducible example and tests with your pull request.
