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

[Interactive demo](https://psykei.github.io/psyki-python/) · [Fairness example](https://github.com/psykei/psyki-python/blob/main/examples/fauci_fairness.py) · [Publications](https://psykei.github.io/psyki-python/#publications) · [Research guide](https://github.com/psykei/psyki-python/blob/main/RESEARCH.md) · [Cite PSyKI](https://github.com/psykei/psyki-python/blob/main/CITATION.md) · [Issues](https://github.com/psykei/psyki-python/issues)

## Install

Use **Python 3.11 or 3.12** in a virtual environment and **JDK 17** for the [tuProlog bridge](https://github.com/tuProlog/2ppy). Set `JAVA_HOME` to the JDK directory before starting Python.

```bash
python -m pip install psyki==0.7.0
```

PSyKI includes SKI-lang and uses TensorFlow 2.22.x and Keras 3. See [pyproject.toml](https://github.com/psykei/psyki-python/blob/main/pyproject.toml) for the supported dependency ranges.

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

Use the Prolog dialect above for input rules. For relationships between output labels, [propositional logic](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#propositional-rules) is enough. For a multi-label poker model, a full house contains both a pair and three of a kind.

```python
from psyki.logic import Theory

labels = {"full_house": 0, "has_pair": 1, "has_triple": 2}
rules = Theory.from_propositional("full_house -> has_pair\nfull_house -> has_triple", labels)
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
| Add rule penalties during training | `Injector.kill` | Call `remove_constraints()` to evaluate or save the trained base model. |
| Penalize violations among multiple labels | [Semantic Loss](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#semantic-loss) | Use sigmoid outputs and at most 12 distinct labels in the rules. |
| Enforce child-to-parent implications | [Max Constraint](https://github.com/psykei/psyki-python/blob/main/wiki/output_constraints.md#max-constraint-module-and-loss) | Use an acyclic hierarchy and a common decision threshold. |
| Reduce group disparity in a binary classifier | [FaUCI](https://github.com/psykei/psyki-python/blob/main/wiki/fauci.md) | Train the model returned by `create_fauci_network`. |

### Training with KILL

Starting with 0.7.0, `Injector.kill(base)` adds the rule cost to each class score during training. For a softmax model with binary rule conditions, a violated rule doubles the corresponding score seen by the loss. Satisfied rules leave their scores unchanged. To reproduce the 0.6.0 multiplier, use `Injector.kill(base, formula="legacy")`.

[Compare poker hands](https://psykei.github.io/psyki-python/#demo) · [Check the formula and assumptions](https://github.com/psykei/psyki-python/blob/main/RESEARCH.md#kill-training-scores)

## Explore the FaUCI trade-off on Adult

[Try the interactive demo](https://psykei.github.io/psyki-python/#adult-demo) or [reproduce the experiment](https://github.com/psykei/psyki-python/blob/main/examples/README.md). On [UCI Adult](https://doi.org/10.24432/C5XW20), the model predicts whether annual income exceeds $50,000. FaUCI adds a penalty for disparities in mean predicted probabilities across the dataset's two recorded sex categories.

We trained 10 configurations with three seeds each. Five configurations were Pareto optimal on validation data. We chose the lowest decision DP among those with at least 80% accuracy and within two percentage points of the strongest unconstrained baseline. The official test set stayed separate until selection.

| Mean on 16,281 test rows | Accuracy | Decision DP ↓ | Positive rate, Female | Positive rate, Male | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline · width 64, λ = 0 | 85.69% | 0.09416 | 8.39% | 27.23% | 0.679 |
| FaUCI · width 64, λ = 0.50 | **83.99%** | **0.00987** | 16.39% | 18.37% | 0.612 |

At a 0.5 threshold, PSyKI's decision DP averages the absolute deviations of the two groups' positive rates from the overall rate. With two groups this equals half their absolute gap. That gap fell from 18.83 to 1.97 percentage points. Accuracy fell by 1.70 points and F1 also declined. This comparison concerns one metric, dataset and split.

Run the following command from a checkout after installation. The script downloads the original UCI files if the local cache is absent. The [saved report](https://github.com/psykei/psyki-python/blob/main/examples/adult_pareto.json) includes individual runs and standard deviations.

```bash
python examples/fauci_fairness.py --output my_results.json
```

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
