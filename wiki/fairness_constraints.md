# Weighted fairness constraints

Use several fairness objectives on one binary classifier. Each objective names the protected column **after preprocessing**, the score to measure, the direction and a relative weight. The same rules can evaluate a trained model on a held-out set.

## Keras example

```python
import numpy as np
from tensorflow import keras
from psyki.fairness.constraints import FairnessConstraint, create_constrained_network

x = np.array([[0, 20], [1, 25], [2, 45], [0, 50], [1, 55], [2, 60]], dtype="float32")
y = np.array([0, 0, 1, 1, 1, 0], dtype="float32")
base = keras.Sequential([
    keras.Input((2,)),
    keras.layers.Rescaling(1 / 60),
    keras.layers.Dense(1, activation="sigmoid",
                       kernel_initializer=keras.initializers.GlorotUniform(seed=17)),
])
rules = [
    FairnessConstraint("SP", 0, "<=", 0.1, weight=2, reference=0),
    FairnessConstraint("DI", 0, "maximize", weight=1),
    FairnessConstraint("EO", 1, "minimize", continuous=True, delta=0.5),
]
fair = create_constrained_network(base, rules, supervised_weight=4)
fair.fit(x, y, batch_size=6, epochs=3, shuffle=False, verbose=0)
scores = fair(x, training=False)
for rule in rules:
    print(rule.metric, float(rule.score(x, y, scores)))
```

The example prints in-sample scores to illustrate the API. For evaluation, use independent data, check group sizes and report predictive performance too. Train the returned model, which shares weights with `base`. Save with `fair.save("fair.keras")` and import `psyki.fairness.constraints` before loading in a fresh process.

## Interpreting scores and objectives

Scores use positive-class probabilities. Pass binary labels to EO. The default compares all observed categories.

| Function | Score | Direction for greater parity |
| --- | --- | --- |
| `SP(protected, scores)` | Largest difference between group means. With `reference=0`, compare group 0 with all other rows pooled. | Minimize |
| `DP(protected, scores)` | Mean absolute departure of group rates from the overall positive rate | Minimize |
| `DI(protected, scores)` | Mean symmetric ratio of each group rate and its complement's rate | Maximize |
| `EO(protected, labels, scores)` | Sum of group deviations conditional on each true label | Minimize |

SP and DP both assess statistical parity but use different summaries. For two groups with rates 0.2 and 0.8, SP is 0.6 and discrete DP is 0.3. The optional reference reproduces the one-group comparison in [SKI-lang's Adult example](https://github.com/gciatto/skilang/blob/5a1e455b92ef316b4c3a99429f8bc6f1d21d87c1/tests/resources/adult.yml). The standalone function accepts string labels, for example `SP(["A", "B"], [0.2, 0.8], reference="A")`. When creating a `FairnessConstraint` for a numeric model input, use the encoded column value. An absent reference or absent complement gives zero observable gap.

- `"<="` and `">="` charge only the amount by which a threshold is violated. A satisfied constraint has zero penalty.
- `"minimize"` adds the score. `"maximize"` subtracts it, so total loss can be negative. Neither accepts a threshold.
- Each weight is divided by the sum of all weights, including the supervised binary cross-entropy weight. In the example the coefficients are 4/8 for supervision, 2/8 for SP, 1/8 for DI and 1/8 for EO. Layer regularizers are added separately.
- With `continuous=True`, bins span the current batch's observed range. `delta` sets their relative width. Empty bins are ignored and the maximum belongs to the last bin. A reference category is available only for discrete SP.

The implementation reuses [FaUCI](fauci.md) and its [group metric definitions](https://ceur-ws.org/Vol-3808/paper8.pdf). To reproduce a single DP objective with FaUCI mixing coefficient `a`, set `supervised_weight=1-a` and `weight=a`. Maximizing DI differs from minimizing its complement by a constant. These are soft constraints. As in SKI-lang §4, global training objectives use mini-batches. Different batch compositions can change their values. Sample weights scale prediction errors per example and the combined fairness term by their mean, with all rows included in the group statistics.

## SKI-lang example

This small adaptation of Listing 2 uses a named reference category and explicit optimization goals. The category name is mapped to its numeric code by the [SKI-lang frontend](skilang.md).

```python
from psyki import skilang

workflow = skilang.loads("""
data:
  adult:
    instances: [person]
    features:
      - {name: age_fraction, type: float}
      - {name: race, values: [White, Black, Other]}
    targets:
      - {name: income, values: ['<=50K', '>50K']}
learnables:
  over50k:
    inputs: [adult.features]
    outputs:
      - {source: adult.targets, transform: ordinal}
    structure:
      type: neural_network
      layers:
        - {type: dense, size: 1, activation: sigmoid}
optimization:
  batch_size: 256
  epochs: 2
  seed: 17
constraints:
  - always: over50k(adult.features) == adult.income
    weight: 4
  - global: SP(adult.race, over50k(adult.features)) <= 0.1
    reference: White
    weight: 2
  - global: DI(adult.race, over50k(adult.features))
    goal: maximize
  - global: EO(adult.race, adult.income, over50k(adult.features))
    goal: minimize
""")
rows = {
    "age_fraction": [0.20, 0.25, 0.45, 0.50, 0.55, 0.60],
    "race": ["White", "Black", "Other", "White", "Black", "Other"],
    "income": ["<=50K", "<=50K", ">50K", ">50K", ">50K", "<=50K"],
}
workflow.fit(rows)
print(workflow.predict(rows))
```
