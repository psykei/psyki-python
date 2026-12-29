# FaUCI with Keras

[FaUCI](https://ceur-ws.org/Vol-3808/paper8.pdf) estimates group disparities on the current mini-batch and adds a penalty during training. Use a built Keras classifier with a single matrix input and one positive-class probability per row. Supply binary labels and the index of the protected column **after** preprocessing.

```python
import numpy as np
from tensorflow import keras

from psyki.fairness import demographic_parity
from psyki.fairness.fauci import create_fauci_network

keras.utils.set_random_seed(17)
x = np.array([[0, 0], [1, 0], [1, 1], [2, 1]], dtype="float32")
y = np.array([0, 0, 1, 1], dtype="float32")
base = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1, activation="sigmoid")])
fair = create_fauci_network(
    base,
    protected_attribute=1,
    type_protected_attribute="discrete",
    fairness_metric="demographic_parity",
    lambda_value=0.25,
)
fair.fit(x, y, batch_size=4, epochs=2, shuffle=False, verbose=0)
print(demographic_parity(x[:, 1], fair(x).numpy()))
```

Train the returned model. It shares the classifier's weights and has its own compile settings. To compare with an unmodified baseline, train an independent model initialised with the same weights. For evaluation use held-out data, report predictive performance and group sizes, and compute the metric on the entire evaluation set. Small batches can miss groups or classes.

## Objective and conventions

PSyKI keeps its mixing parameter in `[0, 1]`. With `a = lambda_value` the objective is `(1 - a) * binary_crossentropy + a * penalty`, plus model regularizers. For `a < 1` and no other regularizers this is proportional to Eq. 12 in the paper with coefficient `a / (1 - a)`. At `a = 1` only the penalty and regularizers remain. Sample weights scale prediction errors individually and the batch penalty by their mean. Every row still contributes to the group statistics.

| Metric name | NumPy score | Training penalty |
| --- | --- | --- |
| `demographic_parity` | Average absolute deviation from the overall positive rate | Score |
| `disparate_impact` | Average smaller-to-larger ratio of group and complement positive rates | One minus the score |
| `equalized_odds` | Sum of deviations conditional on each true label, weighted by group as in Algorithm 3 | Score |

Discrete groups receive equal weights by default. The standalone metrics also support frequency weights and normalised complements of the frequencies. Continuous attributes use frequency-weighted bins spanning the observed range. TensorFlow and NumPy now both default to a width of 1% of the range, with the maximum included in the final bin.

When all rows belong to one group, there is no comparison and the penalty is zero. Two zero rates also give zero impact penalty. A missing group-label combination adds zero to equalized odds. These conventions keep gradients finite when evidence is missing. A neutral penalty alone cannot establish fairness.

## Migration notes

Keras 3 evaluates the penalty in `compute_loss` using real batch tensors. No global TensorFlow mode switch is needed. Save the returned model in the `.keras` format and import `psyki.fairness.fauci` before loading in a fresh process. Corrected group weights, zero rates, bin endpoints and equalized-odds aggregation can change results from earlier PSyKI releases. Recompute baselines when comparing runs.
