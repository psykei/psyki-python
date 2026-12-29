# SKI-lang in PSyKI

A YAML specification defines the data schema, a neural classifier, the training settings and the constraints that guide learning. PSyKI runs a subset of [Matteini et al., ANSyA 2025, §§3–4](https://ceur-ws.org/Vol-4125/paper_21.pdf) with Keras. Use it when the knowledge describes training objectives, especially constraints across rows in a batch.

## Train a binary classifier with a fairness threshold

This runnable version of Listing 2 fills in the category list, uses two input features and limits training to two epochs. The six rows illustrate the interface. Use separate training and test rows for an experiment.

```python
import pandas as pd
from psyki import skilang

workflow = skilang.loads("""
data:
  adult:
    instances: [person]
    features:
      - {name: age, type: int}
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
        - {type: dense, size: 128, activation: relu}
        - {type: dense, size: 1, activation: sigmoid}
optimization:
  batch_size: 256
  epochs: 2
  seed: 7
constraints:
  - always: over50k(adult.features) == adult.income
  - global: SP(adult.race, over50k(adult.features)) <= 0.1
""")

rows = pd.DataFrame({
    "age": [20, 33, 40, 25, 30, 42],
    "race": ["White", "Black", "Other", "White", "Black", "Other"],
    "income": ["<=50K", ">50K", ">50K", "<=50K", "<=50K", ">50K"],
})
history = workflow.fit(rows)
print(history.history["loss"])
print(workflow.evaluate(rows))
print(workflow.predict(rows.drop(columns="income")))
```

The first constraint computes binary cross-entropy against the observed labels. The second computes the largest difference between group means of predicted positive-class probabilities. A gap of 0.18 exceeds the threshold by 0.08. Each constraint has default weight 1, so that batch contributes half the cross-entropy plus 0.04. A gap of 0.1 or less adds zero. Weights must be finite and non-negative with positive total. PSyKI divides each by their sum.

A threshold expresses a **training penalty**. Check the actual score on held-out data before drawing conclusions. As in §4 of the paper, global constraints apply to each mini-batch. Groups absent from a batch cannot contribute to the comparison. `evaluate` averages batch objectives by row count. The [fairness guide](fairness_constraints.md) covers the scores SP, DP, DI and EO, reference categories, thresholds and directional goals. For a continuous protected column, add `continuous: true` and optionally `delta: 0.1` alongside `global`.

## Load the three examples

From the repository root, use `skilang.load("test/psyki/skilang/adult.yml")` for the [Adult specification](../test/psyki/skilang/adult.yml). To use the bundled training data, adapt its column names.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from psyki import skilang

examples = Path("test/psyki/skilang")
income = skilang.load(examples / "adult.yml")
adult = pd.read_csv("test/resources/data/cache/adult.data.csv", nrows=512)
income.fit(adult.rename(columns={"Age": "age", "Ethnicity": "race"}))

digits = skilang.load(examples / "mnist.yml")
digits.fit({"image": np.zeros((2, 28, 28)), "value": [0, 1]})

poker = skilang.load(examples / "poker.yml")
hands = pd.DataFrame(
    [[1, 2, 3, 4, 5, "nothing"], [2, 2, 3, 4, 5, "one_pair"], [1, 1, 2, 2, 5, "two_pairs"]],
    columns=["rank1", "rank2", "rank3", "rank4", "rank5", "Class"],
)
poker.fit(hands)
```

- **[Digit sums, Listing 1](../test/psyki/skilang/mnist.yml)**. The expression `digit(x1) + digit(x2) == x1.value + x2.value` trains on all ordered pairs within a batch, including a row paired with itself. For each pair, the loss is the negative log probability of the observed sum under two independent draws from the predicted class distributions, smoothed with Keras epsilon. For a sum of 1, the probability is `p1(0) * p2(1) + p1(1) * p2(0)`. This extends the published prototype's single-instance implementation. Complexity grows as the square of batch size times the number of classes. Use zero-based numeric labels. The zero images above exercise the API only.
- **[Guarded poker rules, Listing 3](../test/psyki/skilang/poker.yml)**. The paper omits parts of the schema, predictor and rule set. This example restricts the task to three labels and five ranks. `min_repetitions` tests the maximum multiplicity in a group. The supported `sum` comprehension counts unordered pairs of equal values. It can count three equal ranks as three matching pairs. This rule alone cannot identify exact poker classes. Combine earlier predicates with `A(hand) & B(hand)`. For each `if` and `then` rule, cross-entropy against the specified class contributes only on matching rows. The denominator remains the full batch size. Several guards can apply to one row.

## Supported declarations and limits

- Supply one dataset, one categorical target and one dense neural network. `instances` names one row variable, or two for digit sums. The singular forms `instance_name`, `target` and `learnable` in Listing 3 are accepted.
- Input columns can be `int`, `float`, a quoted `'tensor2d(28, 28)'` or categorical. List categories are encoded from zero in declaration order. A mapping assigns explicit integer codes. Codes must be exactly representable in float32 so distinct groups remain distinct. The objective uses float32 even with mixed-precision layers. `0..9` includes both endpoints. Unknown categories, missing columns, non-finite values and incompatible shapes are rejected. Numeric inputs retain their original scale. Clean and scale values before training as appropriate.
- In an `always` or `then` equality, refer to the target column or a declared class. For example, `over50k(adult.features) == '>50K'` specifies a fixed class. Use an unquoted number such as `1` for numeric target classes.
- Use `ordinal` with one sigmoid output for two classes, with the second category positive. Use `ohe` with a softmax output per class for multiclass classification. PSyKI uses the equivalent sparse categorical cross-entropy on integer labels. Dense activations include linear, ReLU, tanh, sigmoid and softmax.
- Optimization defaults are 10 epochs, batch size 128, Adam, learning rate 0.001 and seed 0. SGD is available as `optimizer: sgd`. Layer initializers use local seeds. Rows retain their supplied order, so arrange representative batches before calling `fit`.
- `workflow.transform(rows)` encodes features for the Keras predictor. Save the predictor with `workflow.model.save("income.keras")`. Keep the YAML alongside it to recover the column mapping and training objectives. The saved predictor contains the trained layers only.
- The parser accepts specific formula forms shown here and in the fairness guide. It uses a PyYAML SafeLoader subclass and recognizes expressions without executing Python. Unsupported declarations fail at load time. Read data explicitly into a DataFrame or a mapping of column arrays. YAML cannot request files, downloads, archive extraction, plugins or arbitrary functions.
- This frontend supports guided learning. Use the existing [PSyKI injectors](../README.md) for network structuring and [output-label constraints](output_constraints.md) for propositional implications.

## Sources and adaptations

The three examples adapt Listings 1–3 of [Matteini, Ciatto, Magnini, Kuru, Aydoğan and Omicini, 2025](https://ceur-ws.org/Vol-4125/paper_21.pdf), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The schema, optimization defaults, weighted constraint representation and Adult categories adapt [gciatto/skilang at 5a1e455](https://github.com/gciatto/skilang/tree/5a1e455b92ef316b4c3a99429f8bc6f1d21d87c1) under [Apache 2.0](../LICENSE). The PSyKI implementation targets the paper's YAML dialect. The upstream PyTorch project's alternative layer descriptions and data-loading directives require conversion.
