# Injecting constraints on output labels

Use these injectors when a prediction can have several labels and you know
relationships between them. Each predicate names a column of the model output.
For instance, `pet(X) :- cat(X).` says that every example labelled as a cat must
also be labelled as a pet. It leaves open whether other examples are pets.

Both injectors accept a built, cloneable Keras model with one input tensor and
one output tensor of shape `(batch, labels)`. Use a separate sigmoid for each
label. A softmax makes the labels compete for unit probability mass, which
conflicts with the child and parent being true together.

```python
import numpy as np
import pandas as pd
from tensorflow import keras
from psyki.logic import Theory
from psyki.ski import Injector

keras.utils.set_random_seed(7)
x = np.array([[1, 0], [0, 1], [0, 0]], dtype="float32")
y = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0]], dtype="float32")
labels = {"cat": 0, "dog": 1, "pet": 2}
rules = Theory(
    "pet(X) :- cat(X). pet(X) :- dog(X).",
    pd.DataFrame(),
    class_mapping=labels,
)
base = keras.Sequential([keras.Input((2,)), keras.layers.Dense(3, activation="sigmoid")])
```

The explicit mapping fixes the correspondence between labels and columns.
Here the empty DataFrame is sufficient because the rules mention only outputs.
Each call to `inject` copies the current weights and returns an independent
Keras model. To restore a saved `.keras` model in a new process, import
`psyki.ski.output_constraints` before calling `keras.models.load_model` so
Keras can find the registered layers and loss.

## Propositional rules

With the same output mapping, write one formula per line. This parser uses the
existing PSyKI logical representation and does not start the Prolog parser.

```python
rules = Theory.from_propositional("cat -> pet\ndog -> pet", labels)
coherent = Injector.max_constraint(base).inject(rules)
exclusive = Theory.from_propositional("(cat | dog) -> pet\n!(cat & dog)", labels)
soft = Injector.semantic_loss(base, weight=0.2).inject(exclusive)
```

All lines must hold together. Operators in decreasing order of precedence
are `!` (negation), `&`, `|` and `->` (right-associative implication). Parentheses
override precedence. Use identifiers from the class mapping and at most
256 tokens per line. For Max Constraint, use only child-to-parent implications.
For statistics over groups of examples, use [SKI-lang](skilang.md).

## Semantic loss

Choose this method for soft constraints. It adds a scalar penalty through
`Layer.add_loss`. Training and evaluation include the penalty. The layer
returns the original probabilities, so violations can still occur.

```python
soft = Injector.semantic_loss(base, weight=0.2).inject(rules)
soft.compile(optimizer="adam", loss="binary_crossentropy")
soft.train_on_batch(x, y)
```

For each example PSyKI treats the outputs as independent Bernoulli parameters
and computes the probability that **all** rules hold. In the example, this is
`p_pet + (1 - p_pet) * (1 - p_cat) * (1 - p_dog)`. Shared labels and repeated
rules are counted once. The penalty is the batch mean of the negative natural
logarithm of this probability multiplied by the non-negative weight. For a
finite cost at probability zero the implementation smooths the probability
`p` to `p + epsilon * (1 - p)` with the Keras epsilon.

The body supports Boolean constants, conjunction, disjunction and classical
negation. A head of `false` forbids the body. In such denials use `X` as the
example variable. For instance, to require exactly one of two labels use the
following pair of denials.

```prolog
false :- cat(X), dog(X).
false :- \+ (cat(X) ; dog(X)).
```

These are propositional constraints on each row. PSyKI evaluates implications
directly and interprets `\+` as Boolean complementation. The compiler rejects
an inconsistent theory and limits the truth table to 12 **referenced** labels
(4,096 assignments), even if the classifier has many more outputs. Runtime
and memory grow exponentially in the number of referenced labels.

The objective follows Definition 1 and Section 4.1 of Xu et al.,
[A Semantic Loss Function for Deep Learning with Symbolic Knowledge](https://proceedings.mlr.press/v80/xu18h.html)
(ICML 2018). This implementation uses a bounded truth table and exact
marginalization before smoothing.

## Max constraint module and loss

Choose this method to guarantee a label hierarchy at any shared decision
threshold. Every rule must have the form `parent(X) :- child(X).`
Multiple parents are allowed. Cycles are rejected. Each output is the maximum
of its own score and those of all descendants, including indirect descendants.
A higher parent score is preserved.

For a trained classifier, `Injector.max_constraint(base).inject(rules)` is
sufficient to obtain coherent predictions. For training with the paper's
max constraint loss, compile the **original model** first. The loss needs the
individual scores before the maximum operation. For positive targets, it
allows only true descendants to supply evidence. For negative targets it
uses all descendants. The reduction averages binary cross-entropy over labels
and examples.

```python
hierarchy = Injector.max_constraint(base)
base.compile(optimizer="adam", loss=hierarchy.loss(rules))
base.train_on_batch(x, y)
coherent = hierarchy.inject(rules)
scores = coherent(x).numpy()
assert (scores[:, 2] >= scores[:, :2].max(axis=1)).all()
```

Use binary, hierarchy-consistent targets and a common threshold across labels.
The layer stores ancestor–descendant pairs, which can be quadratic in the
number of labels for a chain. The loss and module follow Sections 4 and 5.1
of Giunchiglia and Lukasiewicz,
[Coherent Hierarchical Multi-Label Classification Networks](https://proceedings.neurips.cc/paper/2020/hash/6dd4e10e3296fa63738371ec0d5df818-Abstract.html)
(NeurIPS 2020).
