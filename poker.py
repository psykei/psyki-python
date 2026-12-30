"""One poker rule in two PSyKI injectors. Run with Python 3.11 or 3.12."""

import pandas as pd
from tensorflow import keras
from psyki.logic import Theory
from psyki.ski import Injector

keras.utils.set_random_seed(17)

# Suit columns from UCI Poker Hand training rows 923, 11, 74 and 12.
# R. Cattral & F. Oppacher, https://doi.org/10.24432/C5KW38 (CC BY 4.0).
# The new binary label means all suits match, including straight flushes.
data = pd.DataFrame(
    [[1, 1, 1, 1, 1, 1], [1, 2, 3, 1, 2, 0], [4, 4, 4, 4, 4, 1], [2, 2, 4, 2, 4, 0]],
    columns=["S1", "S2", "S3", "S4", "S5", "same_suit"],
)
rules = Theory(
    r"""
    flush(A,B,C,D,E) :- A = B, A = C, A = D, A = E.
    hand(S1,S2,S3,S4,S5,same) :- flush(S1,S2,S3,S4,S5).
    hand(S1,S2,S3,S4,S5,mixed) :- \+ flush(S1,S2,S3,S4,S5).
    """,
    data,
    {"mixed": 0, "same": 1},
)
inputs = keras.Input(shape=(5,))
hidden = keras.layers.Dense(8, activation="relu")(inputs)
base = keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(hidden))

structured = Injector.kins(base).inject(rules)
guided = Injector.kill(base, formula="additive").inject(rules)

x = data.iloc[:, :5].to_numpy(dtype="float32")
y = keras.utils.to_categorical(data.same_suit, 2)
# First hand, before any training. All five suits match.
# The mixed-suit score receives the penalty. The same-suit score stays put.
scores = base(x[:1]).numpy()[0]
adjusted = guided(x[:1]).numpy()[0]
print("Class order", ["mixed", "same"])
print("Base probabilities", scores.round(5))
print("Added penalty", (adjusted - scores).round(5))
print("KILL training scores", adjusted.round(5))

for model in (structured, guided):
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    model.train_on_batch(x, y)

# Inspect the graph after a single training step, without ranking the models.
plain = guided.remove_constraints()
print("Base hidden inputs", base.layers[1].input.shape[-1])
print("KINS hidden inputs", structured.layers[-2].input.shape[-1])
print("KILL output layer", type(guided.layers[-1]).__name__)
print("After removal", type(plain.layers[-1]).__name__)
