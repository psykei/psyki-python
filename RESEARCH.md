# PSyKI research guide

[Browse the searchable publication index](https://psykei.github.io/psyki-python/#publications) for PSyKI papers, extensions, documented uses and incoming citations. Each entry links to its source. Citation indexing alone cannot establish that the authors used the software. [Download the current snapshot](https://psykei.github.io/psyki-python/publications.json).

This guide connects selected papers to the Python implementation. References point to full texts or author manuscripts whose relevant sections were consulted. Experiments reported by the authors are distinct from the tests in this repository.

## From rules to a predictor

Magnini, Ciatto and Omicini describe the design in [EXTRAAMAS 2022, §3](https://cris.unibo.it/retrieve/15cc9d77-600d-489b-8482-4fa69a8ad99e/ski-extraamas-2022.pdf). [Theory](psyki/logic/__init__.py) associates parsed clauses with feature positions and output classes. A [fuzzifier](psyki/fuzzifiers/) translates formulae into numerical operations. The [injector](psyki/ski/__init__.py) decides where those operations enter the network. A clause accepted by the parser can still contain constructs unsupported by a particular fuzzifier.

| Approach | What changes | Implication for experiments |
| --- | --- | --- |
| [KINS](psyki/ski/kins/), [CILC 2022, §3](https://ceur-ws.org/Vol-3204/paper_25.pdf) and [Journal of Logic and Computation 2023, §§3–4](https://cris.unibo.it/retrieve/handle/11585/950567/58645b44-04a6-4855-9834-6f5054fd63f3/pre-print.pdf) | Rule modules feed additional signals into the layer selected by `Injector.kins(..., injection_layer=...)`. | Record which rules were trainable. Even with `theory.set_all_formulae_static()`, downstream layers can learn how much to use each signal. |
| [KILL](psyki/ski/kill/), [WOA 2022, poker experiments](https://ceur-ws.org/Vol-3261/paper5.pdf) | A final layer changes the outputs seen by the loss according to rule violations. | Align `class_mapping` with the network outputs. For the paper's evaluation protocol, call `remove_constraints()` after training and evaluate the returned model. |
| [KBANN](psyki/ski/kbann/), compared in [Agiollo et al. 2023, §§4–5](https://link.springer.com/article/10.1007/s10458-023-09609-6) | The rule structure determines the network built from the input. | Record `omega` and whether the model's `loss_function` wrapper was used to penalise departure from the initial weights with `gamma`. |

[FaUCI](wiki/fauci.md) implements [Magnini et al., AEQUITAS 2024, §3](https://ceur-ws.org/Vol-3808/paper8.pdf) through a separate training objective. The method combines prediction loss and a batch estimate of group disparity. The paper describes the method without identifying PSyKI as the experimental implementation.

### KILL training scores

For softmax outputs `p` and the default Łukasiewicz fuzzifier, let `b[i]` be the cost of the body of the rule for class `i`. A satisfied body costs zero. For multiple clauses of the same class, the lowest body cost wins.

* **Additive (default in 0.7.0).** `Injector.kill(base)` passes `p` into the class constraints and adds their costs to the scores, as in [0.1.13.dev7 with unit weight](https://github.com/psykei/psyki-python/blob/256971519c0c8c6ea92dafb4b8c27a6f1903983f/psyki/ski/injectors.py#L77-L91). The score for class `i` is `p[i] + max(0, b[i] - (1 - p[i]))`. For binary body costs, this equals `p[i] * (1 + b[i])` from [WOA 2022, Eq. 1](https://ceur-ws.org/Vol-3261/paper5.pdf#page=5) and [Table 1](https://ceur-ws.org/Vol-3261/paper5.pdf#page=7). With fractional costs the expressions can differ.
* **Legacy.** `Injector.kill(base, formula="legacy")` passes `1 - p` into the constraints and multiplies each score by one plus the resulting cost, as in [0.6.0](https://github.com/psykei/psyki-python/blob/0.6.0/psyki/ski/kill/__init__.py#L51-L55). A very small probability in an unrelated class can suppress the penalty for a violated rule.

For example, if the model assigns 0.70 to a class whose body costs 1, the additive training score is 1.40. These scores can exceed one. Use `trained.remove_constraints()` to get the network's probabilities at inference. Record the formula, random seeds, loss, preprocessing and stopping criteria when comparing [Poker Hand results](https://psykei.github.io/psyki-python/#benchmark).

## Extensions and applications

- [Agiollo et al. 2023, §§4–5](https://link.springer.com/article/10.1007/s10458-023-09609-6) extend PSyKI with [QoS comparisons](psyki/qos/). Report data efficiency, latency, energy and model cost separately. `Memory.get_flops` estimates operations in a forward pass. Measuring peak allocated bytes requires a separate profiler.
- [Rafanelli et al., WOA 2024, §§3–4 and Table 1](https://ceur-ws.org/Vol-3735/paper_02.pdf) use all three injectors to study training data loss, noise and label flips. Reuse the same perturbed samples for each method and its baseline. Conclusions depend on both dataset and perturbation.
- [Sirocchi and Montagna 2024, §3.3](https://ceur-ws.org/Vol-3816/paper45.pdf) explicitly use both Python libraries. They freeze KINS rule modules and use [PSyKE](https://github.com/psykei/psyke-python) CART to explain neural predictions. Distinguish accuracy against labels from fidelity against the network when comparing results.
