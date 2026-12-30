# FaUCI on UCI Adult

[Run the experiment](fauci_fairness.py) or inspect the [recorded results](adult_pareto.json). The task is to predict annual income above $50,000 on [UCI Adult](https://doi.org/10.24432/C5XW20). The benchmark compares predictive accuracy and demographic parity across the two categories in the dataset's `Sex` field.

On the official test set, the validation-selected model reduced the positive decision rate gap from **18.83 to 1.97 percentage points**. Accuracy fell by 1.70 percentage points, and F1 for the higher income class fell from 0.679 to 0.612.

| Model | Accuracy | Decision DP | Positive rate, Female | Positive rate, Male | Absolute gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, width 64, λ = 0 | 85.69% | 0.09416 | 8.39% | 27.23% | 18.83 pp |
| Selected, width 64, λ = 0.50 | 83.99% | 0.00987 | 16.39% | 18.37% | 1.97 pp |

Each entry averages three runs. The sample standard deviation of test accuracy was 0.16 percentage points for the baseline and 0.24 for the selected model. For decision DP it was 0.00377 and 0.00668 respectively. Seed variability describes optimization on one split. It does not measure uncertainty about other populations or establish that a classifier is fair.

## Reproduce

From the repository root in an environment with Python 3.11 or 3.12, run

```sh
python -m pip install .
python examples/fauci_fairness.py --output my_results.json
```

With a standalone download, install the [same PSyKI revision as the demo](../README.md#install) and run `python fauci_fairness.py --output my_results.json`. Without `--output` the script writes `adult_pareto.json` next to itself. It trains 30 models on CPU and prints results for each configuration.

The script uses `test/resources/data/cache/adult.data.csv` and `adult.test.csv` when available. Specify another directory with `--cache`. Missing files are fetched directly from UCI and processed in memory. Both paths verify SHA-256 digests of the same normalized CSV records. The JSON includes dependency versions, split and training seeds, group sizes, per-run metrics, means and sample standard deviations. Deterministic TensorFlow operations are enabled. Results may vary across platforms or dependency versions.

## Protocol

1. Split the official 32,561 training rows by income and sex jointly, reserving 6,513 for validation with seed 17. Fit all preprocessing on the remaining 26,048 rows. Keep the 16,281 official test rows separate until selection.
2. Keep `Sex` as an input and the protected column. Encode Female as 0 and Male as 1. Standardize six numerical features including `Fnlwgt`, retain numeric education in place of its text equivalent and one-hot encode the six remaining categorical features. Keep missing-value markers (`?`) as a category. Unknown categories at evaluation time produce all-zero indicators. Each observation has equal weight.
3. Train networks with two ReLU layers of equal width (32 or 64) and a sigmoid output. Compare λ values of 0, 0.10, 0.20, 0.35 and 0.50. [FaUCI](../wiki/fauci.md) minimizes `(1 − λ) × binary cross-entropy + λ × DP on scores` over mini-batches. Use Adam at 0.001 for eight epochs with batches of 512. For each width and seed (17, 29, 43), reuse the same initialization and data permutation across λ values.
4. Predict positive when the score is at least 0.5. Compute PSyKI's `demographic_parity` on these decisions using equal group weights. It averages the absolute deviations of each group's positive rate from the overall rate. With two groups this equals half their absolute rate gap. The `score_dp` field measures the same statistic on probabilities.
5. On validation means, keep configurations undominated in accuracy (higher) and decision DP (lower). Another point dominates if it is at least as good in both objectives and strictly better in one. This empirical frontier covers only the tested grid.
6. Use the most accurate λ = 0 configuration as baseline. Require at least 80% validation accuracy and a loss of at most two percentage points from that baseline. Among eligible frontier points, choose minimum DP, then higher accuracy, smaller width and lower λ. The selected model achieved 84.26% validation accuracy and 0.01370 DP, above the 83.39% accuracy floor.
7. Evaluate the five validation frontier configurations and the baseline on the test set using their original fitted weights. The JSON's `pareto` field always refers to validation. Test metrics do not change the selection.

Data credit goes to Barry Becker and Ronny Kohavi, [Adult (1996), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The recorded report contains aggregate metrics only.
