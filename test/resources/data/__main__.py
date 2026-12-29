"""Download the training sets used by the tests."""

from test.resources.data import DATASETS

for dataset in DATASETS:
    dataset.download(include_test=False)
