"""Download the training sets used by the tests."""

import time
from urllib.error import HTTPError

from test.resources.data import DATASETS


def download_training_data(dataset):
    """Retry temporary upstream failures, keeping the final traceback intact."""
    for attempt in range(3):
        try:
            dataset.download(include_test=False)
            return
        except HTTPError as error:
            if error.code not in {500, 502, 503, 504} or attempt == 2:
                raise
            delay = 2 ** (attempt + 1)
            print(
                f"{dataset.name} returned HTTP {error.code}, retrying in {delay}s",
                flush=True,
            )
            time.sleep(delay)


if __name__ == "__main__":
    for dataset in DATASETS:
        download_training_data(dataset)
