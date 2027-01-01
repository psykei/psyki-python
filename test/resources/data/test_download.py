"""Exercise the training data download policy without network access."""

from unittest.mock import Mock, call, patch
from urllib.error import HTTPError

import pytest

from test.resources.data.__main__ import download_training_data


def http_error(code):
    return HTTPError("https://example.org/data", code, "unavailable", {}, None)


def test_temporary_gateway_error_preserves_training_only_download():
    dataset = Mock()
    dataset.download.side_effect = [http_error(502), None]
    with patch("test.resources.data.__main__.time.sleep") as sleep:
        download_training_data(dataset)
    assert dataset.download.call_args_list == [call(include_test=False)] * 2
    sleep.assert_called_once_with(2)


@pytest.mark.parametrize("code,delays", [(503, [2, 4]), (404, [])])
def test_failure_reaches_ci(code, delays):
    dataset = Mock()
    dataset.download.side_effect = http_error(code)
    with patch("test.resources.data.__main__.time.sleep") as sleep:
        with pytest.raises(HTTPError) as error:
            download_training_data(dataset)
    assert error.value.code == code
    assert dataset.download.call_count == len(delays) + 1
    assert sleep.call_args_list == [call(delay) for delay in delays]
