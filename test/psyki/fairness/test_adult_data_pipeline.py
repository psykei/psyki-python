import numpy as np
import pandas as pd
import pytest

from test.resources.data.pipelines.adult_data_pipeline import AdultLoader


def example_adults(size):
    rows = pd.DataFrame({"Age": np.arange(size) + 20}, index=np.arange(size) * 2 + 11)
    rows["Education"] = "Example"
    rows["Sex"] = ["Male", "Female"] * (size // 2)
    rows["income"] = ["<=50K", ">50K"] * (size // 2)
    for name in AdultLoader.categorical:
        rows[name] = ["B", "C"] * (size // 2)
    return rows


@pytest.mark.parametrize("min_max", [False, True])
@pytest.mark.parametrize("one_hot", [False, True])
def test_preprocessing_depends_only_on_training_rows(monkeypatch, min_max, one_hot):
    loader = AdultLoader()
    train = example_adults(6)
    test = example_adults(2)
    test.index = [500, 300]
    test["income"] = ["<=50K.", ">50K."]
    monkeypatch.setattr(loader, "load_all", lambda: (train, test))

    original, _ = loader.load_preprocessed(True, one_hot, min_max=min_max)
    test["Age"] = [1000, -200]
    test["WorkClass"] = ["A", "B"]
    fitted, transformed = loader.load_preprocessed(True, one_hot, min_max=min_max)
    pd.testing.assert_frame_equal(original, fitted)
    assert fitted.columns.equals(transformed.columns)
    assert fitted.index.equals(train.index)
    assert transformed.index.equals(test.index)
    np.testing.assert_array_equal(transformed["income"], [0, 1])
    np.testing.assert_array_equal(transformed["Sex"], [0, 1])
    baseline = train["Age"].min() if min_max else train["Age"].mean()
    scale = np.ptp(train["Age"].values) if min_max else train["Age"].std(ddof=0)
    np.testing.assert_allclose(transformed["Age"], (test["Age"] - baseline) / scale)
    if one_hot:
        np.testing.assert_array_equal(
            transformed.filter(like="WorkClass_"), [[0, 0], [1, 0]]
        )
    else:
        np.testing.assert_array_equal(transformed["WorkClass"], [-1, 0])


@pytest.mark.parametrize("all_datasets", [False, True])
def test_random_split_precedes_scaling(monkeypatch, all_datasets):
    loader = AdultLoader()
    rows = example_adults(50)
    monkeypatch.setattr(loader, "load", lambda: rows)
    monkeypatch.setattr(loader, "load_all", lambda: (rows.iloc[:30], rows.iloc[30:]))
    train, validation, test = loader.load_preprocessed_split(
        all_datasets=all_datasets, validation=True, keep_original_split=False
    )
    raw_train = rows.loc[train.index, "Age"]
    for frame in (train, validation, test):
        expected = (rows.loc[frame.index, "Age"] - raw_train.mean()) / raw_train.std(
            ddof=0
        )
        np.testing.assert_allclose(frame["Age"], expected)
        np.testing.assert_array_equal(
            frame["income"], rows.loc[frame.index, "income"].eq(">50K")
        )
