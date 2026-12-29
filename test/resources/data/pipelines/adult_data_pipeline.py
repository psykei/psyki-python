from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from test.resources.data import PATH as DATASET_PATH, create_cache_directory

DEFAULT_SEED = 0
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VALIDATION_SIZE = 0.2
DEFAULT_ADULT_TRAIN_SET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"  # https://archive.ics.uci.edu/static/public/2/adult.zip
DEFAULT_ADULT_TEST_SET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
)
KEEP_ORIGINAL_SPLIT = True


class AdultLoader:
    class AdultProcessor:
        def __init__(self, seed: int = DEFAULT_SEED):
            self.seed = seed

        def split(
            self,
            df: pd.DataFrame,
            validation_size: float = DEFAULT_VALIDATION_SIZE,
            test_size: float = DEFAULT_TEST_SIZE,
            validation: bool = True,
        ) -> tuple[pd.DataFrame, ...]:
            train_df, test_df = train_test_split(
                df, test_size=test_size, stratify=df["income"], random_state=self.seed
            )
            if not validation:
                return train_df, test_df
            else:
                train_df, val_df = train_test_split(
                    train_df,
                    test_size=validation_size,
                    stratify=train_df["income"],
                    random_state=self.seed,
                )
                return train_df, val_df, test_df

        def setup(
            self,
            df: pd.DataFrame,
            one_hot: bool = True,
            preprocess: bool = True,
            min_max: bool = False,
        ) -> pd.DataFrame:
            return self.setup_splits(
                df, one_hot=one_hot, preprocess=preprocess, min_max=min_max
            )[0]

        def setup_splits(
            self,
            train: pd.DataFrame,
            *held_out: pd.DataFrame,
            one_hot: bool = True,
            preprocess: bool = True,
            min_max: bool = False,
        ) -> tuple[pd.DataFrame, ...]:
            """Fit category codes and scaling on training rows only."""
            categories = {
                name: pd.Categorical(train[name]).remove_unused_categories().categories
                for name in AdultLoader.categorical
            }

            def encode(raw):
                frame = raw.drop(columns=AdultLoader.duplicate)
                for name, levels in categories.items():
                    # Unknown categories get code -1 or an all-zero indicator row.
                    codes = levels.get_indexer(raw[name])
                    frame[name] = (
                        pd.Categorical.from_codes(codes, categories=levels)
                        if one_hot
                        else codes
                    )
                if one_hot:
                    frame = pd.get_dummies(frame, columns=AdultLoader.categorical)
                frame["Sex"] = frame["Sex"].str.strip().str.rstrip(".").ne("Male")
                labels = frame.pop("income").str.strip().str.rstrip(".")
                frame["income"] = labels.ne("<=50K")
                return frame.astype(float)

            frames = tuple(encode(raw) for raw in (train, *held_out))
            if preprocess:
                fitted = frames[0]
                # Preserve binary features and dummy columns even when a
                # category occurs in every training row.
                numeric = [
                    name
                    for name in fitted.columns
                    if name in train.columns
                    and name not in ("Sex", "income")
                    and (name not in categories or len(categories[name]) > 2)
                ]
                if numeric:
                    scaler = MinMaxScaler() if min_max else StandardScaler()
                    scaler.fit(fitted[numeric])
                    for frame in frames:
                        frame[numeric] = scaler.transform(frame[numeric])
            return frames

    filename = "adult.csv"
    columns = [
        "Age",
        "WorkClass",
        "Fnlwgt",
        "Education",
        "EducationNumeric",
        "MaritalStatus",
        "Occupation",
        "Relationship",
        "Ethnicity",
        "Sex",
        "CapitalGain",
        "CapitalLoss",
        "HoursPerWeek",
        "NativeCountry",
        "income",
    ]
    duplicate = ["Education"]
    categorical = [
        "WorkClass",
        "MaritalStatus",
        "Occupation",
        "Relationship",
        "Ethnicity",
        "NativeCountry",
    ]
    processor = AdultProcessor()

    def __init__(self, path: str = DEFAULT_ADULT_TRAIN_SET_URL):
        self.path = path

    def load(self, url: str = None, skiprows: int = 0) -> pd.DataFrame:
        if url is None:
            url = self.path
        create_cache_directory()
        cache_file = DATASET_PATH / "cache" / (url.split("/")[-1] + ".csv")
        if cache_file.exists():
            return pd.read_csv(cache_file)
        else:
            df = pd.read_csv(url, skipinitialspace=True, skiprows=skiprows, header=None)
            df.columns = self.columns
            df.to_csv(cache_file, index=False)
            return df

    def load_all(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_train = self.load()
        df_test = self.load(DEFAULT_ADULT_TEST_SET_URL, skiprows=1)
        df_test.index = range(len(df_train), len(df_train) + len(df_test))
        return df_train, df_test

    def load_preprocessed(
        self,
        all_datasets: bool = False,
        one_hot: bool = True,
        preprocess: bool = True,
        min_max: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        if all_datasets:
            return self.processor.setup_splits(
                *self.load_all(),
                one_hot=one_hot,
                preprocess=preprocess,
                min_max=min_max,
            )
        return self.processor.setup(
            self.load(), one_hot=one_hot, preprocess=preprocess, min_max=min_max
        )

    def load_preprocessed_split(
        self,
        validation: bool = True,
        all_datasets: bool = True,
        one_hot: bool = True,
        keep_original_split: bool = KEEP_ORIGINAL_SPLIT,
    ) -> tuple[pd.DataFrame, ...]:
        if all_datasets and keep_original_split:
            return self.load_preprocessed(all_datasets=True, one_hot=one_hot)
        df = pd.concat(self.load_all()) if all_datasets else self.load()
        # The official test file adds a period to each label. Stratify using
        # the same two labels as the training file before fitting any transform.
        df = df.assign(income=df["income"].str.strip().str.rstrip("."))
        splits = self.processor.split(df, validation=validation)
        return self.processor.setup_splits(*splits, one_hot=one_hot)
