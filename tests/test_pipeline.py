import numpy as np
import pytest

from src import pipeline


def test_load_data_reads_csv(hr_csv, hr_raw):
    df = pipeline.load_data(hr_csv)
    assert df.shape == hr_raw.shape


def test_load_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.load_data(tmp_path / "nope.csv")


def test_load_data_missing_columns(tmp_path, hr_raw):
    path = tmp_path / "bad.csv"
    hr_raw.drop(columns=["OverTime"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="OverTime"):
        pipeline.load_data(path)


def test_clean_data_drops_constant_columns_and_encodes_target(hr_raw):
    df = pipeline.clean_data(hr_raw)
    assert not set(pipeline.DROP_COLUMNS) & set(df.columns)
    assert set(df["Attrition"].unique()) <= {0, 1}
    assert df["Attrition"].sum() == (hr_raw["Attrition"] == "Yes").sum()


def test_clean_data_rejects_missing_values(hr_raw):
    hr_raw.loc[0, "Age"] = None
    with pytest.raises(ValueError, match="missing"):
        pipeline.clean_data(hr_raw)


def test_clean_data_rejects_bad_target_values(hr_raw):
    hr_raw.loc[0, "Attrition"] = "Maybe"
    with pytest.raises(ValueError, match="Attrition"):
        pipeline.clean_data(hr_raw)


def test_split_classification_is_stratified_and_excludes_target(hr_clean):
    X_train, X_test, y_train, y_test = pipeline.split_data(hr_clean, "Attrition")
    assert "Attrition" not in X_train.columns
    assert "MonthlyIncome" in X_train.columns
    assert len(X_test) == pytest.approx(0.2 * len(hr_clean), abs=1)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_split_regression_excludes_both_targets(hr_clean):
    X_train, _, _, _ = pipeline.split_data(hr_clean, "MonthlyIncome")
    assert "MonthlyIncome" not in X_train.columns
    assert "Attrition" not in X_train.columns


def test_split_is_reproducible(hr_clean):
    first = pipeline.split_data(hr_clean, "Attrition")[0]
    second = pipeline.split_data(hr_clean, "Attrition")[0]
    assert first.index.equals(second.index)


def test_preprocessor_is_fit_on_train_only_and_handles_unseen_category(hr_clean):
    X_train, X_test, _, _ = pipeline.split_data(hr_clean, "Attrition")
    prep = pipeline.build_preprocessor(X_train).fit(X_train)

    numeric = X_train.select_dtypes("number")
    assert prep.named_transformers_["num"].mean_ == pytest.approx(numeric.mean().to_numpy())

    out = prep.transform(X_test)
    assert out.shape[0] == len(X_test)
    assert out.shape[1] > X_train.shape[1]
    assert not np.isnan(out).any()

    row = X_test.head(1).copy()
    row["JobRole"] = "Astronaut"
    assert prep.transform(row).shape[0] == 1
