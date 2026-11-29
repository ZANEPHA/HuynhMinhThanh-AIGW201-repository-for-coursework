import numpy as np
import pytest

from src import models


@pytest.fixture
def trained(hr_clean, tmp_path):
    return models.train_all(hr_clean, tmp_path)


def test_train_all_returns_metrics_and_saves_artifacts(trained, tmp_path):
    clf, reg = trained["classifier"], trained["regressor"]
    assert set(clf["metrics"]) == {"logreg", "random_forest"}
    assert set(reg["metrics"]) == {"linear", "random_forest"}
    assert set(clf["metrics"][clf["best"]]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert set(reg["metrics"][reg["best"]]) == {"rmse", "mae", "r2"}
    assert (tmp_path / "classifier.joblib").exists()
    assert (tmp_path / "regressor.joblib").exists()


def test_best_model_is_selected_by_the_primary_metric(trained):
    clf, reg = trained["classifier"], trained["regressor"]
    assert clf["best"] == max(clf["metrics"], key=lambda n: clf["metrics"][n]["roc_auc"])
    assert reg["best"] == min(reg["metrics"], key=lambda n: reg["metrics"][n]["rmse"])


def test_feature_sets_follow_the_spec(trained):
    assert "Attrition" not in trained["classifier"]["features"]
    assert "MonthlyIncome" in trained["classifier"]["features"]
    assert "Attrition" not in trained["regressor"]["features"]
    assert "MonthlyIncome" not in trained["regressor"]["features"]


def test_schema_describes_numeric_and_categorical_features(trained):
    schema = trained["classifier"]["schema"]
    assert schema["OverTime"] == {"type": "cat", "choices": ["No", "Yes"], "default": schema["OverTime"]["default"]}
    assert schema["OverTime"]["default"] in {"No", "Yes"}
    age = schema["Age"]
    assert age["type"] == "num" and age["min"] >= 18 and age["min"] <= age["default"] <= age["max"]


def test_saved_models_reload_with_identical_predictions(trained, tmp_path):
    for kind in ("classifier", "regressor"):
        result = trained[kind]
        bundle = models.load_model(kind, tmp_path)
        X_test = result["X_test"]
        if kind == "classifier":
            expected = result["pipeline"].predict_proba(X_test)
            actual = bundle["pipeline"].predict_proba(X_test)
        else:
            expected = result["pipeline"].predict(X_test)
            actual = bundle["pipeline"].predict(X_test)
        assert np.allclose(actual, expected)
        assert bundle["features"] == result["features"]


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        models.load_model("classifier", tmp_path)


def test_predict_functions_return_expected_shapes(trained):
    clf, reg = trained["classifier"], trained["regressor"]
    attrition = models.predict_attrition(clf["X_test"].iloc[0].to_dict(), clf)
    assert isinstance(attrition["will_leave"], bool)
    assert 0.0 <= attrition["probability"] <= 1.0
    income = models.predict_income(reg["X_test"].iloc[0].to_dict(), reg)
    assert isinstance(income["monthly_income"], float) and income["monthly_income"] > 0
