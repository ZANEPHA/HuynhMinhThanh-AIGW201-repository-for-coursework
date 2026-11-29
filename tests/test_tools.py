import json

import pytest

from src import models, tools


@pytest.fixture
def configured(hr_clean, tmp_path):
    models.train_all(hr_clean, tmp_path / "models")
    tools.configure(hr_clean, tmp_path / "models", tmp_path / "figures")
    return hr_clean


def test_tools_raise_if_not_configured():
    tools.configure(None)
    with pytest.raises(RuntimeError, match="configure"):
        tools.get_dataset_summary()


def test_dataset_summary(configured):
    result = tools.get_dataset_summary()
    assert result["rows"] == len(configured)
    assert result["columns"] == configured.shape[1]
    assert 0 < result["attrition_rate"] < 1
    assert set(result["stats"]["Age"]) == {"mean", "median"}
    json.dumps(result)


def test_attrition_by_category_saves_a_figure(configured, tmp_path):
    result = tools.attrition_by("OverTime")
    assert set(result["rates"]) == {"Yes", "No"}
    assert result["rates"]["Yes"] > result["rates"]["No"]
    assert (tmp_path / "figures" / "attrition_by_OverTime.png").exists()
    assert result["figure"].endswith("attrition_by_OverTime.png")
    json.dumps(result)


def test_attrition_by_numeric_column_is_binned(configured):
    result = tools.attrition_by("Age")
    assert 2 <= len(result["rates"]) <= 4
    assert sum(result["counts"].values()) == len(configured)


def test_attrition_by_unknown_column(configured):
    result = tools.attrition_by("Nope")
    assert "Unknown column" in result["error"]
    assert "OverTime" in result["error"]


def test_predict_attrition_fills_defaults_and_reports_them(configured):
    result = tools.predict_attrition({"OverTime": "Yes", "Age": 30})
    assert 0.0 <= result["probability"] <= 1.0
    assert isinstance(result["will_leave"], bool)
    assert "JobRole" in result["defaulted_fields"]
    assert "OverTime" not in result["defaulted_fields"]
    assert "Age" not in result["defaulted_fields"]


def test_predict_attrition_accepts_case_insensitive_categories_and_json_strings(configured):
    assert "probability" in tools.predict_attrition({"OverTime": "yes"})
    assert "probability" in tools.predict_attrition('{"OverTime": "No", "Age": 40}')


@pytest.mark.parametrize(
    "employee, expected",
    [
        ({"OverTime": "Maybe"}, "Allowed values"),
        ({"Age": 5}, "outside the supported range"),
        ({"Age": "old"}, "must be a number"),
        ({"Foo": 1}, "Unknown fields"),
        (5, "must be an object"),
        ("not json", "must be an object"),
    ],
)
def test_predict_attrition_rejects_invalid_input(configured, employee, expected):
    result = tools.predict_attrition(employee)
    assert expected in result["error"]


def test_predict_income_increases_with_job_level(configured):
    low = tools.predict_income({"JobLevel": 1})["monthly_income"]
    high = tools.predict_income({"JobLevel": 5})["monthly_income"]
    assert high > low


def test_predict_income_does_not_accept_monthly_income_as_input(configured):
    assert "Unknown fields" in tools.predict_income({"MonthlyIncome": 5000})["error"]


def test_tool_schemas_match_the_dispatch_table():
    schema_names = {t["function"]["name"] for t in tools.TOOLS}
    assert schema_names == set(tools.TOOL_FUNCTIONS) == {
        "get_dataset_summary",
        "attrition_by",
        "predict_attrition",
        "predict_income",
        "aggregate",
        "correlate",
        "describe_columns",
    }
    for t in tools.TOOLS:
        assert t["type"] == "function"
        assert t["function"]["parameters"]["type"] == "object"
