import json
from pathlib import Path

import pytest

from src import analysis, tools


@pytest.fixture
def df(hr_clean):
    return hr_clean


def test_total_and_average_without_filters(df):
    total = analysis.aggregate(df, "sum", "MonthlyIncome")
    assert total["value"] == pytest.approx(df["MonthlyIncome"].sum())
    assert total["rows_matched"] == len(df)
    average = analysis.aggregate(df, "mean", "Age")
    assert average["value"] == pytest.approx(df["Age"].mean(), abs=0.01)


def test_metric_and_column_names_are_forgiving(df):
    a = analysis.aggregate(df, "Total", "monthly_income")
    b = analysis.aggregate(df, "sum", "MonthlyIncome")
    assert a["value"] == b["value"]
    assert analysis.aggregate(df, "average", "job level")["metric"] == "mean"


def test_count_needs_no_column_and_respects_filters(df):
    result = analysis.aggregate(
        df,
        "count",
        filters=[{"column": "Department", "op": "==", "value": "sales"}, {"column": "JobLevel", "op": ">=", "value": 3}],
    )
    expected = ((df["Department"] == "Sales") & (df["JobLevel"] >= 3)).sum()
    assert result["value"] == expected
    assert result["filters"] == ["Department == sales", "JobLevel >= 3"]


def test_filter_in_and_attrition_words(df):
    result = analysis.aggregate(
        df, "count", filters=[{"column": "JobRole", "op": "in", "value": "Manager, Sales Executive"}, {"column": "Attrition", "op": "==", "value": "Yes"}]
    )
    expected = (df["JobRole"].isin(["Manager", "Sales Executive"]) & (df["Attrition"] == 1)).sum()
    assert result["value"] == expected


def test_repeated_equals_on_one_column_means_any_of_them(df):
    both = [{"column": "OverTime", "op": "==", "value": "Yes"}, {"column": "OverTime", "op": "==", "value": "No"}]
    assert analysis.aggregate(df, "count", filters=both)["value"] == len(df)
    result = analysis.aggregate(df, "mean", "Age", group_by="OverTime", filters=both)
    assert set(result["groups"]) == {"Yes", "No"}
    mixed = both + [{"column": "Department", "op": "==", "value": "Sales"}]
    assert analysis.aggregate(df, "count", filters=mixed)["value"] == (df["Department"] == "Sales").sum()


def test_filters_may_arrive_as_dict_or_json_string(df):
    flt = {"column": "OverTime", "op": "==", "value": "Yes"}
    expected = (df["OverTime"] == "Yes").sum()
    assert analysis.aggregate(df, "count", filters=flt)["value"] == expected
    assert analysis.aggregate(df, "count", filters=json.dumps([flt]))["value"] == expected


def test_group_by_sorts_descending_and_limit_keeps_top(df):
    result = analysis.aggregate(df, "mean", "MonthlyIncome", group_by="JobLevel", limit=2)
    values = list(result["groups"].values())
    assert len(values) == 2 and values == sorted(values, reverse=True)
    assert set(result["group_counts"]) == set(result["groups"])
    full = analysis.aggregate(df, "mean", "MonthlyIncome", group_by="JobLevel")
    assert list(full["groups"])[:2] == list(result["groups"])


def test_group_by_numeric_column_is_binned_and_attrition_is_yes_no(df):
    binned = analysis.aggregate(df, "count", group_by="Age")
    assert 2 <= len(binned["groups"]) <= 4
    assert sum(binned["groups"].values()) == len(df)
    by_attrition = analysis.aggregate(df, "mean", "Age", group_by="Attrition")
    assert set(by_attrition["groups"]) == {"Yes", "No"}


def test_no_matching_rows_is_reported_not_crashed(df):
    result = analysis.aggregate(df, "mean", "Age", filters=[{"column": "Age", "op": ">", "value": 500}])
    assert result["rows_matched"] == 0
    assert "No employees" in result["note"]


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda d: analysis.aggregate(d, "median_absolute", "Age"), "Unknown metric"),
        (lambda d: analysis.aggregate(d, "sum"), "needs a numeric column"),
        (lambda d: analysis.aggregate(d, "sum", "Department"), "categorical"),
        (lambda d: analysis.aggregate(d, "sum", "Nope"), "Unknown column"),
        (lambda d: analysis.aggregate(d, "count", filters=[{"column": "Department", "op": "==", "value": "Legal"}]), "Allowed values"),
        (lambda d: analysis.aggregate(d, "count", filters=[{"column": "Department", "op": ">", "value": "A"}]), "numeric column"),
        (lambda d: analysis.aggregate(d, "count", filters=[{"column": "Age", "op": "~", "value": 3}]), "Unknown operator"),
        (lambda d: analysis.aggregate(d, "count", filters=[{"column": "Age", "op": ">", "value": "old"}]), "not a number"),
        (lambda d: analysis.aggregate(d, "count", filters=[{"column": "Age"}]), "needs"),
        (lambda d: analysis.aggregate(d, "count", filters="not json"), "list of"),
        (lambda d: analysis.aggregate(d, "count", group_by="Age", limit=0), "positive integer"),
    ],
)
def test_invalid_requests_raise_readable_errors(df, call, message):
    with pytest.raises(analysis.AnalysisError, match=message):
        call(df)


def test_correlate_returns_signed_rankings(df):
    result = analysis.correlate(df, "MonthlyIncome")
    assert result["column"] == "MonthlyIncome"
    assert "JobLevel" in result["positive"]
    assert all(r > 0 for r in result["positive"].values())
    assert all(r < 0 for r in result["negative"].values())
    assert "MonthlyIncome" not in result["positive"] | result["negative"]
    with pytest.raises(analysis.AnalysisError, match="categorical"):
        analysis.correlate(df, "Department")


def test_describe_columns_covers_every_column(df):
    result = analysis.describe_columns(df)
    assert set(result["columns"]) == set(df.columns)
    assert result["columns"]["Age"]["type"] == "number"
    assert result["columns"]["Department"]["values"] == sorted(df["Department"].unique())
    assert result["columns"]["Attrition"]["type"] == "yes/no"
    json.dumps(result)


# ---- tool wrappers ---------------------------------------------------------------
@pytest.fixture
def configured(df, tmp_path):
    tools.configure(df, tmp_path / "models", tmp_path / "figures")
    return tmp_path


def test_aggregate_tool_grouped_saves_figure(configured):
    result = tools.aggregate("mean", "MonthlyIncome", group_by="JobRole")
    figure = Path(result["figure"])
    assert figure.parent == configured / "figures" and figure.suffix == ".png" and figure.exists()
    json.dumps(result)


def test_aggregate_tool_scalar_has_no_figure(configured):
    result = tools.aggregate("sum", "MonthlyIncome")
    assert "figure" not in result and result["value"] > 0


def test_aggregate_tool_tolerates_a_missing_metric(configured, df):
    assert tools.aggregate()["value"] == len(df)
    result = tools.aggregate(filters=[{"column": "Department", "op": "==", "value": "Sales"}])
    assert result["value"] == (df["Department"] == "Sales").sum()
    assert "metric is required" in tools.aggregate(column="Age")["error"]


def test_tools_return_errors_instead_of_raising(configured):
    assert "Unknown column" in tools.aggregate("sum", "Nope")["error"]
    assert "Unknown column" in tools.correlate("Nope")["error"]


def test_tool_schemas_match_functions():
    names = {tool["function"]["name"] for tool in tools.TOOLS}
    assert names == set(tools.TOOL_FUNCTIONS)
    assert {"aggregate", "correlate", "describe_columns"} <= names
    json.dumps(tools.TOOLS)
