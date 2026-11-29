"""Functions the LLM can call (function calling): data analysis and predictions."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from src import analysis, models
from src.pipeline import DROP_COLUMNS, REQUIRED_COLUMNS

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"

_state = {"df": None, "models_dir": models.MODELS_DIR, "figures_dir": FIGURES_DIR, "bundles": {}}


def configure(df, models_dir=models.MODELS_DIR, figures_dir=FIGURES_DIR) -> None:
    """Give the tools the cleaned dataset and the locations of models and figures."""
    _state.update(df=df, models_dir=Path(models_dir), figures_dir=Path(figures_dir), bundles={})


def _df() -> pd.DataFrame:
    if _state["df"] is None:
        raise RuntimeError("tools.configure(df) must be called before using the tools")
    return _state["df"]


def _bundle(kind: str) -> dict:
    if kind not in _state["bundles"]:
        _state["bundles"][kind] = models.load_model(kind, _state["models_dir"])
    return _state["bundles"][kind]


def get_dataset_summary() -> dict:
    """Overall size, attrition rate and key statistics of the employee dataset."""
    df = _df()
    stats = {
        column: {"mean": round(float(df[column].mean()), 2), "median": round(float(df[column].median()), 2)}
        for column in ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome"]
    }
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "attrition_rate": round(float(df["Attrition"].mean()), 4),
        "stats": stats,
    }


def attrition_by(column) -> dict:
    """Attrition rate for each group of `column`; saves a bar chart and returns its path."""
    df = _df()
    if not isinstance(column, str) or column not in df.columns or column == "Attrition":
        valid = [c for c in df.columns if c != "Attrition"]
        return {"error": f"Unknown column {column!r}. Valid columns: {valid}"}

    series = df[column]
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 10:
        groups = pd.qcut(series, q=4, duplicates="drop")
    else:
        groups = series
    grouped = df["Attrition"].groupby(groups, observed=True)
    rates = grouped.mean().round(4)
    counts = grouped.size()
    labels = [str(label) for label in rates.index]

    path = _save_bar_chart(
        labels, rates.to_numpy(), f"Attrition rate by {column}", "Attrition rate", f"attrition_by_{column}.png"
    )
    return {
        "column": column,
        "rates": dict(zip(labels, (float(v) for v in rates))),
        "counts": dict(zip(labels, (int(v) for v in counts))),
        "figure": path,
    }


def _save_bar_chart(labels, values, title: str, ylabel: str, filename: str) -> str:
    figures_dir = _state["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / filename
    figure = Figure(figsize=(6, 4))
    axes = figure.subplots()
    axes.bar(labels, values)
    axes.set_ylabel(ylabel)
    axes.set_title(title)
    axes.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    return str(path)


def aggregate(metric=None, column=None, group_by=None, filters=None, limit=None) -> dict:
    """count/sum/mean/median/min/max of a column, optionally filtered and grouped (with a chart)."""
    df = _df()
    if metric is None:  # small models sometimes forget it; a bare head-count is the only safe guess
        if column is not None:
            return {"error": f"metric is required. Use one of {list(analysis.METRICS)}"}
        metric = "count"
    try:
        result = analysis.aggregate(df, metric, column, group_by, filters, limit)
    except analysis.AnalysisError as exc:
        return {"error": str(exc)}
    if "groups" in result:
        what = "Employees" if result["column"] is None else f"{result['metric']} of {result['column']}"
        title = f"{what} by {result['group_by']}" + (" (filtered)" if result["filters"] else "")
        stem = re.sub(r"\W+", "_", f"aggregate_{result['metric']}_{result['column'] or 'rows'}_by_{result['group_by']}")
        result["figure"] = _save_bar_chart(
            list(result["groups"]), list(result["groups"].values()), title, what, f"{stem}.png"
        )
    return result


def correlate(column) -> dict:
    """Numeric columns most strongly correlated with `column`."""
    df = _df()
    try:
        return analysis.correlate(df, column)
    except analysis.AnalysisError as exc:
        return {"error": str(exc)}


def describe_columns() -> dict:
    """All columns with their type, range or allowed values."""
    return analysis.describe_columns(_df())


def _validate_employee(employee, bundle):
    """Return (record, defaulted_fields, error). Missing fields get dataset defaults."""
    if isinstance(employee, str):
        try:
            employee = json.loads(employee)
        except json.JSONDecodeError:
            return None, [], "employee must be an object mapping field names to values"
    if not isinstance(employee, dict):
        return None, [], "employee must be an object mapping field names to values"

    schema = bundle["schema"]
    unknown = [key for key in employee if key not in schema]
    if unknown:
        return None, [], f"Unknown fields {unknown}. Valid fields: {list(schema)}"

    record, errors = {}, []
    for column, spec in schema.items():
        if column not in employee:
            record[column] = spec["default"]
            continue
        value = employee[column]
        if spec["type"] == "num":
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{column} must be a number, got {value!r}")
                continue
            if not spec["min"] <= number <= spec["max"]:
                errors.append(
                    f"{column}={number:g} is outside the supported range "
                    f"{spec['min']:g} to {spec['max']:g}"
                )
                continue
            record[column] = number
        else:
            match = next(
                (c for c in spec["choices"] if str(c).lower() == str(value).strip().lower()), None
            )
            if match is None:
                errors.append(f"{column}={value!r} is not valid. Allowed values: {spec['choices']}")
                continue
            record[column] = match

    if errors:
        return None, [], "; ".join(errors)
    defaulted = [column for column in schema if column not in employee]
    return record, defaulted, None


def predict_attrition(employee) -> dict:
    """Probability that an employee with the given fields leaves the company."""
    bundle = _bundle("classifier")
    record, defaulted, error = _validate_employee(employee, bundle)
    if error:
        return {"error": error}
    return {**models.predict_attrition(record, bundle), "defaulted_fields": defaulted}


def predict_income(employee) -> dict:
    """Expected monthly income for an employee with the given fields."""
    bundle = _bundle("regressor")
    record, defaulted, error = _validate_employee(employee, bundle)
    if error:
        return {"error": error}
    return {**models.predict_income(record, bundle), "defaulted_fields": defaulted}


_EMPLOYEE_HINT = (
    "Object of dataset field names to values, e.g. Age, OverTime ('Yes'/'No'), JobRole, "
    "Department, JobLevel (1-5), JobSatisfaction (1-4), YearsAtCompany, "
    "BusinessTravel ('Non-Travel'/'Travel_Rarely'/'Travel_Frequently'). "
    "Omitted fields use dataset defaults."
)

_COLUMN_NAMES = [c for c in REQUIRED_COLUMNS if c not in DROP_COLUMNS]
_COLUMNS_HINT = f"Dataset columns: {', '.join(_COLUMN_NAMES)}. "

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "aggregate",
            "description": (
                "General-purpose statistics on the employee dataset: count, sum, mean (average), median, "
                "min or max of a numeric column, optionally for a subset of employees (filters) and/or "
                "split per group (group_by, with a bar chart). Use it for questions like 'total monthly "
                "income in Sales', 'average age of employees who work overtime', 'how many managers', "
                "'top 3 job roles by average income'. Every condition in the question becomes its own "
                "filter, e.g. R&D employees at job level >= 3 -> filters [{Department == Research & "
                "Development}, {JobLevel >= 3}]. To compare groups use group_by (it already returns "
                "every group), not a filter. To count people who left use filter Attrition == Yes. "
                "The attrition rate of each group is metric 'mean' on column Attrition with group_by. "
                + _COLUMNS_HINT + "Attrition is Yes/No (its mean is the attrition rate)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": list(analysis.METRICS), "description": "What to compute."},
                    "column": {
                        "type": "string",
                        "description": "Numeric column to compute the metric on. Optional for metric 'count'.",
                    },
                    "group_by": {"type": "string", "description": "Optional column to split the result by."},
                    "filters": {
                        "type": "array",
                        "description": "Optional conditions; an employee must satisfy all of them.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string"},
                                "op": {"type": "string", "enum": list(analysis.OPS)},
                                "value": {
                                    "type": ["string", "number"],
                                    "description": "Number or text; for op 'in' a comma-separated list.",
                                },
                            },
                            "required": ["column", "op", "value"],
                        },
                    },
                    "limit": {"type": "integer", "description": "With group_by: keep only the top N groups."},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "correlate",
            "description": (
                "Which numeric columns are most strongly related (correlated) to a given numeric column, "
                "for example what is linked to MonthlyIncome or to Attrition. " + _COLUMNS_HINT
            ),
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Numeric column to explain."}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_columns",
            "description": "List every column of the dataset with its type, numeric range or allowed values.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dataset_summary",
            "description": "Overview of the employee dataset: size, overall attrition rate and key statistics.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attrition_by",
            "description": "Attrition RATE (a percentage, not a head-count of leavers) and group size per group of one dataset column (for example OverTime, Department, JobRole, Age). Also saves a bar chart. To count how many employees left, use aggregate with filter Attrition == Yes instead.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Dataset column name to group by."}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_attrition",
            "description": "Predict the probability that an employee leaves the company.",
            "parameters": {
                "type": "object",
                "properties": {"employee": {"type": "object", "description": _EMPLOYEE_HINT + " MonthlyIncome may also be given."}},
                "required": ["employee"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_income",
            "description": "Predict the monthly income of an employee.",
            "parameters": {
                "type": "object",
                "properties": {"employee": {"type": "object", "description": _EMPLOYEE_HINT}},
                "required": ["employee"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "aggregate": aggregate,
    "correlate": correlate,
    "describe_columns": describe_columns,
    "get_dataset_summary": get_dataset_summary,
    "attrition_by": attrition_by,
    "predict_attrition": predict_attrition,
    "predict_income": predict_income,
}
