"""Flexible, safe data-analysis helpers behind the aggregate / correlate / describe tools.

Nothing here evaluates text as code: the model supplies a metric, column names and simple
filters, and every one of them is validated against the dataset before pandas runs.
"""
from __future__ import annotations

import json
import operator
import re

import pandas as pd

METRICS = ("count", "sum", "mean", "median", "min", "max")
METRIC_ALIASES = {
    "total": "sum", "average": "mean", "avg": "mean", "maximum": "max", "minimum": "min",
    "number": "count", "size": "count", "len": "count",
}
OPS = ("==", "!=", ">", ">=", "<", "<=", "in")
OP_ALIASES = {
    "=": "==", "eq": "==", "equals": "==", "is": "==", "ne": "!=", "not": "!=",
    "gt": ">", "greater": ">", "gte": ">=", "ge": ">=", "lt": "<", "less": "<", "lte": "<=",
    "le": "<=", "isin": "in",
}
_COMPARE = {
    "==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
    "<": operator.lt, "<=": operator.le,
}
_ATTRITION_WORDS = {"yes": 1, "y": 1, "true": 1, "left": 1, "no": 0, "n": 0, "false": 0, "stayed": 0}
MAX_RAW_GROUPS = 10  # numeric group_by columns with more distinct values are cut into quartiles
CORRELATION_TOP = 5


class AnalysisError(ValueError):
    """Bad request from the model (unknown column, wrong type...); the message is shown to it."""


def _key(name) -> str:
    return re.sub(r"[\s_\-]", "", str(name)).lower()


def resolve_column(df: pd.DataFrame, name) -> str:
    """Map a column name given by the model (any case, spaces/underscores ignored) to a real one."""
    if isinstance(name, str):
        if name in df.columns:
            return name
        matches = [column for column in df.columns if _key(column) == _key(name)]
        if matches:
            return matches[0]
    raise AnalysisError(f"Unknown column {name!r}. Valid columns: {list(df.columns)}")


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _scalar(series: pd.Series, column: str, value):
    """Convert a filter value to the column's type (numbers, canonical category spelling)."""
    if _is_numeric(series):
        if column == "Attrition" and isinstance(value, str):
            mapped = _ATTRITION_WORDS.get(value.strip().lower())
            if mapped is None:
                raise AnalysisError("Attrition must be 'Yes' or 'No'")
            return mapped
        try:
            return float(value)
        except (TypeError, ValueError):
            raise AnalysisError(f"{column} is numeric; {value!r} is not a number") from None
    match = next((c for c in series.unique() if str(c).lower() == str(value).strip().lower()), None)
    if match is None:
        raise AnalysisError(f"{column}={value!r} is not valid. Allowed values: {sorted(map(str, series.unique()))}")
    return match


def _value_list(value) -> list:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _filter_list(filters) -> list:
    if filters is None or filters == "":
        return []
    if isinstance(filters, str):
        try:
            filters = json.loads(filters)
        except json.JSONDecodeError:
            raise AnalysisError("filters must be a list of {column, op, value} objects") from None
    if isinstance(filters, dict):
        filters = [filters]
    if not isinstance(filters, (list, tuple)):
        raise AnalysisError("filters must be a list of {column, op, value} objects")
    return list(filters)


def apply_filters(df: pd.DataFrame, filters) -> tuple[pd.DataFrame, list[str]]:
    """Return the rows matching all filters and a readable description of each filter.

    Filters are ANDed, except several `==` on the same column: one row cannot equal two values,
    so they are read as "any of these values" (a model asking for 'Yes' and 'No' means both).
    """
    mask = pd.Series(True, index=df.index)
    equal_any: dict[str, pd.Series] = {}
    described = []
    for item in _filter_list(filters):
        if not isinstance(item, dict) or "column" not in item or "value" not in item:
            raise AnalysisError("each filter needs 'column', 'op' and 'value'")
        column = resolve_column(df, item["column"])
        raw_op = str(item.get("op", "==")).strip().lower()
        op = OP_ALIASES.get(raw_op, raw_op)
        if op not in OPS:
            raise AnalysisError(f"Unknown operator {item.get('op')!r}. Use one of {list(OPS)}")
        series = df[column]
        if op == "in":
            mask &= series.isin([_scalar(series, column, v) for v in _value_list(item["value"])])
        else:
            if op not in ("==", "!=") and not _is_numeric(series):
                raise AnalysisError(f"Operator {op} needs a numeric column; {column} is categorical")
            matches = _COMPARE[op](series, _scalar(series, column, item["value"]))
            if op == "==":
                equal_any[column] = equal_any.get(column, pd.Series(False, index=df.index)) | matches
            else:
                mask &= matches
        described.append(f"{column} {op} {item['value']}")
    for matches in equal_any.values():
        mask &= matches
    return df[mask], described


def _metric(name) -> str:
    key = str(name).strip().lower()
    key = METRIC_ALIASES.get(key, key)
    if key not in METRICS:
        raise AnalysisError(f"Unknown metric {name!r}. Use one of {list(METRICS)}")
    return key


def _py(value):
    """Plain JSON-friendly number."""
    value = value.item() if hasattr(value, "item") else value
    return round(value, 2) if isinstance(value, float) else value


def _group_labels(series: pd.Series, name: str):
    if name == "Attrition":
        return series.map({1: "Yes", 0: "No"}), False
    if _is_numeric(series) and series.nunique() > MAX_RAW_GROUPS:
        return pd.qcut(series, q=4, duplicates="drop").astype(str), True
    return series, False


def aggregate(df: pd.DataFrame, metric, column=None, group_by=None, filters=None, limit=None) -> dict:
    """count/sum/mean/median/min/max of a column, optionally filtered and grouped."""
    metric = _metric(metric)
    if metric != "count" and column is None:
        raise AnalysisError(f"metric {metric!r} needs a numeric column")
    if column is not None:
        column = resolve_column(df, column)
        if metric != "count" and not _is_numeric(df[column]):
            raise AnalysisError(f"metric {metric!r} needs a numeric column; {column} is categorical")
    if limit is not None:
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            raise AnalysisError("limit must be a positive integer") from None
        if limit < 1:
            raise AnalysisError("limit must be a positive integer")

    subset, described = apply_filters(df, filters)
    result = {"metric": metric, "column": column, "filters": described, "rows_matched": int(len(subset))}
    if subset.empty:
        return {**result, "note": "No employees match the filters."}

    if group_by is None:
        value = len(subset) if metric == "count" else subset[column].agg(metric)
        return {**result, "value": _py(value)}

    group_by = resolve_column(df, group_by)
    labels, binned = _group_labels(subset[group_by], group_by)
    grouped = subset.groupby(labels, observed=True)
    values = grouped.size() if metric == "count" else grouped[column].agg(metric)
    if not binned:
        values = values.sort_values(ascending=False, kind="stable")
    counts = grouped.size().reindex(values.index)
    if limit is not None:
        values, counts = values.head(limit), counts.head(limit)
    return {
        **result,
        "group_by": group_by,
        "groups": {str(label): _py(v) for label, v in values.items()},
        "group_counts": {str(label): int(n) for label, n in counts.items()},
    }


def correlate(df: pd.DataFrame, column) -> dict:
    """Numeric columns most strongly (positively and negatively) correlated with `column`."""
    column = resolve_column(df, column)
    if not _is_numeric(df[column]):
        raise AnalysisError(f"{column} is categorical; correlate needs a numeric column")
    numeric = df.select_dtypes("number")
    correlations = numeric.corr()[column].drop(column).dropna()
    positive = correlations[correlations > 0].sort_values(ascending=False).head(CORRELATION_TOP)
    negative = correlations[correlations < 0].sort_values().head(CORRELATION_TOP)
    as_dict = lambda series: {name: round(float(r), 3) for name, r in series.items()}  # noqa: E731
    return {"column": column, "positive": as_dict(positive), "negative": as_dict(negative)}


def describe_columns(df: pd.DataFrame) -> dict:
    """Every column with its type and range (numbers) or allowed values (categories)."""
    columns = {}
    for column in df.columns:
        series = df[column]
        if column == "Attrition":
            columns[column] = {"type": "yes/no", "note": "filter with Yes/No; its mean is the attrition rate"}
        elif _is_numeric(series):
            columns[column] = {
                "type": "number",
                "min": _py(series.min()),
                "max": _py(series.max()),
                "mean": _py(float(series.mean())),
            }
        else:
            columns[column] = {"type": "category", "values": sorted(map(str, series.unique()))}
    return {"rows": int(len(df)), "columns": columns}
