"""Tool: remove (or keep) rows matching simple, safe conditions, e.g. age < 0 or price == 0.

Conditions are structured data (column, operator, value), never code or SQL,
so the LLM can't run anything unexpected. Rows with a missing value in the
column never match a comparison.
"""

import operator
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool

Op = Literal["==", "!=", ">", ">=", "<", "<=", "between", "in", "not_in", "is_missing", "not_missing", "contains"]
Scalar = bool | int | float | str
_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
_ORDERED = {">", ">=", "<", "<=", "between"}  # need numbers or dates, not text


class Condition(BaseModel):
    """One test on one column."""

    column: str
    op: Op
    value: Scalar | list[Scalar] | None = Field(
        default=None,
        description="Value to compare with. 'between' takes [low, high] (inclusive); 'in'/'not_in' take a list; "
        "'is_missing'/'not_missing' take none; 'contains' takes text (case ignored).",
    )

    @model_validator(mode="after")
    def _check_value(self) -> "Condition":
        if self.op in ("is_missing", "not_missing"):
            return self
        if self.op in ("between", "in", "not_in"):
            if not isinstance(self.value, list):
                raise ValueError(f"'{self.op}' needs a list value")
            if self.op == "between" and len(self.value) != 2:
                raise ValueError("'between' needs [low, high]")
        elif self.value is None or isinstance(self.value, list):
            raise ValueError(f"'{self.op}' needs one value")
        return self

    def describe(self) -> str:
        return f"{self.column} {self.op}" + ("" if self.value is None else f" {self.value}")


class FilterRowsArgs(BaseModel):
    """Arguments the LLM can pass to filter_rows."""

    conditions: list[Condition] = Field(
        min_length=1,
        description="Tests, e.g. [{'column': 'age', 'op': '<', 'value': 0}].",
    )
    match: Literal["all", "any"] = Field(
        default="all", description="A row matches if 'all' (default) or 'any' tests pass."
    )
    action: Literal["remove", "keep"] = Field(
        default="remove",
        description="'remove' matching rows (default), or 'keep' only the matching rows.",
    )


@register_tool
class FilterRowsTool(BaseDataTool):
    """Removes or keeps rows based on structured conditions."""

    name = "filter_rows"
    description = (
        "Remove rows that match conditions (e.g. impossible values like age < 0, price == 0, or a test row), "
        "or keep only matching rows. Operators: ==, !=, >, >=, <, <=, between, in, not_in, is_missing, "
        "not_missing, contains."
    )
    category = ToolCategory.CLEANING
    args_schema = FilterRowsArgs

    def run(self, df: pd.DataFrame, args: FilterRowsArgs) -> ToolResult:
        self.require_columns(df, [c.column for c in args.conditions])

        combined = pd.concat([self._mask(df, c) for c in args.conditions], axis=1)
        matched = combined.all(axis=1) if args.match == "all" else combined.any(axis=1)
        drop = matched if args.action == "remove" else ~matched
        if drop.all():
            raise ToolError("That would remove every row; check the conditions")

        df = df[~drop]
        joiner = " and " if args.match == "all" else " or "
        rule = joiner.join(c.describe() for c in args.conditions)
        verb = "where" if args.action == "remove" else "not matching"
        summary = f"Removed {int(drop.sum())} row(s) {verb} {rule}" if drop.any() else f"No rows {verb} {rule}"
        return ToolResult(summary=summary, df=df, details={"rows_removed": int(drop.sum()), "rule": rule})

    def _mask(self, df: pd.DataFrame, cond: Condition) -> pd.Series:
        series = df[cond.column]
        value = self._prepare(series, cond)
        match cond.op:
            case "is_missing":
                mask = series.isna()
            case "not_missing":
                mask = series.notna()
            case "between":
                mask = series.between(value[0], value[1])
            case "in":
                mask = series.isin(value)
            case "not_in":
                mask = series.notna() & ~series.isin(value)
            case "contains":
                mask = series.astype("string").str.contains(str(value), case=False, regex=False, na=False)
            case _:
                mask = _COMPARE[cond.op](series, value)
        return pd.Series(mask, index=df.index).fillna(False).astype(bool)

    @staticmethod
    def _prepare(series: pd.Series, cond: Condition) -> Any:
        """Make the condition's value comparable with the column (dates, numbers, text)."""
        is_date = pd.api.types.is_datetime64_any_dtype(series)
        is_number = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if cond.op in _ORDERED and not (is_date or is_number):
            raise ToolError(f"'{cond.column}' holds text; '{cond.op}' needs numbers or dates (convert it first)")

        def one(value: Any) -> Any:
            if is_date:
                return pd.Timestamp(value)
            if is_number and isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    raise ToolError(f"'{cond.column}' is numeric; '{value}' is not a number") from None
            return value

        if cond.value is None or cond.op == "contains":
            return cond.value
        return [one(v) for v in cond.value] if isinstance(cond.value, list) else one(cond.value)


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/filter_rows.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "age": [25, -3, 40, None, 130],
            "price": [10.0, 0.0, 30.0, 5.0, 8.0],
            "name": ["Ann", "TEST user", "Bob", "Cy", "Di"],
            "joined": pd.to_datetime(["2023-01-01", "2024-05-01", "2019-03-01", "2024-01-01", "2022-07-01"]),
        }
    )
    tool = FilterRowsTool()

    impossible = tool.execute(
        data,
        {
            "conditions": [{"column": "age", "op": "<", "value": 0}, {"column": "age", "op": ">", "value": 120}],
            "match": "any",
        },
    )
    print("impossible :", impossible.summary, impossible.df["age"].tolist())

    test_rows = tool.execute(data, {"conditions": [{"column": "name", "op": "contains", "value": "test"}]})
    print("contains   :", test_rows.summary)

    recent = tool.execute(
        data, {"conditions": [{"column": "joined", "op": ">=", "value": "2023-01-01"}], "action": "keep"}
    )
    print("keep dates :", recent.summary, recent.df["joined"].dt.year.tolist())

    for bad in (
        {"conditions": [{"column": "name", "op": ">", "value": 3}]},
        {"conditions": [{"column": "age", "op": "between", "value": [1]}]},
        {"conditions": [{"column": "price", "op": ">=", "value": 0}]},
    ):
        try:
            tool.execute(data, bad)
        except ToolError as err:
            print("error      :", err)
