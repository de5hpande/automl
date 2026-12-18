"""Tool: fill missing (blank / NaN) values."""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult, to_python
from app.tools.registry import register_tool

Strategy = Literal["auto", "mean", "median", "mode", "constant"]


class FillMissingArgs(BaseModel):
    """Arguments the LLM can pass to fill_missing."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to fill. Leave empty to fill every column that has missing values.",
    )
    strategy: Strategy = Field(
        default="auto",
        description=(
            "How to fill: 'auto' (median for numbers, 'Unknown' for text), "
            "'mean', 'median', 'mode' (most frequent value) or 'constant'."
        ),
    )
    fill_value: str | float | None = Field(
        default=None,
        description="Value to use when strategy is 'constant'.",
    )

    @model_validator(mode="after")
    def _constant_needs_value(self) -> "FillMissingArgs":
        if self.strategy == "constant" and self.fill_value is None:
            raise ValueError("fill_value is required when strategy is 'constant'")
        return self


@register_tool
class FillMissingTool(BaseDataTool):
    """Fills missing values column by column using the chosen strategy."""

    name = "fill_missing"
    description = (
        "Fill missing values in one or more columns using median, mean, most frequent "
        "value, a constant, or an automatic choice based on column type. "
        "The fill value is computed over the WHOLE column; it cannot compute "
        "values per group (e.g. per plan)."
    )
    category = ToolCategory.CLEANING
    args_schema = FillMissingArgs

    UNKNOWN_LABEL = "Unknown"  # used by 'auto' for text columns

    def run(self, df: pd.DataFrame, args: FillMissingArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        targets = args.columns or [c for c in df.columns if df[c].isna().any()]
        filled: dict[str, dict[str, Any]] = {}

        for column in targets:
            missing = int(df[column].isna().sum())
            if missing == 0:
                continue
            value = self._fill_value_for(df[column], args)
            df[column] = df[column].fillna(value)
            filled[column] = {"filled": missing, "value": to_python(value)}

        total = sum(f["filled"] for f in filled.values())
        summary = (
            f"Filled {total} missing value(s) in {len(filled)} column(s)"
            if total
            else "No missing values to fill"
        )
        return ToolResult(summary=summary, df=df, details={"columns": filled, "total_filled": total})

    def _fill_value_for(self, series: pd.Series, args: FillMissingArgs) -> Any:
        """Pick the fill value for one column (Strategy: one branch per option)."""
        is_numeric = pd.api.types.is_numeric_dtype(series)

        match args.strategy:
            case "constant":
                return args.fill_value
            case "auto":
                return series.median() if is_numeric else self.UNKNOWN_LABEL
            case "mode":
                modes = series.mode(dropna=True)
                if modes.empty:
                    raise ToolError(f"Column '{series.name}' has no values to take the mode from")
                return modes.iloc[0]
            case "mean" | "median":
                if not is_numeric:
                    raise ToolError(
                        f"Strategy '{args.strategy}' needs a numeric column; "
                        f"'{series.name}' is not numeric. Try 'mode' or 'constant'."
                    )
                return series.mean() if args.strategy == "mean" else series.median()


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/fill_missing.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "plan": ["basic", None, "pro", None, "basic"],
            "months": [12, None, 5, 30, None],
        }
    )
    tool = FillMissingTool()

    auto = tool.execute(data)
    print("auto     :", auto.summary, auto.details["columns"])
    print(auto.df, "\n")

    mode = tool.execute(data, {"columns": ["plan"], "strategy": "mode"})
    print("mode     :", mode.summary, mode.details["columns"])

    for bad in ({"strategy": "constant"}, {"columns": ["plan"], "strategy": "mean"}):
        try:
            tool.execute(data, bad)
        except ToolError as err:
            print("error    :", err)
