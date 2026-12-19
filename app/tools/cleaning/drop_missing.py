"""Tool: drop mostly-empty columns, or rows with missing values."""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool

DEFAULT_LIMIT = {"columns": 0.5, "rows": 0.0}  # columns: >50% missing; rows: any missing value
LARGE_ROW_LOSS = 0.3                           # warn when more than 30% of rows would go


class DropMissingArgs(BaseModel):
    """Arguments the LLM can pass to drop_missing."""

    target: Literal["columns", "rows"] = Field(
        description="'columns' drops mostly-empty columns; 'rows' drops rows that have missing values.",
    )
    columns: list[str] | None = Field(
        default=None,
        description="For 'columns': only consider these. For 'rows': only look at missing values in these. "
        "Empty = all columns.",
    )
    max_missing_share: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        description="Keep a column/row only if at most this share of it is missing. "
        "Default: 0.5 for columns, 0 for rows (any missing value drops the row).",
    )


@register_tool
class DropMissingTool(BaseDataTool):
    """Removes columns or rows whose share of missing values is above a limit."""

    name = "drop_missing"
    description = (
        "Drop columns that are mostly empty (default: more than 50% missing), or drop rows that have "
        "missing values (default: any missing value, optionally only in some columns)."
    )
    category = ToolCategory.CLEANING
    args_schema = DropMissingArgs

    def run(self, df: pd.DataFrame, args: DropMissingArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        limit = DEFAULT_LIMIT[args.target] if args.max_missing_share is None else args.max_missing_share
        subset = args.columns or list(df.columns)
        if args.target == "columns":
            return self._drop_columns(df, subset, limit)
        return self._drop_rows(df, subset, limit)

    @staticmethod
    def _drop_columns(df: pd.DataFrame, subset: list[str], limit: float) -> ToolResult:
        share = df[subset].isna().mean()
        drop = share[share > limit]
        if len(drop) == len(df.columns):
            raise ToolError("That would drop every column; raise max_missing_share")
        df = df.drop(columns=drop.index)
        dropped = {str(c): round(float(s), 3) for c, s in drop.items()}
        summary = (
            f"Dropped {len(drop)} column(s) with more than {limit:.0%} missing: "
            + ", ".join(f"{c} ({s:.0%})" for c, s in dropped.items())
            if dropped
            else f"No column has more than {limit:.0%} missing"
        )
        return ToolResult(summary=summary, df=df, details={"dropped": dropped, "limit": limit})

    @staticmethod
    def _drop_rows(df: pd.DataFrame, subset: list[str], limit: float) -> ToolResult:
        drop = df[subset].isna().mean(axis=1) > limit
        if drop.all():
            raise ToolError("That would drop every row; choose fewer columns or raise max_missing_share")
        count, share = int(drop.sum()), float(drop.mean())
        df = df[~drop]
        summary = f"Dropped {count} row(s) ({share:.1%}) with missing values" if count else "No rows to drop"
        if share > LARGE_ROW_LOSS:
            summary += " - warning: that is a large part of the data; filling may be better"
        details: dict[str, Any] = {"rows_dropped": count, "share_dropped": round(share, 4), "limit": limit}
        return ToolResult(summary=summary, df=df, details=details)


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/drop_missing.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "mostly_empty": [None, None, None, 1, None],
            "price": [10, None, 30, 40, 50],
            "city": ["A", "B", None, "D", "E"],
        }
    )
    tool = DropMissingTool()

    cols = tool.execute(data, {"target": "columns"})
    print("columns    :", cols.summary)

    rows = tool.execute(data, {"target": "rows", "columns": ["price"]})
    print("rows(price):", rows.summary, rows.df["id"].tolist())

    rows_any = tool.execute(data, {"target": "rows"})
    print("rows(any)  :", rows_any.summary)

    try:
        tool.execute(data, {"target": "columns", "max_missing_share": 0})
    except ToolError as err:
        print("error      :", err)
