"""Tool: add 'was missing' flag columns, e.g. income -> income_was_missing (True/False).

Whether a value was missing often carries signal (e.g. 'no income given' predicts churn).
Run this BEFORE fill_missing, otherwise there is nothing left to flag.
"""

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool


class AddMissingIndicatorArgs(BaseModel):
    """Arguments the LLM can pass to add_missing_indicator."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to flag. Leave empty for every column that has missing values.",
    )
    suffix: str = Field(default="_was_missing", min_length=1, description="Ending for the new column names.")


@register_tool
class AddMissingIndicatorTool(BaseDataTool):
    """Adds a True/False column next to each column, marking where it was missing."""

    name = "add_missing_indicator"
    description = (
        "Add a True/False column next to a column (e.g. income_was_missing) that marks rows where "
        "the value was missing. Run it BEFORE fill_missing."
    )
    category = ToolCategory.CLEANING
    args_schema = AddMissingIndicatorArgs

    def run(self, df: pd.DataFrame, args: AddMissingIndicatorArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        targets = args.columns or [c for c in df.columns if df[c].isna().any()]

        added: dict[str, int] = {}
        for column in targets:
            name = f"{column}{args.suffix}"
            if name in df.columns:
                raise ToolError(f"Column '{name}' already exists")
            flag = df[column].isna()
            df.insert(df.columns.get_loc(column) + 1, name, flag)  # keep the flag next to its column
            added[name] = int(flag.sum())

        summary = (
            f"Added {len(added)} indicator column(s): " + ", ".join(f"{n} ({m} missing)" for n, m in added.items())
            if added
            else "No missing values to flag"
        )
        return ToolResult(summary=summary, df=df, details={"added": added})


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/add_missing_indicator.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame({"income": [50, None, 70, None], "city": ["A", "B", None, "D"], "id": [1, 2, 3, 4]})
    tool = AddMissingIndicatorTool()

    result = tool.execute(data)
    print(result.summary)
    print(result.df, "\n")

    try:
        tool.execute(result.df, {"columns": ["income"]})
    except ToolError as err:
        print("error:", err)
