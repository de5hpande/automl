"""Tool: remove duplicate rows."""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool


class DropDuplicatesArgs(BaseModel):
    """Arguments the LLM can pass to drop_duplicates."""

    subset: list[str] | None = Field(
        default=None,
        description="Columns used to detect duplicates. Leave empty to compare all columns.",
    )
    keep: Literal["first", "last"] = Field(
        default="first",
        description="Which copy of a duplicate to keep.",
    )


@register_tool
class DropDuplicatesTool(BaseDataTool):
    """Removes rows that are exact duplicates (optionally on a subset of columns)."""

    name = "drop_duplicates"
    description = "Remove duplicate rows from the dataset, optionally comparing only some columns."
    category = ToolCategory.CLEANING
    args_schema = DropDuplicatesArgs

    def run(self, df: pd.DataFrame, args: DropDuplicatesArgs) -> ToolResult:
        self.require_columns(df, args.subset)

        before = len(df)
        cleaned = df.drop_duplicates(subset=args.subset, keep=args.keep).reset_index(drop=True)
        removed = before - len(cleaned)

        return ToolResult(
            summary=f"Removed {removed} duplicate row(s)" if removed else "No duplicate rows found",
            df=cleaned,
            details={"rows_before": before, "rows_after": len(cleaned), "removed": removed},
        )


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/drop_duplicates.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3, 3],
            "plan": ["basic", "pro", "pro", "basic", "pro"],
        }
    )
    tool = DropDuplicatesTool()

    full = tool.execute(data)
    print("All columns  :", full.summary, full.details)

    by_id = tool.execute(data, {"subset": ["customer_id"]})
    print("By customer  :", by_id.summary)
    print(by_id.df)

    print("Original rows still:", len(data), "(tools never modify the input)")
