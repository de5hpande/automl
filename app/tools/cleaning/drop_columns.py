"""Tool: remove columns (IDs, leakage columns, constant or mostly empty columns)."""

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool


class DropColumnsArgs(BaseModel):
    """Arguments the LLM can pass to drop_columns."""

    columns: list[str] = Field(min_length=1, description="Columns to remove.")


@register_tool
class DropColumnsTool(BaseDataTool):
    """Drops the named columns; refuses to drop every column."""

    name = "drop_columns"
    description = (
        "Remove columns from the dataset, for example ID columns, columns that leak the target, "
        "constant columns or columns that are mostly empty."
    )
    category = ToolCategory.CLEANING
    args_schema = DropColumnsArgs

    def run(self, df: pd.DataFrame, args: DropColumnsArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        to_drop = list(dict.fromkeys(args.columns))  # remove repeats, keep order
        if len(to_drop) >= len(df.columns):
            raise ToolError("Can't drop every column; at least one column must remain")

        df = df.drop(columns=to_drop)
        return ToolResult(
            summary=f"Dropped {len(to_drop)} column(s): {', '.join(to_drop)}",
            df=df,
            details={"dropped": to_drop, "remaining_columns": len(df.columns)},
        )


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/drop_columns.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame({"id": [1, 2], "constant": ["Y", "Y"], "price": [10, 20]})
    tool = DropColumnsTool()

    result = tool.execute(data, {"columns": ["id", "constant"]})
    print(result.summary, result.details)
    print(result.df, "\n")

    for bad in ({"columns": ["nope"]}, {"columns": ["id", "constant", "price"]}, {"columns": []}):
        try:
            tool.execute(data, bad)
        except ToolError as err:
            print("error:", err)
