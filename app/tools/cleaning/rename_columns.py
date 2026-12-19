"""Tool: rename columns, either one by one or all at once to snake_case."""

import re
import unicodedata

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult
from app.tools.registry import register_tool


class RenamePair(BaseModel):
    """One rename."""

    old: str = Field(description="Current column name.")
    new: str = Field(min_length=1, description="New column name.")


class RenameColumnsArgs(BaseModel):
    """Arguments the LLM can pass to rename_columns."""

    renames: list[RenamePair] = Field(
        default_factory=list,
        description="Specific renames, e.g. [{'old': 'Cust ID', 'new': 'customer_id'}].",
    )
    snake_case: bool = Field(
        default=False,
        description="Turn every other column name into snake_case, e.g. 'Market Category' -> 'market_category'.",
    )

    @model_validator(mode="after")
    def _needs_something(self) -> "RenameColumnsArgs":
        if not self.renames and not self.snake_case:
            raise ValueError("give 'renames', or set 'snake_case' to true")
        return self


def to_snake_case(name: str) -> str:
    """'Market Category' -> 'market_category', 'customerID' -> 'customer_id', '2020 Sales' -> 'col_2020_sales'."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)  # split camelCase
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    return f"col_{text}" if text[:1].isdigit() else text


@register_tool
class RenameColumnsTool(BaseDataTool):
    """Applies explicit renames first, then optional snake_case for the rest."""

    name = "rename_columns"
    description = (
        "Rename columns: give specific old -> new names, and/or convert every other name to "
        "snake_case (lower case, underscores, no spaces or symbols), which also makes SQL easier."
    )
    category = ToolCategory.CLEANING
    args_schema = RenameColumnsArgs

    def run(self, df: pd.DataFrame, args: RenameColumnsArgs) -> ToolResult:
        self.require_columns(df, [r.old for r in args.renames])
        explicit = {r.old: r.new.strip() for r in args.renames}
        if len(set(explicit.values())) < len(explicit):
            raise ToolError("Two renames use the same new name")

        used = set(explicit.values())  # names reserved by explicit renames
        new_names: list[str] = []
        for position, column in enumerate(df.columns, start=1):
            if column in explicit:
                new_names.append(explicit[column])
                continue
            if args.snake_case:
                # Auto names never fail: a clash just gets a number ('price', 'price_2').
                name = self._unique(to_snake_case(str(column)) or f"column_{position}", used)
            else:
                name = str(column)
                if name in used:
                    raise ToolError(f"Can't rename to '{name}': a column with that name already exists")
            used.add(name)
            new_names.append(name)

        renamed = {str(old): new for old, new in zip(df.columns, new_names) if str(old) != new}
        df.columns = new_names
        summary = f"Renamed {len(renamed)} column(s)" if renamed else "Column names already match"
        return ToolResult(summary=summary, df=df, details={"renamed": renamed})

    @staticmethod
    def _unique(name: str, used: set[str]) -> str:
        candidate, n = name, 2
        while candidate in used:
            candidate, n = f"{name}_{n}", n + 1
        return candidate


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/rename_columns.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        columns=["Market Category", "customerID", "2020 Sales", "Price ($)", "price", "Cust ID"]
    )
    tool = RenameColumnsTool()

    snake = tool.execute(data, {"snake_case": True})
    print("snake :", snake.details["renamed"])

    mixed = tool.execute(data, {"renames": [{"old": "Cust ID", "new": "customer_id"}], "snake_case": True})
    print("mixed :", list(mixed.df.columns))

    for bad in ({}, {"renames": [{"old": "Cust ID", "new": "price"}]}):
        try:
            tool.execute(data, bad)
        except ToolError as err:
            print("error :", err)
