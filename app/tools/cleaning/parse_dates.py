"""Tool: turn date text into real dates ('2024-01-05', '05/01/2024', 'Jan 5 2024' -> datetime).

Day/month order is decided ONCE per column, never value by value:
  - a value like 13/01/2024 proves the column is day-first;
  - a value like 01/13/2024 proves it is month-first;
  - both in one column -> refuse (the data is mixed; give a format or fix it);
  - only ambiguous values (03/04/2024) -> month-first, and the summary says so.
"""

import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, OnError, ToolCategory, ToolResult, raise_conversion_error
from app.tools.registry import register_tool

_DAY_MONTH = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")  # 03/04/2024, 3-4-24, 03.04.2024


class ParseDatesArgs(BaseModel):
    """Arguments the LLM can pass to parse_dates."""

    columns: list[str] = Field(min_length=1, description="Columns holding dates as text.")
    format: str | None = Field(
        default=None,
        description="Exact format if known, e.g. '%d/%m/%Y' or '%Y-%m-%d %H:%M'. Leave empty to detect it.",
    )
    day_first: bool | None = Field(
        default=None,
        description="For dates like 03/04/2024: true = 3 April, false = March 4. Leave empty to decide from the data.",
    )
    on_error: OnError = Field(
        default="fail",
        description="If a value isn't a date: 'fail' (stop and show examples, default) or 'set_missing'.",
    )


@register_tool
class ParseDatesTool(BaseDataTool):
    """Parses text columns into datetime columns with one day/month order per column."""

    name = "parse_dates"
    description = (
        "Convert columns holding dates as text into real date/time columns. Detects the format, "
        "decides day-first vs month-first once per column from the data, and reports values that "
        "are not dates. Give 'format' or 'day_first' if known."
    )
    category = ToolCategory.CLEANING
    args_schema = ParseDatesArgs

    def run(self, df: pd.DataFrame, args: ParseDatesArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        notes: list[str] = []
        for column in args.columns:
            series = df[column]
            if pd.api.types.is_datetime64_any_dtype(series):
                report[column] = {"already_dates": True}
                continue
            if pd.api.types.is_numeric_dtype(series):
                raise ToolError(f"'{column}' holds numbers, not date text")

            values = series.astype(object)
            blank = values.map(lambda v: isinstance(v, str) and not v.strip())
            present = values.notna() & ~blank
            day_first, ambiguous = self._day_first(column, values[present], args)

            parsed = pd.to_datetime(
                values.where(present), format=args.format or "mixed", dayfirst=day_first, errors="coerce"
            )
            failed = present & parsed.isna()
            if failed.any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, "a date", values[failed])

            df[column] = parsed
            report[column] = {"day_first": day_first, "set_missing": int(failed.sum()), "ambiguous": ambiguous}
            if ambiguous:
                notes.append(f"{column}: assumed month/day for {ambiguous} ambiguous value(s); set day_first if wrong")

        lost = sum(r.get("set_missing", 0) for r in report.values())
        summary = f"Parsed {len(report)} column(s) as dates"
        if lost:
            summary += f"; {lost} value(s) were not dates and are now missing"
        if notes:
            summary += "; " + "; ".join(notes)
        return ToolResult(summary=summary, df=df, details={"columns": report})

    @staticmethod
    def _day_first(column: str, values: pd.Series, args: ParseDatesArgs) -> tuple[bool, int]:
        """Return (day_first, number of ambiguous values) for one column."""
        if args.format or args.day_first is not None:
            return bool(args.day_first), 0
        parts = values.astype(str).str.extract(_DAY_MONTH).dropna().astype(int)
        if parts.empty:
            return False, 0  # ISO dates, month names...: no day/month question
        first_big, second_big = bool((parts[0] > 12).any()), bool((parts[1] > 12).any())
        if first_big and second_big:
            raise ToolError(
                f"'{column}' mixes day-first and month-first dates (e.g. 13/01 and 01/13). "
                "Give 'format', or fix the data first."
            )
        if first_big or second_big:
            return first_big, 0
        ambiguous = int((parts[0] != parts[1]).sum())
        return False, ambiguous


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/parse_dates.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "iso": ["2024-01-05", "2024-02-11", None, "", "2024-03-09 14:30"],
            "day_first": ["03/01/2024", "13/01/2024", "25/12/2023", None, "01/02/2024"],
            "ambiguous": ["03/04/2024", "05/06/2024", "07/07/2024", None, "01/02/2024"],
            "mixed_order": ["13/01/2024", "01/13/2024", None, None, None],
            "words": ["Jan 5 2024", "5 February 2024", "not a date", None, "2024/03/01"],
        }
    )
    tool = ParseDatesTool()

    result = tool.execute(data, {"columns": ["iso", "day_first", "ambiguous"]})
    print(result.summary)
    print(result.df[["iso", "day_first", "ambiguous"]], "\n")

    for bad in ({"columns": ["mixed_order"]}, {"columns": ["words"]}):
        try:
            tool.execute(data, bad)
        except ToolError as err:
            print("error      :", err)

    words = tool.execute(data, {"columns": ["words"], "on_error": "set_missing"})
    print("set_missing:", words.summary, words.df["words"].tolist())
