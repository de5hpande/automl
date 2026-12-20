"""Tool: split time-of-day text into hour and minute ('22:20' -> 22, 20; '2:05 PM' -> 14, 5).

Also reads a time followed by a short date ('01:10 22 Mar', '01:10 +1'): only the time is kept,
and the summary says how many values had one. The column is replaced by '<name>_hour' and
'<name>_minute' (whole numbers): easy to filter ('after 6 pm' = hour >= 18) and to model.
"""

import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, OnError, ToolCategory, ToolResult, raise_conversion_error
from app.tools.registry import register_tool

_TIME = re.compile(
    r"^\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*(?:([ap])\.?m\.?)?"           # 22:20, 2:05 PM, 10:30:00
    r"(\s+(?:\d{1,2}\s+[a-z]{3,9}|[a-z]{3,9}\s+\d{1,2}|\+\d))?\s*$",   # optional ' 22 Mar' / ' Mar 22' / ' +1'
    re.I,
)


class ParseTimeOfDayArgs(BaseModel):
    """Arguments the LLM can pass to parse_time_of_day."""

    columns: list[str] = Field(min_length=1, description="Columns holding a time of day as text.")
    on_error: OnError = Field(
        default="fail",
        description="If a value isn't a time: 'fail' (stop and show examples) or 'set_missing'.",
    )


@register_tool
class ParseTimeOfDayTool(BaseDataTool):
    """Replaces a time-of-day text column with hour and minute columns."""

    name = "parse_time_of_day"
    description = (
        "Split a time of day written as text ('22:20', '2:05 PM', '01:10 22 Mar') into two whole-number "
        "columns <name>_hour (0-23) and <name>_minute. A date written after the time is ignored. "
        "Not for durations ('2h 50m' -> parse_duration)."
    )
    category = ToolCategory.CLEANING
    args_schema = ParseTimeOfDayArgs

    def run(self, df: pd.DataFrame, args: ParseTimeOfDayArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns:
            hour, minute, failed, with_date = to_hour_minute(df[column])
            if failed.any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, "a time of day", df[column][failed])
            names = [f"{column}_hour", f"{column}_minute"]
            if clash := [n for n in names if n in df.columns]:
                raise ToolError(f"Can't split '{column}': column(s) {clash} already exist")

            position = df.columns.get_loc(column)
            df = df.drop(columns=[column])
            df.insert(position, names[0], hour)
            df.insert(position + 1, names[1], minute)
            report[column] = {"new_columns": names, "set_missing": int(failed.sum()), "had_date": with_date}

        parts = [f"{c} -> {', '.join(r['new_columns'])}" for c, r in report.items()]
        summary = f"Split {len(report)} time column(s) into hour and minute ({'; '.join(parts)})"
        if dated := sum(r["had_date"] for r in report.values()):
            summary += f"; {dated} value(s) had a date after the time, which was ignored"
        if lost := sum(r["set_missing"] for r in report.values()):
            summary += f"; {lost} value(s) could not be read and are now missing"
        return ToolResult(summary=summary, df=df, details={"columns": report})


def to_hour_minute(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, int]:
    """Return (hour Int64, minute Int64, mask of present values that failed, count with a date)."""
    text = series.astype("string").str.strip()
    parts = text.str.extract(_TIME)
    hour = pd.to_numeric(parts[0], errors="coerce")
    minute = pd.to_numeric(parts[1], errors="coerce")
    half = parts[2].str.lower()
    am, pm = half.eq("a").fillna(False).astype(bool), half.eq("p").fillna(False).astype(bool)
    bad = hour.isna() | (minute > 59) | (hour > 23) | ((am | pm) & ((hour > 12) | (hour == 0)))
    hour = hour.where(~(pm & (hour < 12)), hour + 12).where(~(am & (hour == 12)), 0)
    keep = ~bad
    failed = text.notna() & (text != "") & bad
    with_date = int((keep & parts[3].notna()).sum())
    return hour.where(keep).astype("Int64"), minute.where(keep).astype("Int64"), failed.astype(bool), with_date


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/parse_time_of_day.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame({
        "Arrival_Time": ["22:20", "01:10 22 Mar", "2:05 PM", "12:30 am", "10:30:00", None, "25:00"],
        "other": range(7),
    })
    tool = ParseTimeOfDayTool()
    try:
        tool.execute(data, {"columns": ["Arrival_Time"]})
    except ToolError as err:
        print("fail       :", err)
    result = tool.execute(data, {"columns": ["Arrival_Time"], "on_error": "set_missing"})
    print(result.summary)
    print(result.df.to_string())
