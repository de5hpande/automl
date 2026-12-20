"""Tool: turn duration text into minutes ('2h 50m' -> 170, '45 min' -> 45, '1:30:00' -> 90).

Understood formats (case and spaces ignored):
  - units:       '2h 50m', '19h', '1h30m', '2 hours 5 minutes', '90 min', '45s', '1 day 2 hrs'
  - clock style: '1:30' (h:mm) and '01:30:00' (h:mm:ss)
The column is renamed with its unit ('Duration' -> 'Duration_min'), so nobody has to guess
what the numbers mean. Values that don't fit are reported, never guessed.
"""

import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, OnError, ToolCategory, ToolResult, raise_conversion_error
from app.tools.registry import register_tool

_PART = r"(\d+(?:\.\d+)?)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])"
_UNITS = re.compile(rf"^\s*(?:{_PART}\s*)+$", re.I)
_PARTS = re.compile(_PART, re.I)
_CLOCK = re.compile(r"^\s*(\d{1,3}):([0-5]\d)(?::([0-5]\d))?\s*$")
_MINUTES_PER = {"d": 1440.0, "h": 60.0, "m": 1.0, "s": 1 / 60}  # by the unit's first letter


class ParseDurationArgs(BaseModel):
    """Arguments the LLM can pass to parse_duration."""

    columns: list[str] = Field(min_length=1, description="Columns holding durations as text.")
    rename: bool = Field(default=True, description="Add '_min' to the column name so the unit is clear.")
    on_error: OnError = Field(
        default="fail",
        description="If a value isn't a duration: 'fail' (stop and show examples) or 'set_missing'.",
    )


@register_tool
class ParseDurationTool(BaseDataTool):
    """Converts duration text to minutes."""

    name = "parse_duration"
    description = (
        "Convert durations written as text ('2h 50m', '19h', '45 min', '1:30:00') into minutes "
        "(a number). The column gets '_min' added to its name. Not for time of day ('22:20' -> "
        "parse_time_of_day)."
    )
    category = ToolCategory.CLEANING
    args_schema = ParseDurationArgs

    def run(self, df: pd.DataFrame, args: ParseDurationArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        renames: dict[str, str] = {}
        for column in args.columns:
            if pd.api.types.is_numeric_dtype(df[column]):
                raise ToolError(f"'{column}' is already a number; its unit can't be read from the values")
            minutes, failed = to_minutes(df[column])
            if failed.any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, "minutes", df[column][failed])

            whole = bool((minutes.dropna() % 1 == 0).all())
            df[column] = minutes.astype("Int64") if whole else minutes.round(2)
            new_name = f"{column}_min" if args.rename and not column.lower().endswith("_min") else column
            if new_name != column and new_name in df.columns:
                raise ToolError(f"Can't rename '{column}' to '{new_name}': that column already exists")
            renames[column] = new_name
            report[new_name] = {"from": column, "set_missing": int(failed.sum()), "max_minutes": _max(minutes)}

        df = df.rename(columns=renames)
        lost = sum(r["set_missing"] for r in report.values())
        names = ", ".join(f"{old} -> {new}" for old, new in renames.items())
        summary = f"Converted {len(report)} duration column(s) to minutes ({names})"
        if lost:
            summary += f"; {lost} value(s) could not be read and are now missing"
        return ToolResult(summary=summary, df=df, details={"columns": report, "renamed": renames})


def to_minutes(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (minutes as float, mask of present values that could not be read)."""
    text = series.astype("string").str.strip().str.lower()

    def one(value: str) -> float | None:
        if value == "":
            return None
        if _UNITS.fullmatch(value):
            return sum(float(n) * _MINUTES_PER[unit[0]] for n, unit in _PARTS.findall(value))
        if clock := _CLOCK.fullmatch(value):
            hours, mins, secs = clock.groups()
            return int(hours) * 60 + int(mins) + int(secs or 0) / 60
        return None

    values = text.astype(object).where(text.notna(), None)
    minutes = pd.to_numeric(values.map(one, na_action="ignore"), errors="coerce").astype(float)
    failed = text.notna() & (text != "") & minutes.isna()
    return minutes, failed.astype(bool)


def _max(minutes: pd.Series) -> float | None:
    return float(minutes.max()) if minutes.notna().any() else None


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/parse_duration.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame({
        "Duration": ["2h 50m", "19h", "1h30m", "2 hours 5 minutes", "01:30:00", "45 min", None],
        "bad": ["2h", "abc", "3h", "1h", "5h", "4h", "2h"],
    })
    tool = ParseDurationTool()
    result = tool.execute(data, {"columns": ["Duration"]})
    print(result.summary, "|", list(result.df.columns))
    print(result.df["Duration_min"].tolist())
    try:
        tool.execute(data, {"columns": ["bad"]})
    except ToolError as err:
        print("fail       :", err)
    print("set_missing:", tool.execute(data, {"columns": ["bad"], "on_error": "set_missing"}).summary)
