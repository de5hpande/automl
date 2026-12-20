"""Tool: numbers written with a unit or a counted word -> numbers ('5 kg' -> 5, '2 stops' -> 2).

Every value in a column must use the SAME unit (case and singular/plural ignored). Mixed units
('5 kg', '300 g') are refused instead of guessed. A measurement unit is added to the column name
('Weight' -> 'Weight_kg'); a counted word is not ('Total_Stops' stays). 'none', 'no', 'zero' and
'non-<word>' ('non-stop') mean 0. Durations ('2 hours') belong to parse_duration.
"""

import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, OnError, ToolCategory, ToolResult, raise_conversion_error
from app.tools.registry import register_tool

_VALUE = re.compile(r"^\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*([a-z][a-z ]*?)\s*$", re.I)  # '20.4 kmpl', '3 BHK'
_ZERO = re.compile(r"^\s*(none|no|zero|nil|non[- ]?([a-z]+))\s*$", re.I)
MEASURE_UNITS = {
    "mg", "g", "kg", "lb", "lbs", "oz", "mm", "cm", "m", "km", "in", "ft", "mi", "ml", "l",
    "kb", "mb", "gb", "tb", "kmpl", "mpg", "kmph", "mph", "cc", "bhp", "hp", "kw", "w", "kwh", "nm", "sqft",
}
TIME_UNITS = {"s", "sec", "second", "min", "minute", "h", "hr", "hour", "day", "d"}


class ParseQuantityArgs(BaseModel):
    """Arguments the LLM can pass to parse_quantity."""

    columns: list[str] = Field(min_length=1, description="Columns like '5 kg', '20.4 kmpl', '3 BHK', '2 stops'.")
    rename: bool = Field(default=True, description="Add a measurement unit to the column name ('Weight_kg').")
    on_error: OnError = Field(
        default="fail",
        description="If a value doesn't fit: 'fail' (stop and show examples) or 'set_missing'.",
    )


@register_tool
class ParseQuantityTool(BaseDataTool):
    """Converts '<number> <unit>' text to numbers."""

    name = "parse_quantity"
    description = (
        "Turn values with one unit or counted word into numbers: '5 kg' -> 5, '20.4 kmpl' -> 20.4, "
        "'3 BHK' -> 3, '2 stops' -> 2, 'non-stop' -> 0. All values must use the same unit; "
        "a measurement unit is added to the column name (Weight -> Weight_kg)."
    )
    category = ToolCategory.CLEANING
    args_schema = ParseQuantityArgs

    def run(self, df: pd.DataFrame, args: ParseQuantityArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        renames: dict[str, str] = {}
        for column in args.columns:
            numbers, failed, unit = to_quantity(df[column])
            if unit in TIME_UNITS:
                raise ToolError(f"'{column}' holds durations ('{unit}'); use parse_duration")
            if failed.any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, f"a number of '{unit}'", df[column][failed])

            whole = bool((numbers.dropna() % 1 == 0).all())
            df[column] = numbers.astype("Int64") if whole else numbers
            measured = args.rename and unit in MEASURE_UNITS and not column.lower().endswith(unit)
            new_name = f"{column}_{unit}" if measured else column
            if new_name != column and new_name in df.columns:
                raise ToolError(f"Can't rename '{column}' to '{new_name}': that column already exists")
            renames[column] = new_name
            report[new_name] = {"from": column, "unit": unit, "set_missing": int(failed.sum())}

        df = df.rename(columns=renames)
        parts = [
            f"{old} ({report[new]['unit']})" + (f" -> {new}" if new != old else "") for old, new in renames.items()
        ]
        summary = f"Converted {len(report)} column(s) with units to numbers: {'; '.join(parts)}"
        if lost := sum(r["set_missing"] for r in report.values()):
            summary += f"; {lost} value(s) could not be read and are now missing"
        return ToolResult(summary=summary, df=df, details={"columns": report, "renamed": renames})


def to_quantity(series: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    """Return (numbers, mask of present values that failed, the one unit). Mixed units -> ToolError."""
    text = series.astype("string").str.strip()
    parts = text.str.extract(_VALUE)
    units = parts[1].str.lower().str.replace(" ", "", regex=False).map(_singular, na_action="ignore")
    found = units.dropna().value_counts()
    if found.empty:
        raise ToolError(f"'{series.name}' has no values like '5 kg' or '2 stops'")
    if len(found) > 1:
        raise ToolError(f"'{series.name}' mixes units ({', '.join(map(str, found.index[:5]))}); "
                        "convert them to one unit first")
    unit = str(found.index[0])

    numbers = pd.to_numeric(parts[0].str.replace(",", "", regex=False), errors="coerce").astype(float)
    zero = text.str.extract(_ZERO)
    zero_word = zero[1].str.lower().map(_singular, na_action="ignore")
    is_zero = (zero[0].notna() & (zero[1].isna() | (zero_word == unit))).fillna(False).astype(bool)
    numbers = numbers.where(~is_zero, 0.0)
    failed = text.notna() & (text != "") & numbers.isna()
    return numbers, failed.astype(bool), unit


def _singular(unit: str) -> str:
    """'stops' -> 'stop', 'kms' -> 'km'; real units ending in s ('lbs') are kept."""
    return unit[:-1] if len(unit) > 2 and unit.endswith("s") and unit not in MEASURE_UNITS else unit


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/parse_quantity.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame({
        "Total_Stops": ["non-stop", "1 stop", "2 stops", "4 stops", None],
        "Mileage": ["20.4 kmpl", "18 kmpl", "15.5 KMPL", "22 kmpl", "19 kmpl"],
        "Engine": ["1,197 CC", "998 CC", "1,498 CC", "799 cc", None],
        "mixed": ["5 kg", "300 g", "2 kg", "1 kg", "3 kg"],
    })
    tool = ParseQuantityTool()
    result = tool.execute(data, {"columns": ["Total_Stops", "Mileage", "Engine"]})
    print(result.summary)
    print(result.df.drop(columns=["mixed"]).to_string())
    try:
        tool.execute(data, {"columns": ["mixed"]})
    except ToolError as err:
        print("mixed      :", err)
