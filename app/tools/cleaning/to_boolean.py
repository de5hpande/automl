"""Tool: turn yes/no style columns into true/false (Y/N, T/F, yes/no, 1/0, on/off)."""

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import (
    BaseDataTool,
    OnError,
    ToolCategory,
    ToolResult,
    cell_key,
    raise_conversion_error,
    text_key,
)
from app.tools.registry import register_tool

TRUE_WORDS = {"true", "t", "yes", "y", "1", "on"}
FALSE_WORDS = {"false", "f", "no", "n", "0", "off"}


class ToBooleanArgs(BaseModel):
    """Arguments the LLM can pass to to_boolean."""

    columns: list[str] = Field(min_length=1, description="Columns to convert to true/false.")
    extra_true: list[str] = Field(default_factory=list, description="More values meaning true, e.g. ['active', 'paid'].")
    extra_false: list[str] = Field(default_factory=list, description="More values meaning false, e.g. ['inactive'].")
    on_error: OnError = Field(
        default="fail",
        description="If a value isn't a yes/no value: 'fail' (stop and show examples, default) or 'set_missing'.",
    )


@register_tool
class ToBooleanTool(BaseDataTool):
    """Maps common yes/no words to a nullable boolean column."""

    name = "to_boolean"
    description = (
        "Convert yes/no style columns to true/false. Understands Y/N, T/F, yes/no, true/false, 1/0 and "
        "on/off (any case); add more words with extra_true / extra_false."
    )
    category = ToolCategory.CLEANING
    args_schema = ToBooleanArgs

    def run(self, df: pd.DataFrame, args: ToBooleanArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        true_words = TRUE_WORDS | {text_key(v) for v in args.extra_true}
        false_words = FALSE_WORDS | {text_key(v) for v in args.extra_false}
        if clash := true_words & false_words:
            raise ToolError(f"Value(s) listed as both true and false: {sorted(clash)}")

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns:
            series = df[column]
            if pd.api.types.is_bool_dtype(series):
                report[column] = {"already_boolean": True}
                continue

            present = series[series.notna()]
            keys = present.map(cell_key)
            known = keys.isin(true_words | false_words)
            if (~known).any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, "true/false", present[~known])

            out = pd.Series(pd.NA, index=series.index, dtype="boolean")
            out[known[known].index] = keys[known].isin(true_words)
            df[column] = out
            report[column] = {
                "true": int(out.sum()),
                "false": int((~out).sum()),
                "set_missing": int((~known).sum()),
            }

        lost = sum(r.get("set_missing", 0) for r in report.values())
        summary = f"Converted {len(report)} column(s) to true/false"
        if lost:
            summary += f"; {lost} unknown value(s) are now missing"
        return ToolResult(summary=summary, df=df, details={"columns": report})


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/to_boolean.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "etf": ["Y", "N", "y", None, "N"],
            "active": ["Yes", "no", "TRUE", "off", "1"],
            "flag": [1.0, 0.0, 1.0, None, 0.0],
            "status": ["paid", "unpaid", "paid", "maybe", None],
        }
    )
    tool = ToBooleanTool()

    result = tool.execute(data, {"columns": ["etf", "active", "flag"]})
    print(result.summary, result.details["columns"])
    print(result.df[["etf", "active", "flag"]], "\n")

    try:
        tool.execute(data, {"columns": ["status"], "extra_true": ["paid"], "extra_false": ["unpaid"]})
    except ToolError as err:
        print("error      :", err)
    status = tool.execute(
        data, {"columns": ["status"], "extra_true": ["paid"], "extra_false": ["unpaid"], "on_error": "set_missing"}
    )
    print("set_missing:", status.df["status"].tolist())
