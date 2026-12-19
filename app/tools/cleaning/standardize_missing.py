"""Tool: turn placeholder text such as "N/A", "null", "-" or " " into real missing values.

CSV files often say "no value" in many ways. Until these become real missing
values (NaN), profiling undercounts missing data and fill_missing skips them.
"""

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.tools.base import BaseDataTool, ToolCategory, ToolResult, text_mask
from app.tools.registry import register_tool

# Compared after trimming spaces and lower-casing, so "N/A ", "n/a" and "NA" all match.
DEFAULT_TOKENS = (
    "", "na", "n/a", "#n/a", "nan", "null", "none", "nil",
    "-", "--", "?", "missing", "undefined", "not available",
)


class StandardizeMissingArgs(BaseModel):
    """Arguments the LLM can pass to standardize_missing."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to check. Leave empty to check every column that holds text.",
    )
    extra_tokens: list[str] = Field(
        default_factory=list,
        description="More values that mean 'missing' in this dataset, e.g. ['unknown', '0000']. "
        "Matched ignoring case and surrounding spaces.",
    )


@register_tool
class StandardizeMissingTool(BaseDataTool):
    """Replaces 'no value' placeholders in text values with NaN."""

    name = "standardize_missing"
    description = (
        "Turn placeholder values that mean 'no value' (blank or space-only text, 'N/A', 'null', "
        "'none', '-', '?', ...) into real missing values, so they are counted and filled correctly. "
        "Run this before fill_missing and convert_types."
    )
    category = ToolCategory.CLEANING
    args_schema = StandardizeMissingArgs

    def run(self, df: pd.DataFrame, args: StandardizeMissingArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        tokens = {t.strip().lower() for t in (*DEFAULT_TOKENS, *args.extra_tokens)}

        replaced: dict[str, dict[str, Any]] = {}
        for column in args.columns or list(df.columns):
            series = df[column]
            is_text = text_mask(series)
            if not is_text.any():
                continue  # numeric/date columns can't hold "N/A"
            normalized = series[is_text].str.strip().str.lower()
            hits = normalized[normalized.isin(tokens)].index
            if hits.empty:
                continue
            # repr() makes invisible values visible in the UI: ' ' instead of an empty-looking cell.
            examples = sorted({repr(v) for v in series.loc[hits]})[:5]
            df.loc[hits, column] = None
            replaced[column] = {"replaced": len(hits), "examples": examples}

        total = sum(r["replaced"] for r in replaced.values())
        summary = (
            f"Marked {total} placeholder value(s) as missing in {len(replaced)} column(s)"
            if total
            else "No placeholder values found"
        )
        return ToolResult(summary=summary, df=df, details={"columns": replaced, "total_replaced": total})


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/standardize_missing.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "city": ["Delhi", " ", "N/A", "Pune", "null"],
            "status": ["ok", "-", "unknown", "ok", "?"],
            "amount": [10, None, 5, 7, 1],
        }
    )
    tool = StandardizeMissingTool()

    result = tool.execute(data)
    print(result.summary, result.details["columns"])
    print(result.df, "\n")

    extra = tool.execute(data, {"columns": ["status"], "extra_tokens": ["unknown"]})
    print("extra tokens:", extra.summary, extra.details["columns"])
