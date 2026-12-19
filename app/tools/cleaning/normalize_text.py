"""Tool: clean text values so spelling variants of the same value become equal.

' Delhi', 'Delhi  ' and 'DELHI' look different to a model. This tool fixes
unicode look-alikes, spaces and (optionally) letter case. Real typos such as
'Dehli' are handled later by fix_category_typos.
"""

import re
import unicodedata
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.tools.base import BaseDataTool, ToolCategory, ToolResult, text_mask
from app.tools.registry import register_tool

Case = Literal["keep", "lower", "upper", "title"]
_SPACES = re.compile(r"\s+")


class NormalizeTextArgs(BaseModel):
    """Arguments the LLM can pass to normalize_text."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to clean. Leave empty to clean every column that holds text.",
    )
    case: Case = Field(
        default="keep",
        description="Letter case: 'keep' (default), 'lower', 'upper' or 'title' ('new delhi' -> 'New Delhi').",
    )


@register_tool
class NormalizeTextTool(BaseDataTool):
    """Trims, collapses spaces, normalizes unicode and optionally changes case."""

    name = "normalize_text"
    description = (
        "Clean text values: fix odd unicode characters (e.g. non-breaking spaces), trim leading and "
        "trailing spaces, collapse repeated spaces, and optionally change letter case, so ' Delhi', "
        "'Delhi  ' and 'DELHI' become one value. Only text values are changed."
    )
    category = ToolCategory.CLEANING
    args_schema = NormalizeTextArgs

    def run(self, df: pd.DataFrame, args: NormalizeTextArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        changed: dict[str, dict[str, Any]] = {}
        for column in args.columns or list(df.columns):
            is_text = text_mask(df[column])
            if not is_text.any():
                continue
            before = df.loc[is_text, column]
            after = self._apply_case(before.map(self._clean), args.case)
            diff = after != before
            if not diff.any():
                continue
            df.loc[is_text, column] = after
            changed[column] = {
                "values_changed": int(diff.sum()),
                # Fewer distinct values = variants were merged; useful to show in the UI.
                "distinct_before": int(before.nunique()),
                "distinct_after": int(after.nunique()),
            }

        total = sum(c["values_changed"] for c in changed.values())
        summary = (
            f"Normalized {total} text value(s) in {len(changed)} column(s)" if total else "Text is already clean"
        )
        return ToolResult(summary=summary, df=df, details={"columns": changed, "case": args.case})

    @staticmethod
    def _clean(value: str) -> str:
        """NFKC turns look-alike characters (non-breaking space, full-width letters) into normal ones."""
        return _SPACES.sub(" ", unicodedata.normalize("NFKC", value)).strip()

    @staticmethod
    def _apply_case(values: pd.Series, case: Case) -> pd.Series:
        match case:
            case "lower":
                return values.str.lower()
            case "upper":
                return values.str.upper()
            case "title":
                return values.str.title()
            case _:
                return values


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/normalize_text.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "city": [" Delhi", "Delhi  ", "DELHI", "new\u00a0delhi", None],
            "mixed": ["  a ", 5, None, "b", 3.2],  # numbers in a text column stay numbers
        }
    )
    tool = NormalizeTextTool()

    keep = tool.execute(data)
    print("keep :", keep.summary, keep.details["columns"])
    print(keep.df, "\n")

    title = tool.execute(data, {"columns": ["city"], "case": "title"})
    print("title:", title.summary, title.details["columns"])
    print(title.df["city"].tolist())
