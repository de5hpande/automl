"""Tool: replace values using an explicit mapping, e.g. Y/Yes/1 -> True, NYC -> New York."""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult, text_key
from app.tools.registry import register_tool


class ValueMapping(BaseModel):
    """One replacement."""

    old: str = Field(description="Value to replace (ignoring case and extra spaces unless exact_match is true).")
    new: bool | int | float | str | None = Field(description="Replacement value; null makes it missing.")


class MapValuesArgs(BaseModel):
    """Arguments the LLM can pass to map_values."""

    columns: list[str] = Field(min_length=1, description="Columns to apply the mapping to.")
    mapping: list[ValueMapping] = Field(
        min_length=1,
        description="Replacements, e.g. [{'old': 'Y', 'new': true}, {'old': 'N', 'new': false}].",
    )
    exact_match: bool = Field(default=False, description="Match values exactly (case and spaces matter).")
    unmatched: Literal["keep", "missing"] = Field(
        default="keep",
        description="Values not in the mapping: 'keep' them (default) or make them 'missing'.",
    )


@register_tool
class MapValuesTool(BaseDataTool):
    """Applies a user-given mapping and tidies the resulting column type."""

    name = "map_values"
    description = (
        "Replace values using an explicit mapping, e.g. 'Y'/'Yes'/'1' -> true, 'NYC' -> 'New York', "
        "'M' -> 'Male'. Matching ignores case and extra spaces by default. If every value ends up "
        "true/false or numeric, the column type is changed to match."
    )
    category = ToolCategory.CLEANING
    args_schema = MapValuesArgs

    def run(self, df: pd.DataFrame, args: MapValuesArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        key = self._key_function(args.exact_match)

        lookup: dict[str, Any] = {}
        for item in args.mapping:
            k = key(item.old)
            if k in lookup and lookup[k] != item.new:
                raise ToolError(f"'{item.old}' is mapped to two different values")
            lookup[k] = item.new

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns:
            out = df[column].astype(object)  # object so any replacement type fits
            present = out[out.notna()]
            keys = present.map(key)
            matched = keys[keys.isin(lookup.keys())]
            out.loc[matched.index] = matched.map(lookup)

            cleared = 0
            if args.unmatched == "missing":
                others = present.index.difference(matched.index)
                out.loc[others] = None
                cleared = len(others)

            df[column] = self._tidy_type(out)
            report[column] = {"replaced": len(matched), "set_missing": cleared, "dtype": str(df[column].dtype)}

        total = sum(r["replaced"] for r in report.values())
        summary = f"Replaced {total} value(s) in {len(report)} column(s)"
        cleared = sum(r["set_missing"] for r in report.values())
        if cleared:
            summary += f"; {cleared} unmatched value(s) set to missing"
        return ToolResult(summary=summary, df=df, details={"columns": report})

    @staticmethod
    def _key_function(exact: bool):
        """Turn any cell value into the text used for matching (1.0 -> '1', so numeric 1/0 columns work)."""

        def as_text(value: Any) -> str:
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            return str(value) if exact else text_key(str(value))

        return as_text

    @staticmethod
    def _tidy_type(out: pd.Series) -> pd.Series:
        """All true/false -> nullable boolean; otherwise let pandas pick (numbers -> float/int, text -> str)."""
        values = out.dropna()
        if not values.empty and values.map(pd.api.types.is_bool).all():
            return out.astype("boolean")
        return out.infer_objects()


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/map_values.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "subscribed": ["Y", "yes ", "N", "no", None, "maybe"],
            "flag": [1, 0, 1, 1, 0, None],
            "city": ["NYC", "nyc", "Boston", "LA", "Boston", "NYC"],
        }
    )
    tool = MapValuesTool()

    yes_no = [{"old": o, "new": n} for o, n in (("Y", True), ("yes", True), ("N", False), ("no", False))]
    r = tool.execute(data, {"columns": ["subscribed"], "mapping": yes_no, "unmatched": "missing"})
    print("bool  :", r.summary, r.df["subscribed"].tolist(), r.df["subscribed"].dtype)

    r = tool.execute(data, {"columns": ["flag"], "mapping": [{"old": "1", "new": True}, {"old": "0", "new": False}]})
    print("flag  :", r.df["flag"].tolist(), r.df["flag"].dtype)

    r = tool.execute(
        data,
        {"columns": ["city"], "mapping": [{"old": "NYC", "new": "New York"}, {"old": "LA", "new": "Los Angeles"}]},
    )
    print("city  :", r.summary, r.df["city"].tolist())

    try:
        tool.execute(data, {"columns": ["city"], "mapping": [{"old": "NYC", "new": "A"}, {"old": "nyc", "new": "B"}]})
    except ToolError as err:
        print("error :", err)
