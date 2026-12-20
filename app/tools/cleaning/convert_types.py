"""Tool: change column types, e.g. numbers stored as text ("1,234", "$50", "45%")."""

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, OnError, ToolCategory, ToolResult, raise_conversion_error
from app.tools.registry import register_tool

Target = Literal["number", "integer", "text", "category"]

Decimal = Literal[".", ","]

_NOISE = re.compile(r"[\s$€£¥₹]")  # spaces and currency signs; never meaningful in a number
_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}

# A well-formed number for each decimal mark. Thousands separators must sit between groups of
# exactly 3 digits, so "1,234,567" is accepted but "10,5" (with '.' decimals) is rejected
# instead of silently becoming 105.
_WELL_FORMED: dict[str, re.Pattern[str]] = {
    ".": re.compile(r"[-+]?((\d{1,3}(,\d{3})+|\d+)(\.\d*)?|\.\d+)([eE][-+]?\d+)?"),
    ",": re.compile(r"[-+]?((\d{1,3}(\.\d{3})+|\d+)(,\d*)?|,\d+)([eE][-+]?\d+)?"),
}


class ConvertTypesArgs(BaseModel):
    """Arguments the LLM can pass to convert_types."""

    columns: list[str] = Field(min_length=1, description="Columns to convert.")
    to: Target = Field(
        description="'number' (decimal), 'integer' (whole numbers; missing allowed), 'text' or 'category'.",
    )
    on_error: OnError = Field(
        default="fail",
        description="If a value can't be converted: 'fail' (stop and show examples, default) "
        "or 'set_missing' (turn those values into missing).",
    )
    percent_as_fraction: bool = Field(
        default=False,
        description="For 'number': read '45%' as 0.45 instead of 45.",
    )
    decimal_separator: Decimal = Field(
        default=".",
        description="Decimal mark used in the text: '.' (1,234.5) or ',' (European style 1.234,5).",
    )
    scale_suffixes: bool = Field(
        default=False,
        description="For 'number'/'integer': read k/m/b suffixes, e.g. '1.2k' -> 1200, '3M' -> 3000000.",
    )
    allow_leading_zeros: bool = Field(
        default=False,
        description="Convert values like '00501' anyway. By default they are refused: leading zeros "
        "usually mean a code (ZIP, PIN, ID) and a number would lose them.",
    )


@register_tool
class ConvertTypesTool(BaseDataTool):
    """Converts columns to number / integer / text / category and reports failures."""

    name = "convert_types"
    description = (
        "Change the type of columns. 'number' and 'integer' understand text such as '1,234', '$50', "
        "'€ 7.5', '45%' and '(20)' (negative); European '1.234,5' with decimal_separator=','; "
        "'1.2k' / '3M' with scale_suffixes. Values that can't be converted are reported, never guessed. "
        "Dates and true/false columns are handled by other tools."
    )
    category = ToolCategory.CLEANING
    args_schema = ConvertTypesArgs

    def run(self, df: pd.DataFrame, args: ConvertTypesArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns:
            before = df[column]
            if args.to in ("number", "integer") and not args.allow_leading_zeros:
                self._refuse_codes(column, before)
            after, failed = self._convert(before, args)

            if failed.any() and args.on_error == "fail":
                raise_conversion_error(self.name, column, args.to, before[failed])

            df[column] = after
            report[column] = {"from": str(before.dtype), "to": str(after.dtype), "set_missing": int(failed.sum())}

        lost = sum(r["set_missing"] for r in report.values())
        summary = f"Converted {len(report)} column(s) to {args.to}"
        if lost:
            summary += f"; {lost} value(s) could not be converted and are now missing"
        return ToolResult(summary=summary, df=df, details={"columns": report})

    # ------------------------------------------------------------------
    @staticmethod
    def _refuse_codes(column: str, series: pd.Series) -> None:
        """Values like '00501' are codes (ZIP, PIN, ID): a number would silently drop the zeros."""
        if pd.api.types.is_numeric_dtype(series):
            return
        zeros = series.astype("string").str.strip().str.fullmatch(r"[-+]?0\d+", na=False)
        if zeros.any():
            raise ToolError(
                f"'{column}' has values with leading zeros (e.g. '{series[zeros].iloc[0]}'): it looks like a code "
                "(ZIP, PIN, ID), and a number would lose the zeros. Kept as text."
            )

    def _convert(self, series: pd.Series, args: ConvertTypesArgs) -> tuple[pd.Series, pd.Series]:
        """Return (converted series, mask of values that failed). One branch per target type."""
        no_failures = pd.Series(False, index=series.index)
        match args.to:
            case "number" | "integer":
                return self._to_number(series, args)
            case "text":
                return series.astype("string"), no_failures
            case "category":
                return series.astype("category"), no_failures

    def _to_number(self, series: pd.Series, args: ConvertTypesArgs) -> tuple[pd.Series, pd.Series]:
        if pd.api.types.is_numeric_dtype(series):
            numbers = series.astype(float)
            failed = pd.Series(False, index=series.index)
        else:
            text = series.astype("string").str.strip()
            negative = text.str.fullmatch(r"\(.*\)", na=False)  # accounting style: (20) = -20
            percent = text.str.endswith("%", na=False)
            core = text.str.replace(_NOISE, "", regex=True).str.strip("()%")
            core, multiplier = self._split_suffix(core) if args.scale_suffixes else (core, 1.0)

            # Only well-formed values are parsed; anything else becomes a reported failure.
            well_formed = core.str.fullmatch(_WELL_FORMED[args.decimal_separator].pattern, na=False)
            thousands = "," if args.decimal_separator == "." else "."
            canonical = core.str.replace(thousands, "", regex=False).str.replace(
                args.decimal_separator, ".", regex=False
            )
            numbers = pd.to_numeric(canonical.where(well_formed).astype(object), errors="coerce").astype(float)
            numbers = numbers * multiplier
            numbers = numbers.where(~negative, -numbers)
            if args.percent_as_fraction:
                numbers = numbers.where(~percent, numbers / 100)
            # An empty string is "missing", not a failure (standardize_missing handles those).
            failed = text.notna() & (text != "") & numbers.isna()

        if args.to == "integer":
            fractional = numbers.notna() & (numbers % 1 != 0)
            failed = failed | fractional
            numbers = numbers.where(~fractional).astype("Int64")  # nullable int keeps missing values
        return numbers, failed.astype(bool)

    @staticmethod
    def _split_suffix(core: pd.Series) -> tuple[pd.Series, pd.Series]:
        """'1.2k' -> ('1.2', 1000). Values without a k/m/b suffix keep a multiplier of 1."""
        suffix = core.str[-1:].str.lower()
        has_suffix = suffix.isin(list(_SUFFIX)) & core.str[:-1].str.contains(r"\d", na=False)
        multiplier = suffix.map(_SUFFIX).where(has_suffix, 1.0).astype(float)
        return core.where(~has_suffix, core.str[:-1]), multiplier


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/convert_types.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "price": ["$1,200", "€ 7.5", "(20)", None, "abc"],
            "discount": ["10%", "45%", "0%", "5%", None],
            "qty": ["3", "4", "5.5", "", "7"],
            "plan": ["basic", "pro", "basic", "pro", "basic"],
            "mixed_obj": pd.Series([5, "7", 3.5, "1,200", None], dtype=object),
            "euro": ["1.234,5", "10,5", "3", "1.000.000", None],
            "short": ["1.2k", "3M", "5", "0.5b", None],
        }
    )
    tool = ConvertTypesTool()

    try:
        tool.execute(data, {"columns": ["price"], "to": "number"})
    except ToolError as err:
        print("fail       :", err)

    price = tool.execute(data, {"columns": ["price"], "to": "number", "on_error": "set_missing"})
    print("set_missing:", price.summary, price.df["price"].tolist())

    pct = tool.execute(data, {"columns": ["discount"], "to": "number", "percent_as_fraction": True})
    print("percent    :", pct.df["discount"].tolist())

    qty = tool.execute(data, {"columns": ["qty"], "to": "integer", "on_error": "set_missing"})
    print("integer    :", qty.summary, qty.df["qty"].tolist(), qty.df["qty"].dtype)

    cat = tool.execute(data, {"columns": ["plan"], "to": "category"})
    print("category   :", cat.details["columns"])

    mixed = tool.execute(data, {"columns": ["mixed_obj"], "to": "number"})
    print("object col :", mixed.df["mixed_obj"].tolist(), mixed.df["mixed_obj"].dtype)

    try:  # with the default '.' decimals, "1.234,5" and "10,5" are rejected, not misread
        tool.execute(data, {"columns": ["euro"], "to": "number"})
    except ToolError as err:
        print("euro, '.'  :", err)
    euro = tool.execute(data, {"columns": ["euro"], "to": "number", "decimal_separator": ","})
    print("euro, ','  :", euro.df["euro"].tolist())

    try:
        tool.execute(data, {"columns": ["short"], "to": "number"})
    except ToolError as err:
        print("suffix off :", err)
    short = tool.execute(data, {"columns": ["short"], "to": "number", "scale_suffixes": True})
    print("suffix on  :", short.df["short"].tolist())
