"""Base class and result type for all Tier-1 data tools.

Every tool:
    1. declares `name`, `description`, `category` and `args_schema`
    2. implements `run(df, args)` -> ToolResult

The public entry point is `execute(df, args)`. It validates the arguments,
runs the tool on a COPY of the data and wraps any crash in a ToolError,
so every tool behaves the same way for the executor.
"""

import inspect
import unicodedata
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, ClassVar, Literal

import pandas as pd
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.exceptions import ToolError


class ToolCategory(StrEnum):
    """Groups tools in the registry and in the UI."""

    CLEANING = "cleaning"
    FEATURES = "features"
    ANALYSIS = "analysis"


class ToolResult(BaseModel):
    """What every tool returns.

    Attributes:
        summary: One line for the UI, e.g. "Removed 8 duplicate rows".
        df:      The new DataFrame, or None if the tool didn't change the
                 data (read-only tools such as stats).
        details: Extra JSON-safe data for the UI / logs.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    summary: str
    df: pd.DataFrame | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def changed_data(self) -> bool:
        """True if the tool produced a new version of the data."""
        return self.df is not None


class BaseDataTool(ABC):
    """Abstract base for Tier-1 tools.

    Subclasses must set these class attributes:
        name:        unique snake_case id, also the name the LLM sees
        description: what the tool does (the LLM reads this to choose it)
        category:    a ToolCategory
        args_schema: Pydantic model describing the tool's arguments
    """

    name: ClassVar[str]
    description: ClassVar[str]
    category: ClassVar[ToolCategory]
    args_schema: ClassVar[type[BaseModel]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Fail early (at import time) if a concrete tool forgets a required attribute."""
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        missing = [a for a in ("name", "description", "category", "args_schema") if not hasattr(cls, a)]
        if missing:
            raise TypeError(f"Tool {cls.__name__} is missing class attribute(s): {', '.join(missing)}")

    # ------------------------------------------------------------------
    # Public API (used by the executor)
    # ------------------------------------------------------------------
    def execute(self, df: pd.DataFrame, args: dict[str, Any] | None = None) -> ToolResult:
        """Validate args, run the tool on a copy of `df`, and normalize errors."""
        try:
            parsed = self.args_schema.model_validate(args or {})
        except ValidationError as exc:
            raise ToolError(
                f"Invalid arguments for tool '{self.name}'",
                details={"errors": exc.errors(include_url=False)},
            ) from exc

        try:
            return self.run(df.copy(), parsed)
        except ToolError:
            raise
        except Exception as exc:  # any unexpected crash becomes a clean ToolError
            raise ToolError(f"Tool '{self.name}' failed: {exc}") from exc

    def to_llm_schema(self) -> dict[str, Any]:
        """Tool description in the format `llm.bind_tools(...)` accepts."""
        schema = convert_to_openai_tool(self.args_schema)
        schema["function"]["name"] = self.name
        schema["function"]["description"] = self.description
        return schema

    # ------------------------------------------------------------------
    # To implement in each tool
    # ------------------------------------------------------------------
    @abstractmethod
    def run(self, df: pd.DataFrame, args: BaseModel) -> ToolResult:
        """Do the work. `df` is already a copy, so it is safe to modify."""

    # ------------------------------------------------------------------
    # Helpers shared by all tools
    # ------------------------------------------------------------------
    def require_columns(self, df: pd.DataFrame, columns: list[str] | None) -> None:
        """Raise a clear ToolError if any requested column doesn't exist."""
        unknown = [c for c in (columns or []) if c not in df.columns]
        if unknown:
            raise ToolError(
                f"Unknown column(s) for '{self.name}': {', '.join(unknown)}",
                details={"unknown": unknown, "available": list(df.columns)},
            )


def to_python(value: Any) -> Any:
    """Convert numpy/pandas scalars (np.int64, np.float64...) to plain Python for JSON."""
    return value.item() if hasattr(value, "item") else value


_MONTH = r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"  # 'Jan 15, 2024'


def is_date_like(series: pd.Series) -> bool:
    """True for datetime columns, or text columns whose values mostly parse as dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    values = series.dropna()
    if values.empty or pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = values.astype(str).head(200)
    numeric_date = sample.str.contains(r"\d{1,4}[-/.]\d{1,2}", regex=True)
    worded_date = sample.str.contains(_MONTH, case=False, regex=True) & sample.str.contains(r"\d", regex=True)
    if not (numeric_date | worded_date).mean() > 0.9:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9


OnError = Literal["fail", "set_missing"]  # shared by tools that convert values


def cell_key(value: Any, exact: bool = False) -> str:
    """Text used to match a cell against words: 1.0 -> '1', True -> 'true' (case/spaces ignored unless exact)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value) if exact else text_key(str(value))


def raise_conversion_error(tool: str, column: str, target: str, values: pd.Series) -> None:
    """Stop with a clear message and up to 5 example values that could not be converted."""
    examples = sorted({str(v) for v in values})[:5]
    raise ToolError(
        f"{len(values)} value(s) in '{column}' can't become {target}, e.g. {examples}. "
        "Fix them first, or use on_error='set_missing'.",
        details={"tool": tool, "column": column, "failed": len(values), "examples": examples},
    )


def text_mask(series: pd.Series) -> pd.Series:
    """True where the value is a real string.

    Columns read from CSV can mix strings with numbers or NaN, so text tools touch
    only actual strings and never turn 5 into "5" by accident.
    """
    return series.map(lambda value: isinstance(value, str))


def text_key(value: str) -> str:
    """Comparison key for text: unicode-normalized, case-folded, single spaces.

    ' DELHI', 'delhi' and 'Delhi\u00a0' all give 'delhi'.
    """
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def category_columns(df: pd.DataFrame, max_distinct: int = 200) -> list[str]:
    """Text columns that look like categories: few distinct values, each repeated.

    IDs and free text (almost every value unique) are left out.
    """
    found = []
    for column in df.columns:
        values = df[column][text_mask(df[column])]
        distinct = values.nunique()
        if 0 < distinct <= max_distinct and distinct <= 0.5 * len(values):
            found.append(column)
    return found


# ----------------------------------------------------------------------
# Manual check:  python app/tools/base.py
# ----------------------------------------------------------------------
if __name__ == "__main__":

    class CountRowsArgs(BaseModel):
        """This tool takes no arguments."""

    class CountRowsTool(BaseDataTool):
        """Tiny example tool, defined only for this demo."""

        name = "count_rows"
        description = "Count the rows in the dataset."
        category = ToolCategory.ANALYSIS
        args_schema = CountRowsArgs

        def run(self, df: pd.DataFrame, args: BaseModel) -> ToolResult:
            return ToolResult(summary=f"Dataset has {len(df)} rows", details={"rows": len(df)})

    tool = CountRowsTool()
    result = tool.execute(pd.DataFrame({"a": [1, 2, 3]}))
    print("Result      :", result.summary, result.details)
    print("Changed data:", result.changed_data)
    print("LLM schema  :", tool.to_llm_schema())

    try:
        tool.require_columns(pd.DataFrame({"a": [1]}), ["a", "b"])
    except ToolError as err:
        print("Error check :", err)
