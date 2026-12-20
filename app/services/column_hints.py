"""ColumnHintDetector: finds cleaning problems in a column by dry-running the cleaning tools.

Reusing the real tools (instead of separate detection code) means the profile reports
exactly what the tools would do. A tool that isn't registered is skipped, so removing
a tool never breaks profiling.

Order mirrors the cleaning plan: placeholders -> text -> typos -> type conversion.
"""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.core.exceptions import ToolError
from app.tools.base import ToolResult, category_columns, is_date_like, text_mask
from app.tools.registry import ToolRegistry, tool_registry

ConversionTool = Literal[
    "to_boolean", "convert_types", "parse_duration", "parse_time_of_day", "parse_quantity", "parse_dates"
]
_DURATION_WORDS = r"\d\s*(?:h|hrs?|hours?|days?|d|mins?|minutes?|secs?|seconds?)(?![a-z])"
_COL = "value"  # every dry run works on a one-column frame with this name


class ConversionHint(BaseModel):
    """'This text column is really true/false, numbers or dates.'"""

    tool: ConversionTool
    args: dict[str, Any] = Field(default_factory=dict)  # tool args except 'columns' / 'on_error'
    failure_share: float = 0.0                          # share of values that would become missing
    examples: list[str] = Field(default_factory=list)   # values that would not convert
    new_suffixes: list[str] = Field(default_factory=list)  # renamed/split columns: ['_min'], ['_hour', '_minute']


class ColumnHints(BaseModel):
    """Problems found in one column (all counts are for non-missing values)."""

    placeholder_count: int = 0                                  # 'N/A', 'null', ' ' ... really missing
    placeholder_examples: list[str] = Field(default_factory=list)  # e.g. ["' '", "'N/A'"]
    whitespace_values: int = 0                                  # extra spaces / odd unicode
    typo_variants: int = 0                                      # spellings fix_category_typos would merge
    typo_examples: dict[str, str] = Field(default_factory=dict)
    rare_categories: int = 0                                    # categories under RARE_SHARE of rows
    conversion: ConversionHint | None = None
    problem: str | None = None                                  # e.g. mixed day/month order


class ColumnHintDetector:
    """Runs the cleaning tools on a copy of one column and records what they would change."""

    SAMPLE_SIZE = 20_000      # type checks run on at most this many values
    MAX_FAILURE_SHARE = 0.05  # suggest a conversion if at most 5% of values would fail
    MOSTLY_NUMBERS = 0.5      # no conversion fits, but at least this share are numbers -> ask the user
    EXPLAINED_REFUSALS = {"parse_dates", "convert_types"}  # their refusals help the user; others just mean "no"
    RARE_SHARE = 0.01

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self._registry = registry or tool_registry
        if not len(self._registry):
            self._registry.discover()

    def detect(self, series: pd.Series) -> ColumnHints:
        hints = ColumnHints()
        frame = series.dropna().to_frame(_COL).reset_index(drop=True)
        if frame.empty or not text_mask(frame[_COL]).any():
            return hints  # these problems only exist in text values

        if result := self._dry_run("standardize_missing", frame, {}):
            hints.placeholder_count = result.details["total_replaced"]
            hints.placeholder_examples = result.details["columns"].get(_COL, {}).get("examples", [])
            frame = result.df.dropna().reset_index(drop=True)
        if frame.empty:
            return hints
        if result := self._dry_run("normalize_text", frame, {}):
            hints.whitespace_values = sum(c["values_changed"] for c in result.details["columns"].values())
            frame = result.df

        self._conversion_hint(frame, hints, str(series.name))
        # Typos / rare values only matter for real categories, not for columns about to become
        # true/false, numbers or dates ('y' vs 'Y' is not a typo in a yes/no column).
        if hints.conversion is None and category_columns(frame):
            self._category_hints(frame, hints)
        return hints

    # ------------------------------------------------------------------
    def _category_hints(self, frame: pd.DataFrame, hints: ColumnHints) -> None:
        if result := self._dry_run("fix_category_typos", frame, {}):
            mapping = result.details["columns"].get(_COL, {}).get("mapping", {})
            hints.typo_variants = len(mapping)
            hints.typo_examples = dict(list(mapping.items())[:5])
        share = frame[_COL].value_counts(normalize=True)
        hints.rare_categories = int((share < self.RARE_SHARE).sum())

    def _conversion_hint(self, frame: pd.DataFrame, hints: ColumnHints, column: str) -> None:
        """Try the conversions from strictest to loosest; keep the first that fits:
        true/false, numbers ('.' then ',' decimals), durations, k/M/B amounts, time of day,
        numbers with a unit, dates. Durations and k/M/B are only tried when the values clearly
        use them, so '5m' (minutes? metres?) never becomes 5 million."""
        sample = frame if len(frame) <= self.SAMPLE_SIZE else frame.sample(self.SAMPLE_SIZE, random_state=0)
        values = sample[_COL]
        candidates: list[tuple[ConversionTool, dict[str, Any]]] = [
            ("to_boolean", {}),
            ("convert_types", {"to": "number"}),
            ("convert_types", {"to": "number", "decimal_separator": ","}),
        ]
        if _share(values, _DURATION_WORDS) > 0.5:
            candidates.append(("parse_duration", {}))
        if _has_scale_suffix(values):
            candidates.append(("convert_types", {"to": "number", "scale_suffixes": True}))
        candidates += [("parse_time_of_day", {}), ("parse_quantity", {})]
        if is_date_like(values):
            candidates.append(("parse_dates", {}))
        numeric_share = 0.0

        for tool, args in candidates:
            try:
                result = self._dry_run(tool, sample, {**args, "on_error": "set_missing"}, raise_errors=True)
            except ToolError as exc:  # mixed day/month order, or a code with leading zeros: tell the user
                if tool in self.EXPLAINED_REFUSALS:
                    hints.problem = exc.message.replace(f"'{_COL}'", f"'{column}'")
                continue
            if result is None:
                continue
            if tool == "parse_quantity" and _units(result) == {"m"}:  # minutes or metres? don't guess
                hints.problem = f"'{column}' uses 'm': minutes or metres? Say which, and it can become a number"
                continue
            column_after = next(iter(result.df.columns))  # some tools rename ('value' -> 'value_min')
            failed = result.df[column_after].isna()  # every value was present before the dry run
            share = float(failed.mean())
            if tool == "convert_types" and not args.get("scale_suffixes"):
                numeric_share = max(numeric_share, 1 - share)
            if share > self.MAX_FAILURE_SHARE:
                continue
            if tool == "convert_types" and (result.df[column_after].dropna() % 1 == 0).all():
                args = {**args, "to": "integer"}
            hints.conversion = ConversionHint(
                tool=tool,
                args=args,
                failure_share=round(share, 4),
                examples=sorted({str(v) for v in sample.loc[failed, _COL]})[:5],
                new_suffixes=[str(c)[len(_COL):] for c in result.df.columns if str(c) != _COL],
            )
            return

        if numeric_share >= self.MOSTLY_NUMBERS and not hints.problem:
            numbers = pd.to_numeric(values, errors="coerce")
            examples = sorted({str(v) for v in values[numbers.isna()]})[:3]
            hints.problem = (
                f"{numeric_share:.0%} of values are numbers, but some are not (e.g. {examples}): "
                "fix them, or say they can become missing"
            )

    def _dry_run(
        self, name: str, frame: pd.DataFrame, args: dict[str, Any], raise_errors: bool = False
    ) -> ToolResult | None:
        """Run a tool on the one-column frame; None if the tool is missing or refuses."""
        if not self._registry.has(name):
            return None
        try:
            return self._registry.get(name).execute(frame, {"columns": [_COL], **args})
        except ToolError:
            if raise_errors:
                raise
            return None


def _units(result: ToolResult) -> set[str]:
    return {str(c.get("unit")) for c in result.details.get("columns", {}).values()}

def _share(values: pd.Series, pattern: str) -> float:
    """Share of values containing the pattern (case ignored)."""
    return float(values.astype(str).str.contains(pattern, case=False, regex=True).mean())


def _has_scale_suffix(values: pd.Series) -> bool:
    """'1.2k', '3M', '2B' - but not when the only suffix is lowercase 'm' (minutes? metres?)."""
    suffixes = values.astype(str).str.extract(r"\d\s*([kKmMbB])\s*$")[0].dropna()
    return not suffixes.empty and set(suffixes) != {"m"}

# ----------------------------------------------------------------------
# Manual check:  python app/services/column_hints.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    detector = ColumnHintDetector()
    examples = {
        "placeholders": pd.Series(["Q", " ", "G", "N/A", "Q", "S", "null"] * 20),
        "typos": pd.Series(["Delhi"] * 30 + ["Dehli", "delhi ", "Mumbai"] * 10),
        "yes_no": pd.Series(["Y", "N", "Y", "y", None] * 20),
        "numbers": pd.Series(["$1,200", "300", "(20)", "45", "abc"] + ["10"] * 95),
        "integers": pd.Series(["1", "2", "3", "N/A"] * 25),
        "euro": pd.Series(["1.234,5", "10,5", "3"] * 30),
        "dates": pd.Series(["13/01/2024", "02/03/2024", "25/12/2023"] * 30),
        "mixed_dates": pd.Series(["13/01/2024", "01/13/2024"] * 30, name="signup"),
        "free_text": pd.Series([f"note {i}" for i in range(100)]),
        "numeric": pd.Series(range(100)),
    }
    for name, series in examples.items():
        hints = detector.detect(series)
        print(f"{name:13}", hints.model_dump(exclude_defaults=True))
