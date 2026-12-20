"""ProfilingService: describes a dataset for the UI profile card and for planning.

For each column: kind (numeric / categorical / datetime / boolean / text / empty),
missing values, unique count, samples, stats or top values, hints (what the cleaning
tools would change, from ColumnHintDetector) and flags:
    identifier        - looks like an ID (exclude from modelling)
    possible_leakage  - may reveal the outcome (e.g. churn_date)
    constant          - only one value
    high_missing      - 50%+ missing (placeholders such as 'N/A' count as missing)
    missing_tokens    - text placeholders that mean 'missing'
    whitespace_issues - extra spaces / odd characters
    category_variants - spelling variants of the same category
    rare_categories   - 2+ categories under 1% of rows
    boolean_like / numeric_as_text / date_as_text - text that is really true-false / numbers / dates
    skewed            - numeric column with |skew| > 1
    outliers          - numeric values outside the IQR fences (count in `outliers`)
    near_constant     - one value in 99.5%+ of rows
    whole_number      - decimal column whose values are all whole (100.0 -> 100)
    not_applicable    - missing exactly for some values of another column (see `missing_when`)
    redundant         - repeats an earlier column in 99%+ of rows (see `same_as`)
Dataset level: target class balance, an imbalanced_target flag and dataset_type
(modeling = has a target, reference = a lookup list with one ID per row, general).
"""

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.services.column_hints import ColumnHintDetector, ColumnHints
from app.tools.base import is_date_like, to_python

ColumnKind = Literal["numeric", "categorical", "datetime", "boolean", "text", "empty"]


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: ColumnKind
    missing: int
    missing_pct: float
    unique: int
    sample_values: list[Any] = Field(default_factory=list)
    stats: dict[str, float] = Field(default_factory=dict)       # numeric: min/max/mean/median/std
    top_values: dict[str, int] = Field(default_factory=dict)    # categorical: most frequent values
    flags: list[str] = Field(default_factory=list)
    hints: ColumnHints = Field(default_factory=ColumnHints)
    outliers: int = 0                                  # numeric: values outside the IQR fences
    missing_when: dict[str, list[str]] | None = None   # e.g. {"Listing Exchange": ["A", "N", "P", "Z"]}
    same_as: str | None = None                         # an earlier column with (almost) the same values

    @property
    def effective_missing(self) -> int:
        """Missing values once placeholders such as 'N/A' or ' ' count as missing."""
        return self.missing + self.hints.placeholder_count


class DatasetProfile(BaseModel):
    dataset_name: str
    rows: int
    column_count: int
    duplicate_rows: int
    missing_cells: int
    target_guess: str | None
    target_balance: dict[str, float] | None = None  # class shares, classification targets only
    imbalanced_target: bool = False
    dataset_type: Literal["modeling", "reference", "general"] = "general"
    columns: list[ColumnProfile]

    def to_card(self) -> dict[str, Any]:
        """Compact version for the UI profile card."""
        return {
            "dataset": self.dataset_name,
            "rows": self.rows,
            "columns": self.column_count,
            "duplicate_rows": self.duplicate_rows,
            "missing_cells": self.missing_cells,
            "target_guess": self.target_guess,
            "target_balance": self.target_balance,
            "imbalanced_target": self.imbalanced_target,
            "dataset_type": self.dataset_type,
            "column_summary": [
                {
                    "name": c.name, "kind": c.kind, "missing": c.missing, "unique": c.unique, "flags": c.flags,
                    "outliers": c.outliers, "missing_when": c.missing_when, "same_as": c.same_as,
                }
                for c in self.columns
            ],
        }


class ProfilingService:
    """Builds a DatasetProfile from a DataFrame."""

    # Most likely target names first: an outcome/label column beats a 'price' column.
    TARGET_NAMES = (
        re.compile(r"^(target|label|outcome|class|y)$", re.I),
        re.compile(r"^churn(ed)?$", re.I),
        re.compile(r"^(sales|revenue|price)$", re.I),
    )
    ID_NAMES = re.compile(r"^(id|uuid|index|email|phone|name)$|(_|^)id$|customer.?id$|order.?id$", re.I)
    LEAKAGE_NAMES = re.compile(r"closed_at|account_closed|cancell?ation_date|churn_date|after_|outcome_date", re.I)
    IMBALANCE_SHARE = 0.2  # smallest class under 20% -> imbalanced
    SKEW_LIMIT = 1.0
    MIN_SKEW_UNIQUE = 10   # skew means little for binary / few-valued columns
    MAX_CLASSES = 20       # more distinct target values = regression, no balance check
    OUTLIER_IQR = 1.5            # Tukey's rule: outside Q1 - 1.5*IQR .. Q3 + 1.5*IQR
    NEAR_CONSTANT_SHARE = 0.995  # one value in 99.5%+ of rows
    REDUNDANT_SHARE = 0.99       # same value as another column in 99%+ of rows
    MAX_GROUP_VALUES = 20        # only small categories can "explain" missing values
    MIN_PATTERN_ROWS = 30        # fewer missing rows than this can match a category by chance
    RELATION_SAMPLE = 5_000      # column-vs-column comparison runs on at most this many rows
    CONVERSION_FLAGS = {
        "to_boolean": "boolean_like",
        "convert_types": "numeric_as_text",
        "parse_dates": "date_as_text",
        "parse_duration": "duration_as_text",
        "parse_time_of_day": "time_as_text",
        "parse_quantity": "quantity_as_text",
    }

    def __init__(self, detector: ColumnHintDetector | None = None) -> None:
        self._detector = detector or ColumnHintDetector()

    def profile(self, df: pd.DataFrame, dataset_name: str = "dataset") -> DatasetProfile:
        rows = len(df)
        columns = [self._column(df[c], rows) for c in df.columns]
        self._relations(df, columns)
        target = next(
            (str(c) for pattern in self.TARGET_NAMES for c in df.columns if pattern.match(str(c))), None
        )
        balance = self._target_balance(df, target)
        return DatasetProfile(
            dataset_name=dataset_name,
            rows=rows,
            column_count=len(df.columns),
            duplicate_rows=int(df.duplicated().sum()),
            missing_cells=int(df.isna().sum().sum()),
            target_guess=target,
            target_balance=balance,
            imbalanced_target=bool(balance) and min(balance.values()) < self.IMBALANCE_SHARE,
            dataset_type=self._dataset_type(target, columns),
            columns=columns,
        )

    # ------------------------------------------------------------------
    # Per column
    # ------------------------------------------------------------------
    def _column(self, series: pd.Series, rows: int) -> ColumnProfile:
        name = str(series.name)
        non_null = series.dropna()
        kind = self._kind(series)
        missing = int(series.isna().sum())
        unique = int(non_null.nunique())

        profile = ColumnProfile(
            name=name,
            dtype=str(series.dtype),
            kind=kind,
            missing=missing,
            missing_pct=round(100 * missing / rows, 1) if rows else 0.0,
            unique=unique,
            sample_values=[to_python(v) for v in non_null.unique()[:3]],
        )
        if kind == "numeric" and not non_null.empty:
            profile.stats = {
                key: round(float(value), 4)
                for key, value in {
                    "min": non_null.min(), "max": non_null.max(), "mean": non_null.mean(),
                    "median": non_null.median(), "std": non_null.std(), "skew": non_null.skew(),
                }.items()
                if pd.notna(value)
            }
            if unique > self.MIN_SKEW_UNIQUE:  # 0/1 or few-valued columns have no real outliers
                profile.outliers = self._outliers(non_null)
        if kind in ("categorical", "boolean"):
            profile.top_values = {str(k): int(v) for k, v in non_null.value_counts().head(5).items()}

        profile.hints = self._detector.detect(series)
        effective_pct = round(100 * profile.effective_missing / rows, 1) if rows else 0.0
        profile.flags = self._flags(name, unique, effective_pct, profile)
        if kind == "text" and unique == rows and "identifier" not in profile.flags:  # e.g. Symbol
            profile.flags.append("identifier")
        if unique > 1 and non_null.value_counts(normalize=True).iloc[0] >= self.NEAR_CONSTANT_SHARE:
            profile.flags.append("near_constant")
        if pd.api.types.is_float_dtype(series) and not non_null.empty and (non_null % 1 == 0).all():
            profile.flags.append("whole_number")
        if profile.outliers:
            profile.flags.append("outliers")
        return profile

    def _kind(self, series: pd.Series) -> ColumnKind:
        non_null = series.dropna()
        if non_null.empty:
            return "empty"
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        if pd.api.types.is_datetime64_any_dtype(series) or is_date_like(non_null):
            return "datetime"
        unique = non_null.nunique()
        return "categorical" if unique <= 20 or unique / len(non_null) <= 0.5 else "text"

    def _flags(self, name: str, unique: int, missing_pct: float, profile: ColumnProfile) -> list[str]:
        flags = []
        if self.ID_NAMES.search(name):
            flags.append("identifier")
        if self.LEAKAGE_NAMES.search(name):
            flags.append("possible_leakage")
        if unique == 1:
            flags.append("constant")
        if missing_pct >= 50:
            flags.append("high_missing")

        hints = profile.hints
        if hints.placeholder_count:
            flags.append("missing_tokens")
        if hints.whitespace_values:
            flags.append("whitespace_issues")
        if hints.typo_variants:
            flags.append("category_variants")
        if hints.rare_categories >= 2:
            flags.append("rare_categories")
        if hints.conversion:
            flags.append(self.CONVERSION_FLAGS[hints.conversion.tool])
        if profile.kind == "numeric" and unique > self.MIN_SKEW_UNIQUE and abs(profile.stats.get("skew", 0)) > self.SKEW_LIMIT:
            flags.append("skewed")
        return flags

    def _target_balance(self, df: pd.DataFrame, target: str | None) -> dict[str, float] | None:
        """Class shares of a classification target (None for regression / no target)."""
        if target is None:
            return None
        values = df[target].dropna()
        if values.empty or values.nunique() > self.MAX_CLASSES:
            return None
        return {str(k): round(float(v), 4) for k, v in values.value_counts(normalize=True).items()}

    # ------------------------------------------------------------------
    # Across columns / whole dataset
    # ------------------------------------------------------------------
    @classmethod
    def _outliers(cls, values: pd.Series) -> int:
        """Values outside the IQR fences (0 when the middle half has no spread)."""
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            return 0
        return int(((values < q1 - cls.OUTLIER_IQR * iqr) | (values > q3 + cls.OUTLIER_IQR * iqr)).sum())

    def _relations(self, df: pd.DataFrame, columns: list[ColumnProfile]) -> None:
        """Column-vs-column checks.

        not_applicable: a column is missing EXACTLY for some values of a small, complete column
                        (Market Category is empty for every non-NASDAQ listing) -> 'not applicable', not missing.
        redundant:      a column repeats an earlier one in 99%+ of rows (NASDAQ Symbol ~ Symbol).
        """
        missing = {c.name: _missing_mask(df[c.name]) for c in columns}
        max_groups = min(self.MAX_GROUP_VALUES, len(df) // 10)  # each category needs ~10+ rows on average
        groupers = [c.name for c in columns if 1 < c.unique <= max_groups and not missing[c.name].any()]
        for c in columns:
            mask = missing[c.name]
            if mask.sum() < self.MIN_PATTERN_ROWS or mask.all():
                continue
            for g in groupers:  # full data: this claim must be exact
                share = mask.groupby(df[g]).mean()
                if share.isin([0.0, 1.0]).all():
                    c.missing_when = {g: sorted(str(v) for v in share[share == 1.0].index)}
                    c.flags.append("not_applicable")
                    break

        sample = df if len(df) <= self.RELATION_SAMPLE else df.sample(self.RELATION_SAMPLE, random_state=0)
        skip = {"constant", "near_constant"}  # Y/N columns that are almost all 'N' would 'match' each other
        for i, c in enumerate(columns):
            if skip & set(c.flags):
                continue
            for earlier in columns[:i]:
                if skip & set(earlier.flags):
                    continue
                both = ~missing[c.name].loc[sample.index] & ~missing[earlier.name].loc[sample.index]
                if both.mean() < 0.5:
                    continue
                same = sample.loc[both, c.name].astype(str) == sample.loc[both, earlier.name].astype(str)
                if same.mean() >= self.REDUNDANT_SHARE:
                    c.same_as = earlier.name
                    c.flags.append("redundant")
                    break

    @staticmethod
    def _dataset_type(target: str | None, columns: list[ColumnProfile]) -> str:
        """modeling = has a target; reference = no target but one ID per row (a lookup list)."""
        if target:
            return "modeling"
        return "reference" if any("identifier" in c.flags for c in columns) else "general"


def _missing_mask(series: pd.Series) -> pd.Series:
    """Missing, or text that is only spaces (the blank placeholders standardize_missing removes)."""
    return series.isna() | series.map(lambda v: isinstance(v, str) and not v.strip())


# ----------------------------------------------------------------------
# Manual check:  python app/services/profiling_service.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json

    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3, 4, 5, 6, 7],
            "plan": ["basic", "pro", "pro", "N/A", "basic ", "pro", "Basic", "bsic"],
            "months": [12, 30, 30, None, 5, 8, 200, 3],
            "price": ["$10", "$30", "$30", "$12", "-", "$8", "$9", "$11"],
            "autopay": ["Y", "N", "N", "Y", "Y", None, "N", "Y"],
            "signup_date": ["2025-01-03", "2025-02-11", "2025-02-11", "2025-03-09", None, "2025-04-20",
                            "2025-05-01", "2025-05-09"],
            "churn_date": [None, "2025-06-01", "2025-06-01", None, None, None, None, None],
            "churned": [0, 1, 1, 0, 0, 0, 0, 0],
        }
    )
    profile = ProfilingService().profile(data, "customers.csv")

    print(json.dumps(profile.to_card(), indent=2))
    for name in ("plan", "price", "autopay"):
        column = next(c for c in profile.columns if c.name == name)
        print(f"\n{name} hints:", column.hints.model_dump(exclude_defaults=True),
              "| effective missing:", column.effective_missing)
