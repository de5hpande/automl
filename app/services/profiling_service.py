"""ProfilingService: describes a dataset for the UI profile card and for planning.

For each column: kind (numeric / categorical / datetime / boolean / text / empty),
missing values, unique count, samples, stats or top values, and flags:
    identifier        - looks like an ID (exclude from modelling)
    possible_leakage  - may reveal the outcome (e.g. churn_date)
    constant          - only one value
    high_missing      - 50%+ missing
"""

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from app.tools.base import to_python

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


class DatasetProfile(BaseModel):
    dataset_name: str
    rows: int
    column_count: int
    duplicate_rows: int
    missing_cells: int
    target_guess: str | None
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
            "column_summary": [
                {"name": c.name, "kind": c.kind, "missing": c.missing, "unique": c.unique, "flags": c.flags}
                for c in self.columns
            ],
        }


class ProfilingService:
    """Builds a DatasetProfile from a DataFrame."""

    TARGET_NAMES = re.compile(r"^(churn(ed)?|target|label|outcome|class|y|sales|revenue|price)$", re.I)
    ID_NAMES = re.compile(r"^(id|uuid|index|email|phone|name)$|(_|^)id$|customer.?id$|order.?id$", re.I)
    LEAKAGE_NAMES = re.compile(r"closed_at|account_closed|cancell?ation_date|churn_date|after_|outcome_date", re.I)

    def profile(self, df: pd.DataFrame, dataset_name: str = "dataset") -> DatasetProfile:
        rows = len(df)
        columns = [self._column(df[c], rows) for c in df.columns]
        target = next((str(c) for c in df.columns if self.TARGET_NAMES.match(str(c))), None)
        return DatasetProfile(
            dataset_name=dataset_name,
            rows=rows,
            column_count=len(df.columns),
            duplicate_rows=int(df.duplicated().sum()),
            missing_cells=int(df.isna().sum().sum()),
            target_guess=target,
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
                    "median": non_null.median(), "std": non_null.std(),
                }.items()
                if pd.notna(value)
            }
        if kind in ("categorical", "boolean"):
            profile.top_values = {str(k): int(v) for k, v in non_null.value_counts().head(5).items()}

        profile.flags = self._flags(name, kind, unique, profile.missing_pct)
        return profile

    def _kind(self, series: pd.Series) -> ColumnKind:
        non_null = series.dropna()
        if non_null.empty:
            return "empty"
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        if self._looks_like_dates(non_null):
            return "datetime"
        unique = non_null.nunique()
        return "categorical" if unique <= 20 or unique / len(non_null) <= 0.5 else "text"

    @staticmethod
    def _looks_like_dates(values: pd.Series) -> bool:
        """True if most text values parse as dates (checked on a sample)."""
        sample = values.astype(str).head(200)
        if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}", regex=True).mean() > 0.9:
            return False
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return parsed.notna().mean() > 0.9

    def _flags(self, name: str, kind: ColumnKind, unique: int, missing_pct: float) -> list[str]:
        flags = []
        if self.ID_NAMES.search(name):
            flags.append("identifier")
        if self.LEAKAGE_NAMES.search(name):
            flags.append("possible_leakage")
        if unique == 1:
            flags.append("constant")
        if missing_pct >= 50:
            flags.append("high_missing")
        return flags


# ----------------------------------------------------------------------
# Manual check:  python app/services/profiling_service.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json

    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3, 4, 5],
            "plan": ["basic", "pro", "pro", None, "basic", "pro"],
            "months": [12, 30, 30, None, 5, 8],
            "signup_date": ["2025-01-03", "2025-02-11", "2025-02-11", "2025-03-09", None, "2025-04-20"],
            "churn_date": [None, "2025-06-01", "2025-06-01", None, None, None],
            "churned": [0, 1, 1, 0, 0, 1],
        }
    )
    profile = ProfilingService().profile(data, "customers.csv")

    print(json.dumps(profile.to_card(), indent=2))
    months = next(c for c in profile.columns if c.name == "months")
    print("\nmonths detail:", months.model_dump())
