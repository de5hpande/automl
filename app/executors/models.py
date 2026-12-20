"""Input and output of every executor tier."""

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class ExecutionRequest(BaseModel):
    """What the user wants done, plus the data to do it on.

    Attributes:
        query:        The user's request in plain language,
                      e.g. "remove duplicates and fill missing values".
        df:           The current version of the dataset.
        dataset_name: Name shown in UI messages (e.g. "customers.csv").
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query: str
    df: pd.DataFrame
    dataset_name: str = "dataset"
    brief: str = ""  # DataBrief text (see app/services/data_brief.py); empty = short summary below

    def data_summary(self, max_columns: int = 50) -> str:
        """What LLM prompts see about the data: the brief when there is one, otherwise a
        short description (column names, types and missing counts - no data values).
        """
        if self.brief:
            return self.brief
        df = self.df
        lines = [f"{self.dataset_name}: {len(df)} rows, {len(df.columns)} columns"]
        for column in list(df.columns)[:max_columns]:
            missing = int(df[column].isna().sum())
            note = f", {missing} missing" if missing else ""
            lines.append(f'- "{column}" ({df[column].dtype}{note})')
        if len(df.columns) > max_columns:
            lines.append(f"... and {len(df.columns) - max_columns} more columns")
        return "\n".join(lines)


class ExecutionResult(BaseModel):
    """What a tier returns when it handled the request.

    Attributes:
        tier:    Which tier produced it ("tools", "sql", "sandbox").
        summary: One line for the UI.
        df:      New version of the data, or None if the data didn't change.
        details: Extra JSON-safe data (per-step summaries, SQL text, ...).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tier: str
    summary: str
    df: pd.DataFrame | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    needs_approval: bool = False   # True = proposal only (e.g. sandbox transform not run yet)

    @property
    def changed_data(self) -> bool:
        return self.df is not None


# ----------------------------------------------------------------------
# Manual check:  python app/executors/models.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    request = ExecutionRequest(query="remove duplicates", df=pd.DataFrame({"a": [1, 1, 2]}))
    print("Request:", request.query, "| rows:", len(request.df))

    demo = ExecutionRequest(
        query="",
        df=pd.DataFrame({"plan": ["basic", None], "months": [12.0, None]}),
        dataset_name="customers.csv",
    )
    print("Data summary for the LLM:")
    print(demo.data_summary())

    result = ExecutionResult(tier="tools", summary="Removed 1 duplicate row(s)", df=request.df.drop_duplicates())
    print("Result :", result.tier, "|", result.summary, "| changed data:", result.changed_data)
