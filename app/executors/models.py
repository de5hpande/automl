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

    @property
    def changed_data(self) -> bool:
        return self.df is not None


# ----------------------------------------------------------------------
# Manual check:  python app/executors/models.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    request = ExecutionRequest(query="remove duplicates", df=pd.DataFrame({"a": [1, 1, 2]}))
    print("Request:", request.query, "| rows:", len(request.df))

    result = ExecutionResult(tier="tools", summary="Removed 1 duplicate row(s)", df=request.df.drop_duplicates())
    print("Result :", result.tier, "|", result.summary, "| changed data:", result.changed_data)
