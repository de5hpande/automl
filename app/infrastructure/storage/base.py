"""DatasetStore contract + DatasetVersion (the reference kept in graph state).

Every approved data change creates a NEW version; old versions are kept,
so the user can see history and roll back later.
"""

from abc import ABC, abstractmethod
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, Field


class DatasetVersion(BaseModel):
    """Small, JSON-safe reference to one stored version (fits in a checkpoint)."""

    session_id: str
    version: int
    key: str                      # where the store keeps it (e.g. relative file path)
    rows: int
    columns: list[str]
    note: str = ""                # e.g. "Uploaded customers.csv", "Filled missing months"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DatasetStore(ABC):
    """Saves and loads dataset versions."""

    @abstractmethod
    def save(self, session_id: str, df: pd.DataFrame, note: str = "") -> DatasetVersion:
        """Store `df` as the next version for the session."""

    @abstractmethod
    def load(self, version: DatasetVersion) -> pd.DataFrame:
        """Load a stored version."""

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        """Remove every version of a session."""
