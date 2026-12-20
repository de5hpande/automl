"""Graph state for one chat session (one thread_id).

Saved after every step by the checkpointer (PostgreSQL), so chat history,
the current dataset version and pending approvals survive restarts.

Only small JSON-safe values live here. DataFrames stay in the DatasetStore;
the state keeps the DatasetVersion reference (as a dict).
"""

from enum import StrEnum
from typing import Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel


class SessionState(MessagesState, total=False):
    """`messages` (chat history) comes from MessagesState."""

    action: Literal["upload", "chat"]   # set by the caller on each new run
    session_id: str
    upload_path: str | None             # upload only: CSV file to ingest
    dataset_name: str
    dataset: dict[str, Any] | None      # current DatasetVersion
    history: list[dict[str, Any]]       # accepted versions, oldest first
    profile: dict[str, Any] | None      # DatasetProfile of the uploaded data
    pending: dict[str, Any] | None      # proposal waiting for approval (shown in the UI)
    cleaning_offered: bool              # gaps explained after upload; agreeing opens the cleaning plan card
    brief: str                          # compact data description for LLM prompts (refreshed after changes)
    recipe: dict[str, Any] | None       # last applied ML preparation recipe + where the prepared data is
    cleaning_decided: bool              # user approved, edited or rejected a cleaning plan: don't ask again
    training: dict[str, Any] | None     # last trained model: best name, scores, where results.json is


class PendingKind(StrEnum):
    """What a pending proposal is (decides how `apply` handles it)."""

    CLEANING_PLAN = "cleaning_plan"     # tool steps, nothing run yet
    DATA_CHANGE = "data_change"         # tools/SQL result, saved as a proposed version
    SANDBOX_CODE = "sandbox_code"       # code, not run yet
    ML_RECIPE = "ml_recipe"             # how to prepare columns for a model, nothing run yet
    TRAINING_PLAN = "training_plan"     # which models to compare, nothing trained yet


class ReviewDecision(BaseModel):
    """The user's answer to an approval request (the `Command(resume=...)` value)."""

    action: Literal["approve", "reject", "edit"]
    steps: list[dict[str, Any]] | None = None   # edit a plan: the new steps (training: [{"name": model}])
    code: str | None = None                     # edit sandbox code
    feedback: str = ""
