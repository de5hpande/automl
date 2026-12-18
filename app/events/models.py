"""Event types sent to the UI.

ONE shape for every event, so the React side needs only one generic
renderer. The `type` tells the UI *how* to draw it (trace row, chart,
card, approval button...) and `payload` carries the type-specific data.

    {
      "type":      "step_started",
      "step_id":   "a1b2c3",
      "parent_id": null,
      "title":     "Profiling customers.csv",
      "status":    "running",
      "payload":   {},
      "timestamp": "2026-12-18T08:30:00Z"
    }

To add a new kind of event: add a member to `EventType`. Nothing else
has to change.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class EventType(StrEnum):
    """What happened. The UI picks a component based on this value."""

    # --- Step lifecycle (rows in the activity / trace panel) -----------
    STEP_STARTED = "step_started"
    STEP_PROGRESS = "step_progress"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"

    # --- Execution details (3-tier: tool -> SQL -> sandbox) ------------
    TOOL_CALL = "tool_call"
    ROUTING = "routing"            # which tier was chosen first, and why
    FALLBACK = "fallback"          # a tier could not handle it, trying the next one
    SQL_QUERY = "sql_query"        # generated SQL (shown in "View query")
    CODE_RUN = "code_run"          # sandbox code (shown in "View code")

    # --- Rich content for the chat --------------------------------------
    CARD = "card"                  # e.g. profile card, cleaning-plan card
    CHART = "chart"                # chart spec rendered by React
    TABLE = "table"                # tabular preview
    MESSAGE_DELTA = "message_delta"  # streamed assistant text, chunk by chunk

    # --- Human in the loop ----------------------------------------------
    APPROVAL_REQUIRED = "approval_required"

    # --- Stream control --------------------------------------------------
    ERROR = "error"
    DONE = "done"


class StepStatus(StrEnum):
    """Status badge shown next to an event in the UI."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"   # waiting for the user (approval)
    INFO = "info"         # one-off informational event


def _new_id() -> str:
    """Short random id for a step (enough to be unique within a session)."""
    return uuid4().hex[:12]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class StepEvent(BaseModel):
    """A single event streamed to the UI.

    Attributes:
        type:      What happened (see `EventType`).
        step_id:   Id of the step this event belongs to. Started/progress/
                   completed events of the same step share one id, so the
                   UI updates the same row instead of adding new ones.
        parent_id: Id of the parent step, for nested steps (e.g. a tool
                   call inside "Applying cleaning plan").
        title:     Short human-readable text shown in the UI.
        status:    Status badge (see `StepStatus`).
        payload:   Type-specific data (chart spec, SQL text, card data...).
        timestamp: When the event was created (UTC).
    """

    type: EventType
    step_id: str = Field(default_factory=_new_id)
    parent_id: str | None = None
    title: str = ""
    status: StepStatus = StepStatus.INFO
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=_utc_now)

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-safe dict (enums -> strings, datetime -> ISO). Used for SSE."""
        return self.model_dump(mode="json")


# ----------------------------------------------------------------------
# Manual check:  python app/events/models.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    event = StepEvent(
        type=EventType.STEP_STARTED,
        title="Profiling customers.csv",
        status=StepStatus.RUNNING,
    )
    print("Event object :", event)
    print("JSON for UI  :", event.to_json_dict())
    print("All event types:", [t.value for t in EventType])
