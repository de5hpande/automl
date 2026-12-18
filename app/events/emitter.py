"""EventEmitter: the single place where UI events are created.

Graph nodes, executors and tools never build `StepEvent` objects by hand.
They call clear, intention-revealing methods on the emitter:

    emitter = EventEmitter(sink)

    with emitter.step("Profiling customers.csv") as step:
        step.progress("Checking missing values")
        emitter.tool_call("count_missing", parent_id=step.step_id)
    # -> step_started, step_progress, tool_call, step_completed (with duration)

If the code inside the `with` block raises, a `step_failed` event is sent
automatically and the exception is re-raised.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.core.logger import get_logger
from app.events.sinks import EventSink
from app.events.models import EventType, StepEvent, StepStatus

logger = get_logger(__name__)


class StepHandle:
    """Handle for one running step (returned by `EventEmitter.step`).

    Lets the code inside the step send progress updates that the UI shows
    on the same row.
    """

    def __init__(self, emitter: EventEmitter, step_id: str, title: str, parent_id: str | None) -> None:
        self._emitter = emitter
        self.step_id = step_id
        self.title = title
        self.parent_id = parent_id
        self.result: dict[str, Any] = {}  # extra data attached to the "completed" event

    def progress(self, message: str, **payload: Any) -> None:
        """Send a progress update for this step (e.g. "Checking 5 columns")."""
        self._emitter.emit(
            EventType.STEP_PROGRESS,
            title=message,
            status=StepStatus.RUNNING,
            step_id=self.step_id,
            parent_id=self.parent_id,
            payload=payload,
        )

    def set_result(self, **payload: Any) -> None:
        """Attach a summary to the completed event (e.g. rows=2000)."""
        self.result.update(payload)


class EventEmitter:
    """Creates StepEvents and forwards them to a sink.

    Args:
        sink: Where events go (LangGraph stream writer, ListSink, PrintSink...).
    """

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink

    # ------------------------------------------------------------------
    # Low-level
    # ------------------------------------------------------------------
    def emit(self, event_type: EventType, **fields: Any) -> StepEvent:
        """Build one event, send it to the sink and return it.

        A failing sink is logged, never raised: a UI streaming problem
        must not crash the AI workflow.
        """
        event = StepEvent(type=event_type, **fields)
        try:
            self._sink(event)
        except Exception:  # noqa: BLE001 - deliberately broad, see docstring
            logger.exception("Event sink failed for %s", event_type)
        return event

    # ------------------------------------------------------------------
    # Step lifecycle
    # ------------------------------------------------------------------
    @contextmanager
    def step(self, title: str, parent_id: str | None = None, **payload: Any) -> Iterator[StepHandle]:
        """Wrap a unit of work as a visible step: started -> completed / failed."""
        started = self.emit(
            EventType.STEP_STARTED,
            title=title,
            status=StepStatus.RUNNING,
            parent_id=parent_id,
            payload=payload,
        )
        handle = StepHandle(self, started.step_id, title, parent_id)
        start_time = time.perf_counter()

        try:
            yield handle
        except Exception as exc:
            self.emit(
                EventType.STEP_FAILED,
                title=title,
                status=StepStatus.FAILED,
                step_id=handle.step_id,
                parent_id=parent_id,
                payload={"error": str(exc), "duration_ms": _elapsed_ms(start_time)},
            )
            raise
        else:
            self.emit(
                EventType.STEP_COMPLETED,
                title=title,
                status=StepStatus.COMPLETED,
                step_id=handle.step_id,
                parent_id=parent_id,
                payload={**handle.result, "duration_ms": _elapsed_ms(start_time)},
            )

    # ------------------------------------------------------------------
    # Execution details
    # ------------------------------------------------------------------
    def tool_call(self, tool_name: str, parent_id: str | None = None, **args: Any) -> StepEvent:
        """A Tier-1 tool is being run."""
        return self.emit(
            EventType.TOOL_CALL,
            title=tool_name,
            status=StepStatus.RUNNING,
            parent_id=parent_id,
            payload={"tool": tool_name, "args": args},
        )

    def fallback(self, from_tier: str, to_tier: str, reason: str, parent_id: str | None = None) -> StepEvent:
        """A tier could not handle the request; moving to the next tier."""
        return self.emit(
            EventType.FALLBACK,
            title=f"{from_tier} couldn't handle it, trying {to_tier}",
            parent_id=parent_id,
            payload={"from": from_tier, "to": to_tier, "reason": reason},
        )

    def routing(self, tier: str, reason: str, parent_id: str | None = None) -> StepEvent:
        """The router picked the starting tier (UI: "Routing → sql: needs grouping")."""
        return self.emit(
            EventType.ROUTING,
            title=f"Routing to {tier}",
            parent_id=parent_id,
            payload={"tier": tier, "reason": reason},
        )

    def sql_query(self, sql: str, parent_id: str | None = None) -> StepEvent:
        """Generated SQL query (UI shows it under "View query")."""
        return self.emit(EventType.SQL_QUERY, title="Running SQL query", parent_id=parent_id, payload={"sql": sql})

    def code_run(self, code: str, language: str = "python", parent_id: str | None = None) -> StepEvent:
        """Code executed in the sandbox (UI shows it under "View code")."""
        return self.emit(
            EventType.CODE_RUN,
            title="Running code in sandbox",
            parent_id=parent_id,
            payload={"code": code, "language": language},
        )

    # ------------------------------------------------------------------
    # Rich content
    # ------------------------------------------------------------------
    def card(self, kind: str, data: dict[str, Any], title: str = "") -> StepEvent:
        """A structured card in the chat (kind: "profile", "cleaning_plan", ...)."""
        return self.emit(EventType.CARD, title=title or kind, payload={"kind": kind, "data": data})

    def chart(self, spec: dict[str, Any], title: str = "") -> StepEvent:
        """A chart for React to render (spec format defined by chart_service later)."""
        return self.emit(EventType.CHART, title=title, payload={"spec": spec})

    def table(self, columns: list[str], rows: list[list[Any]], title: str = "") -> StepEvent:
        """A small tabular preview."""
        return self.emit(EventType.TABLE, title=title, payload={"columns": columns, "rows": rows})

    def message_delta(self, text: str, message_id: str) -> StepEvent:
        """One chunk of streamed assistant text. Chunks share `message_id`."""
        return self.emit(EventType.MESSAGE_DELTA, step_id=message_id, payload={"text": text})

    # ------------------------------------------------------------------
    # Human in the loop & stream control
    # ------------------------------------------------------------------
    def approval_required(self, kind: str, data: dict[str, Any], title: str = "") -> StepEvent:
        """Pause and ask the user to approve something (e.g. the cleaning plan)."""
        return self.emit(
            EventType.APPROVAL_REQUIRED,
            title=title or f"Waiting for approval: {kind}",
            status=StepStatus.WAITING,
            payload={"kind": kind, "data": data},
        )

    def error(self, message: str, code: str = "error", **details: Any) -> StepEvent:
        """A user-visible error."""
        return self.emit(
            EventType.ERROR,
            title=message,
            status=StepStatus.FAILED,
            payload={"code": code, "details": details},
        )

    def done(self, **summary: Any) -> StepEvent:
        """End of the stream for this request."""
        return self.emit(EventType.DONE, title="Done", status=StepStatus.COMPLETED, payload=summary)


def _elapsed_ms(start: float) -> int:
    """Milliseconds since `start` (from time.perf_counter())."""
    return int((time.perf_counter() - start) * 1000)


# ----------------------------------------------------------------------
# Manual check:  python app/events/emitter.py
# Simulates what the UI would receive for an upload + a chat request.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.events.sinks import ListSink, PrintSink

    emitter = EventEmitter(PrintSink())

    print("=== 1. Upload flow ===")
    with emitter.step("Profiling customers.csv") as step:
        step.progress("Checking missing values")
        time.sleep(0.05)
        step.set_result(rows=2000, columns=5)
    emitter.card("profile", {"rows": 2000, "columns": 5, "missing": 20})
    emitter.approval_required("cleaning_plan", {"rules": ["drop 8 duplicates", "fill 14 cells with median"]})

    print("\n=== 2. Chat flow with fallback ===")
    with emitter.step("Plot average sales by region") as step:
        emitter.fallback("tools", "sql", "no tool for grouped averages", parent_id=step.step_id)
        emitter.sql_query("SELECT region, AVG(sales) FROM data GROUP BY region", parent_id=step.step_id)
    emitter.chart({"type": "bar", "x": ["North", "South"], "y": [120, 95]}, title="Avg sales by region")
    for chunk in ["North ", "has the ", "highest sales."]:
        emitter.message_delta(chunk, message_id="msg1")
    emitter.done()

    print("\n=== 3. A failing step is reported automatically ===")
    collector = ListSink()
    try:
        with EventEmitter(collector).step("Read broken file"):
            raise ValueError("file is empty")
    except ValueError:
        pass
    print("Events:", collector.types())
    print("Error payload:", collector.events[-1].payload)
