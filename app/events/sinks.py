"""Event sinks: where emitted events go.

A sink is anything callable as `sink(event)`. The emitter doesn't care
what it is, which keeps it decoupled from transport:

    - Inside a LangGraph run -> LangGraph's stream writer (StreamWriterSink)
    - Terminal log           -> LoggingSink (one log line per event)
    - Both at once           -> FanOutSink(StreamWriterSink(), LoggingSink())
    - Unit tests / demos     -> ListSink (collects events in a list)
    - Local debugging        -> PrintSink (prints one line per event)

To add a new destination (e.g. Redis, a websocket), write a class with
`__call__(self, event)`. No other code changes.
"""

import logging
from typing import Protocol

from app.core.logger import get_logger
from app.events.models import EventType, StepEvent

logger = get_logger("app.events")


class EventSink(Protocol):
    """Anything that can receive a StepEvent."""

    def __call__(self, event: StepEvent) -> None: ...


class ListSink:
    """Collects events in memory. Handy for tests and demos."""

    def __init__(self) -> None:
        self.events: list[StepEvent] = []

    def __call__(self, event: StepEvent) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        """Just the event types, in order (easy to assert on in tests)."""
        return [e.type.value for e in self.events]

    def clear(self) -> None:
        self.events.clear()


class PrintSink:
    """Prints a compact one-line summary of each event to the console."""

    def __call__(self, event: StepEvent) -> None:
        parent = f" (in {event.parent_id})" if event.parent_id else ""
        payload = f" {event.payload}" if event.payload else ""
        print(
            f"[{event.type.value:<17}] {event.status.value:<9} "
            f"{event.step_id}{parent} | {event.title}{payload}"
        )


class LoggingSink:
    """Writes each event as one log line, so every run can be followed in the terminal.

    Nested steps (e.g. tool steps inside "Applying cleaning plan") are indented under their parent.
    Big payloads (rows, code, SQL text...) are summarized; full sandbox code is logged at DEBUG.
    """

    LABELS = {
        EventType.STEP_STARTED: ">",
        EventType.STEP_COMPLETED: "OK",
        EventType.STEP_FAILED: "FAIL",
        EventType.ROUTING: "ROUTE",
        EventType.FALLBACK: "FALLBACK",
        EventType.SQL_QUERY: "SQL",
        EventType.CODE_RUN: "CODE",
        EventType.CARD: "CARD",
        EventType.TABLE: "TABLE",
        EventType.CHART: "CHART",
        EventType.APPROVAL_REQUIRED: "WAIT",
        EventType.ERROR: "ERROR",
    }
    SKIP_KEYS = {"data", "spec", "sql", "code", "draft", "duration_ms"}  # big text, or shown elsewhere

    def __init__(self) -> None:
        self._depth: dict[str, int] = {}

    def __call__(self, event: StepEvent) -> None:
        label = self.LABELS.get(event.type)
        if label is None:  # e.g. message_delta, done
            return
        depth = self._depth.get(event.parent_id, 0) + 1 if event.parent_id else 1
        self._depth[event.step_id] = depth
        level = logging.ERROR if label in ("FAIL", "ERROR") else logging.INFO
        logger.log(level, "%s%-6s %s", "  " * depth, label, self._text(event))
        if event.type == EventType.CODE_RUN:
            logger.debug("code:\n%s", event.payload.get("code", ""))

    def _text(self, event: StepEvent) -> str:
        p = event.payload
        if event.type == EventType.SQL_QUERY:
            return " ".join(str(p.get("sql", "")).split())[:300]
        if event.type == EventType.CODE_RUN:
            return f"{len(str(p.get('code', '')).splitlines())} lines of {p.get('language', 'python')}"
        if event.type == EventType.TABLE:
            return f"{len(p.get('rows', []))} row(s): {event.title}"
        if event.type in (EventType.ROUTING, EventType.FALLBACK):
            return f"{event.title} - {p.get('reason', '')}"
        ms = f" ({p['duration_ms']} ms)" if "duration_ms" in p else ""
        extra = " ".join(  # lists are table rows / column lists: too big for one line
            f"{k}={_short(v)}" for k, v in p.items() if k not in self.SKIP_KEYS and not isinstance(v, list)
        )
        return f"{event.title}{ms} {extra}".rstrip()


class FanOutSink:
    """Sends each event to several sinks (e.g. the UI stream AND the terminal log).

    One failing sink doesn't stop the others.
    """

    def __init__(self, *sinks: EventSink) -> None:
        self._sinks = sinks

    def __call__(self, event: StepEvent) -> None:
        for sink in self._sinks:
            try:
                sink(event)
            except Exception:  # noqa: BLE001 - a sink problem must not stop the others
                logger.exception("Event sink %s failed", type(sink).__name__)


def _short(value: object, limit: int = 80) -> str:
    """Compact value for a log line."""
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ----------------------------------------------------------------------
# Manual check:  python app/events/sinks.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.events.models import EventType, StepStatus

    sample = StepEvent(type=EventType.TOOL_CALL, title="drop_duplicates", status=StepStatus.RUNNING)

    print("PrintSink output:")
    PrintSink()(sample)

    collector = ListSink()
    collector(sample)
    collector(StepEvent(type=EventType.DONE))
    print("ListSink collected types:", collector.types())
