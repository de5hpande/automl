"""Event sinks: where emitted events go.

A sink is anything callable as `sink(event)`. The emitter doesn't care
what it is, which keeps it decoupled from transport:

    - Inside a LangGraph run -> LangGraph's stream writer (added later)
    - Unit tests / demos     -> ListSink (collects events in a list)
    - Local debugging        -> PrintSink (prints one line per event)

To add a new destination (e.g. Redis, a websocket), write a class with
`__call__(self, event)`. No other code changes.
"""

from typing import Protocol

from app.events.models import StepEvent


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
