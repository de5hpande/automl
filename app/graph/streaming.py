"""StreamWriterSink: sends emitter events into LangGraph's stream.

Inside a node, `get_stream_writer()` returns a function that pushes data
to everyone streaming the run with stream_mode="custom". The API layer
(next step) forwards those dicts to the UI as server-sent events.
"""

from langgraph.config import get_stream_writer

from app.events.models import StepEvent


class StreamWriterSink:
    """EventSink for use inside graph nodes."""

    def __call__(self, event: StepEvent) -> None:
        get_stream_writer()(event.model_dump(mode="json"))
