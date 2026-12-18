"""Server-sent events: turns the runner's {"event", "data"} dicts into text/event-stream.

    event: step_started
    data: {"type": "step_started", "title": "Reading customers.csv", ...}

Uses FastAPI's own SSE encoder. The stream is a plain (sync) generator:
Starlette iterates it in a worker thread, so the graph never blocks the server.
"""

import json
from collections.abc import Iterator

from fastapi.responses import StreamingResponse
from fastapi.sse import format_sse_event

from app.graph.runner import StreamItem


def sse_response(items: Iterator[StreamItem]) -> StreamingResponse:
    def encode() -> Iterator[bytes]:
        for item in items:
            yield format_sse_event(event=item["event"], data_str=json.dumps(item["data"], default=str))

    return StreamingResponse(
        encode(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering
    )
