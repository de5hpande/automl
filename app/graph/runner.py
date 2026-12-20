"""SessionRunner: runs the session graph for one request as a stream of UI events.

No HTTP here: it yields plain dicts {"event": ..., "data": ...}, so the
same runner works behind FastAPI, a websocket or a test.

Call the matching ensure_*() check BEFORE starting a stream, so a request
that isn't allowed fails with a clean error instead of a half-sent stream.
"""

import json
import time
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.core.exceptions import AppError, SessionConflictError, SessionNotFoundError
from app.core.logger import get_logger
from app.graph.nodes import preview_rows
from app.graph.state import ReviewDecision
from app.infrastructure.storage.base import DatasetStore, DatasetVersion

logger = get_logger(__name__)

StreamItem = dict[str, Any]


class SessionStatus(StrEnum):
    NEW = "new"                            # nothing stored yet
    IDLE = "idle"                          # ready for the next request
    WAITING_APPROVAL = "waiting_approval"  # paused at review (interrupt)


class SessionRunner:
    def __init__(self, graph: CompiledStateGraph, store: DatasetStore, checkpointer: BaseCheckpointSaver) -> None:
        self._graph = graph
        self._store = store
        self._checkpointer = checkpointer

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def status(self, session_id: str) -> SessionStatus:
        snapshot = self._graph.get_state(self._config(session_id))
        if not snapshot.values:
            return SessionStatus.NEW
        return SessionStatus.WAITING_APPROVAL if snapshot.interrupts else SessionStatus.IDLE

    def view(self, session_id: str) -> dict[str, Any]:
        """Everything the UI needs to redraw a session (e.g. after a page reload)."""
        values = self._values(session_id)
        status = self.status(session_id)
        return {
            "session_id": session_id,
            "status": status.value,
            "dataset_name": values.get("dataset_name"),
            "dataset": values.get("dataset"),
            "history": values.get("history", []),
            "profile": values.get("profile"),
            "pending": values.get("pending") if status == SessionStatus.WAITING_APPROVAL else None,
            "training": values.get("training"),
            "messages": [{"role": m.type, "content": m.content} for m in values.get("messages", [])],
        }

    def dataset_preview(self, session_id: str, limit: int = 50) -> dict[str, Any]:
        values = self._values(session_id)
        if not values.get("dataset"):
            raise SessionConflictError("No dataset uploaded yet", code="no_dataset")
        version = DatasetVersion.model_validate(values["dataset"])
        df = self._store.load(version)
        return {"version": version.version, "row_count": len(df), **preview_rows(df, limit)}

    def training_results(self, session_id: str) -> dict[str, Any]:
        """Leaderboard, test scores and chart data of the last training run (for the evaluation page)."""
        training = self._values(session_id).get("training") or {}
        path = Path(training["folder"]) / "results.json" if training.get("folder") else None
        if path is None or not path.exists():
            raise SessionConflictError("No model has been trained in this session yet", code="no_training")
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Checks (call before streaming)
    # ------------------------------------------------------------------
    def ensure_can_upload(self, session_id: str) -> None:
        if self.status(session_id) == SessionStatus.WAITING_APPROVAL:
            raise SessionConflictError("Approve or reject the pending proposal first", code="approval_pending")

    def ensure_can_chat(self, session_id: str) -> None:
        self.ensure_can_upload(session_id)
        if not self._graph.get_state(self._config(session_id)).values.get("dataset"):
            raise SessionConflictError("Upload a CSV file first", code="no_dataset")

    def ensure_waiting(self, session_id: str) -> None:
        if self.status(session_id) != SessionStatus.WAITING_APPROVAL:
            raise SessionConflictError("Nothing is waiting for approval", code="nothing_to_approve")

    # ------------------------------------------------------------------
    # Runs (generators of UI events)
    # ------------------------------------------------------------------
    def upload(self, session_id: str, path: Path, dataset_name: str) -> Iterator[StreamItem]:
        payload = {
            "action": "upload",
            "session_id": session_id,
            "upload_path": str(path),
            "dataset_name": dataset_name,
            "messages": [HumanMessage(f"Uploaded {dataset_name}")],
        }
        yield from self._run(session_id, payload)

    def chat(self, session_id: str, message: str) -> Iterator[StreamItem]:
        yield from self._run(session_id, {"action": "chat", "messages": [HumanMessage(message)]})

    def resume(self, session_id: str, decision: ReviewDecision) -> Iterator[StreamItem]:
        yield from self._run(session_id, Command(resume=decision.model_dump(exclude_none=True)))

    def delete(self, session_id: str) -> None:
        self._checkpointer.delete_thread(session_id)
        self._store.delete_session(session_id)

    def _run(self, session_id: str, payload: Any) -> Iterator[StreamItem]:
        """Stream the graph's custom events, then always end with one `done` event."""
        started = time.perf_counter()
        logger.info("===== %s | session %s", _describe(payload), session_id)
        result = "completed"
        try:
            for event in self._graph.stream(payload, self._config(session_id), stream_mode="custom"):
                yield {"event": event["type"], "data": event}
        except AppError as exc:
            logger.warning("Session %s failed: %s", session_id, exc)
            result = "failed"
            yield {"event": "error", "data": exc.to_dict()}
        except Exception:
            logger.exception("Unexpected error in session %s", session_id)
            result = "failed"
            yield {
                "event": "error",
                "data": {"code": "internal_error", "message": "Something went wrong. Please try again.", "details": {}},
            }

        view = self.view(session_id)
        last_ai = next((m["content"] for m in reversed(view["messages"]) if m["role"] == "ai"), None)
        logger.info(
            "===== DONE | session %s | %s | %.1f s | %r",
            session_id,
            view["status"] if result == "completed" else result,
            time.perf_counter() - started,
            " ".join(str(last_ai or "").split())[:120],
        )
        yield {
            "event": "done",
            "data": {
                "result": result,
                "status": view["status"],
                "pending": view["pending"],
                "dataset": view["dataset"],
                "message": last_ai,
            },
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _config(session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    def _values(self, session_id: str) -> dict[str, Any]:
        values = self._graph.get_state(self._config(session_id)).values
        if not values:
            raise SessionNotFoundError(f"Session '{session_id}' not found")
        return values


def _describe(payload: Any) -> str:
    """One-line label for the log: UPLOAD file.csv / CHAT 'message' / APPROVAL (approve)."""
    if isinstance(payload, Command):
        return f"APPROVAL ({(payload.resume or {}).get('action', '?')})"
    if payload.get("action") == "upload":
        return f"UPLOAD {payload.get('dataset_name', '')}"
    text = str(payload["messages"][-1].content) if payload.get("messages") else ""
    return f"CHAT {' '.join(text.split())[:120]!r}"
