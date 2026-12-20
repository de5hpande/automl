"""Session endpoints: upload (file or download link), chat, approve (streamed), plus read and delete."""

from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Path, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, UrlUploadRequest
from app.api.security import verify_token
from app.api.sse import sse_response
from app.api.uploads import download_upload, save_upload
from app.core.config import get_settings
from app.graph.runner import SessionRunner
from app.graph.state import ReviewDecision

router = APIRouter(prefix="/sessions", tags=["sessions"], dependencies=[Depends(verify_token)])

SessionId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Chosen by the gateway.")]


def get_runner(request: Request) -> SessionRunner:
    return request.app.state.runner


Runner = Annotated[SessionRunner, Depends(get_runner)]

# Routes are plain `def`: FastAPI runs them in a worker thread, so the
# synchronous graph / Postgres calls never block the event loop.


@router.post("/{session_id}/upload", response_class=StreamingResponse)
def upload(session_id: SessionId, runner: Runner, file: Annotated[UploadFile, File()]) -> StreamingResponse:
    runner.ensure_can_upload(session_id)
    path = save_upload(file, session_id, get_settings())
    name = FilePath(file.filename or path.name).name
    return sse_response(runner.upload(session_id, path, name))


@router.post("/{session_id}/upload-from-url", response_class=StreamingResponse)
def upload_from_url(session_id: SessionId, body: UrlUploadRequest, runner: Runner) -> StreamingResponse:
    """Same as /upload, but the CSV comes from a short-lived download link (S3, from the gateway)."""
    runner.ensure_can_upload(session_id)
    path = download_upload(body.url, body.file_name, session_id, get_settings())
    name = FilePath(body.file_name).name
    return sse_response(runner.upload(session_id, path, name))


@router.post("/{session_id}/chat", response_class=StreamingResponse)
def chat(session_id: SessionId, body: ChatRequest, runner: Runner) -> StreamingResponse:
    runner.ensure_can_chat(session_id)
    return sse_response(runner.chat(session_id, body.message))


@router.post("/{session_id}/approve", response_class=StreamingResponse)
def approve(session_id: SessionId, body: ReviewDecision, runner: Runner) -> StreamingResponse:
    runner.ensure_waiting(session_id)
    return sse_response(runner.resume(session_id, body))


@router.get("/{session_id}")
def get_session(session_id: SessionId, runner: Runner) -> dict:
    return runner.view(session_id)


@router.get("/{session_id}/dataset")
def get_dataset(session_id: SessionId, runner: Runner, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> dict:
    return runner.dataset_preview(session_id, limit)


@router.get("/{session_id}/training")
def get_training(session_id: SessionId, runner: Runner) -> dict:
    """Results of the last training run: leaderboard, test scores, confusion / ROC / thresholds, actual vs predicted."""
    return runner.training_results(session_id)


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: SessionId, runner: Runner) -> Response:
    runner.delete(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ----------------------------------------------------------------------
# Manual check:  python app/api/routes/sessions.py
# Offline: in-process test client, keyword router, tools tier, in-memory state.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json

    import pandas as pd
    from fastapi.testclient import TestClient
    from langgraph.checkpoint.memory import InMemorySaver

    from app.api.main import create_app
    from app.executors.chain import ExecutorChain
    from app.executors.tier_router import KeywordTierRouter
    from app.executors.tool_executor import ToolExecutor
    from app.executors.tool_planner import KeywordToolPlanner
    from app.graph.builder import build_session_graph
    from app.graph.deps import GraphDeps
    from app.infrastructure.storage.local_store import LocalDatasetStore
    from app.tools.registry import tool_registry

    settings = get_settings()
    tool_registry.discover()
    store = LocalDatasetStore(settings.data_dir)
    checkpointer = InMemorySaver()
    deps = GraphDeps(
        store=store,
        registry=tool_registry,
        chain=ExecutorChain([ToolExecutor(tool_registry, KeywordToolPlanner())], KeywordTierRouter()),
    )
    runner = SessionRunner(build_session_graph(deps, checkpointer), store, checkpointer)
    headers = {"X-Internal-Token": settings.api_token.get_secret_value()} if settings.api_token else {}

    csv = pd.DataFrame(
        {"plan": ["basic", "pro", "pro", None], "months": [12, 30, 30, None], "churned": [0, 1, 1, 0]}
    ).to_csv(index=False).encode()

    def show(response) -> None:
        """Print status code, then each SSE event (or the JSON body)."""
        print(f"   HTTP {response.status_code}")
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            for block in response.text.strip().split("\n\n"):
                lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
                data = json.loads(lines.get("data", "{}"))
                extra = (
                    f"status={data['status']} message={data['message']!r}"
                    if lines["event"] == "done"
                    else data.get("title", "")
                )
                print(f"   event: {lines['event']:<18} {extra}")
        elif response.content:
            print("  ", response.json())

    with TestClient(create_app(runner)) as client:
        sid = "api-demo"
        print("GET /health")
        show(client.get("/health"))
        print("\nPOST upload")
        show(client.post(f"/sessions/{sid}/upload", headers=headers, files={"file": ("customers.csv", csv, "text/csv")}))
        print("\nPOST chat 'clean it' (opens the cleaning plan card)")
        show(client.post(f"/sessions/{sid}/chat", headers=headers, json={"message": "clean it"}))
        print("\nPOST chat while approval is pending (expect 409)")
        show(client.post(f"/sessions/{sid}/chat", headers=headers, json={"message": "hi"}))
        print("\nPOST approve")
        show(client.post(f"/sessions/{sid}/approve", headers=headers, json={"action": "approve"}))
        print("\nPOST approve again (expect 409)")
        show(client.post(f"/sessions/{sid}/approve", headers=headers, json={"action": "approve"}))
        print("\nGET dataset")
        show(client.get(f"/sessions/{sid}/dataset", headers=headers))
        print("\nGET session")
        body = client.get(f"/sessions/{sid}", headers=headers).json()
        print("   status:", body["status"], "| messages:", len(body["messages"]),
              "| versions:", [v["version"] for v in body["history"]])
        print("\nGET training before any model is trained (expect 409)")
        show(client.get(f"/sessions/{sid}/training", headers=headers))
        print("\nPOST upload a .txt (expect 400)")
        show(client.post(f"/sessions/{sid}/upload", headers=headers, files={"file": ("notes.txt", b"x", "text/plain")}))
        print("\nDELETE session")
        show(client.delete(f"/sessions/{sid}", headers=headers))
        print("\nGET deleted session (expect 404)")
        show(client.get(f"/sessions/{sid}", headers=headers))
