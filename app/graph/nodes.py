"""Graph nodes for a session.

    upload: ingest -> profile -> plan_cleaning -> [review -> apply]
    chat:   respond -> [review -> apply]

Rules:
  * DataFrames never go into state: nodes load them from the DatasetStore.
  * Anything that changes data stops at `review` (interrupt) first.
  * `review` has no side effects before interrupt(): LangGraph re-runs a
    paused node from its top when it resumes.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import AIMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from app.core.exceptions import AppError, DatasetError, ExecutorError
from app.events.emitter import EventEmitter
from app.executors.code_generator import CodeDraft
from app.executors.models import ExecutionRequest, ExecutionResult
from app.executors.tool_executor import ToolExecutor
from app.executors.tool_planner import StaticToolPlanner, ToolCall
from app.graph.deps import GraphDeps
from app.graph.state import PendingKind, ReviewDecision, SessionState
from app.graph.streaming import StreamWriterSink
from app.infrastructure.storage.base import DatasetVersion
from app.services.profiling_service import DatasetProfile
from app.tools.base import to_python


class SessionNodes:
    """All node functions, sharing one set of dependencies."""

    def __init__(self, deps: GraphDeps) -> None:
        self._deps = deps

    # ------------------------------------------------------------------
    # Routing (conditional edges)
    # ------------------------------------------------------------------
    @staticmethod
    def route_action(state: SessionState) -> str:
        return "ingest" if state.get("action") == "upload" else "respond"

    @staticmethod
    def needs_review(state: SessionState) -> str:
        return "review" if state.get("pending") else END

    # ------------------------------------------------------------------
    # Upload flow
    # ------------------------------------------------------------------
    def ingest(self, state: SessionState) -> dict[str, Any]:
        """Read the uploaded CSV and save it as version 1."""
        emitter = self._emitter()
        path = Path(state["upload_path"])
        name = state.get("dataset_name") or path.name

        with emitter.step(f"Reading {name}") as step:
            try:
                # Only empty cells are missing at load time. Placeholder text ('NA', 'null', 'N/A'...)
                # stays as text so standardize_missing can propose it, visibly and with approval;
                # pandas' defaults would silently erase real values such as the ticker 'NA'.
                df = pd.read_csv(path, keep_default_na=False, na_values=[""])
            except (OSError, ValueError) as exc:  # pandas parser errors are ValueErrors
                raise DatasetError(f"Could not read {name}: {exc}") from exc
            version = self._deps.store.save(state["session_id"], df, note=f"Uploaded {name}")
            step.set_result(rows=len(df), columns=len(df.columns), version=version.version)

        ref = version.model_dump(mode="json")
        return {"dataset_name": name, "dataset": ref, "history": [ref], "profile": None, "pending": None, "upload_path": None}

    def profile(self, state: SessionState) -> dict[str, Any]:
        """Profile the data and show the profile card."""
        emitter = self._emitter()
        with emitter.step("Profiling dataset") as step:
            profile = self._deps.profiler.profile(self._load(state), state["dataset_name"])
            step.set_result(rows=profile.rows, duplicate_rows=profile.duplicate_rows, missing_cells=profile.missing_cells)
        emitter.card("profile", profile.to_card(), title=f"Profile of {profile.dataset_name}")
        return {"profile": profile.model_dump(mode="json")}

    def plan_cleaning(self, state: SessionState) -> dict[str, Any]:
        """Propose a cleaning plan (needs approval) or report that the data is clean."""
        emitter = self._emitter()
        with emitter.step("Planning data cleaning") as step:
            profile = DatasetProfile.model_validate(state["profile"])
            plan = self._deps.cleaning_planner.plan(profile, self._deps.registry.names())
            step.set_result(steps=len(plan.steps))

        if not plan.steps:
            emitter.card("cleaning_plan", plan.model_dump(), title="No cleaning needed")
            return {"pending": None, "messages": [AIMessage("The data looks clean. Ask me anything about it.")]}

        pending = {
            "kind": PendingKind.CLEANING_PLAN.value,
            "summary": f"Proposed {len(plan.steps)} cleaning step(s)",
            "steps": [s.model_dump() for s in plan.steps],
            "notes": plan.notes,
        }
        emitter.approval_required(pending["kind"], pending, title="Approve the cleaning plan")
        return {"pending": pending, "messages": [AIMessage(pending["summary"] + ". Please review it.")]}

    # ------------------------------------------------------------------
    # Chat flow
    # ------------------------------------------------------------------
    def respond(self, state: SessionState) -> dict[str, Any]:
        """Run the user's request through the 3-tier chain."""
        if not state.get("dataset"):
            return {"messages": [AIMessage("Please upload a CSV file first.")]}

        emitter = self._emitter()
        query = _last_user_message(state)
        df = self._load(state)
        request = ExecutionRequest(query=query, df=df, dataset_name=state["dataset_name"])

        try:
            result = self._deps.chain.run(request, emitter)
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Sorry, I couldn't do that: {exc.message}")]}

        pending = self._proposal(state, query, df, result)
        if pending is None:  # read-only answer or chart: nothing to approve
            return {"pending": None, "messages": [AIMessage(result.summary)]}

        emitter.approval_required(pending["kind"], pending, title="Approve this change")
        return {"pending": pending, "messages": [AIMessage(result.summary)]}

    def _proposal(self, state: SessionState, query: str, df: pd.DataFrame, result: ExecutionResult) -> dict | None:
        """Turn a data-changing result into a pending proposal (None if read-only)."""
        if result.needs_approval:  # sandbox transform: approve the code BEFORE it runs
            return {
                "kind": PendingKind.SANDBOX_CODE.value,
                "query": query,
                "summary": result.summary,
                "draft": result.details["draft"],
            }
        if result.changed_data:  # tools/SQL: computed on a copy, saved as a proposed version
            proposal = self._deps.store.save(state["session_id"], result.df, note=f"Proposed: {query}"[:200])
            return {
                "kind": PendingKind.DATA_CHANGE.value,
                "query": query,
                "summary": result.summary,
                "tier": result.tier,
                "version": proposal.model_dump(mode="json"),
                "before": {"rows": len(df), "columns": len(df.columns)},
                "after": {"rows": len(result.df), "columns": len(result.df.columns)},
                "preview": preview_rows(result.df),
                "tool_details": result.details.get("steps", []),  # per-tool details, e.g. the typo merges
            }
        return None

    # ------------------------------------------------------------------
    # Human in the loop
    # ------------------------------------------------------------------
    def review(self, state: SessionState) -> Command:
        """Pause for the user's decision, then go to `apply` or end."""
        pending = state["pending"]
        # Run stops here; the checkpointer saves everything. It resumes when the
        # API calls graph.invoke(Command(resume={...}), config).
        decision = ReviewDecision.model_validate(interrupt(pending))

        if decision.action == "reject":
            note = f" Feedback noted: {decision.feedback}" if decision.feedback else ""
            return Command(goto=END, update={"pending": None, "messages": [AIMessage(f"Okay, I did not apply it.{note}")]})

        if decision.action == "edit":
            try:
                pending = self._edit(pending, decision)
            except ValueError as exc:
                return Command(goto=END, update={"pending": None, "messages": [AIMessage(f"Could not use the edit: {exc}")]})

        return Command(goto="apply", update={"pending": pending})

    def _edit(self, pending: dict, decision: ReviewDecision) -> dict:
        """Apply the user's edit to a proposal."""
        kind = pending["kind"]
        if kind == PendingKind.CLEANING_PLAN and decision.steps is not None:
            unknown = [s.get("name") for s in decision.steps if not self._deps.registry.has(s.get("name", ""))]
            if unknown:
                raise ValueError(f"unknown tool(s): {unknown}")
            return {**pending, "steps": decision.steps}
        if kind == PendingKind.SANDBOX_CODE and decision.code:
            return {**pending, "draft": {**pending["draft"], "code": decision.code}}
        raise ValueError(f"a '{kind}' proposal can't be edited this way (approve or reject it)")

    def apply(self, state: SessionState) -> dict[str, Any]:
        """Carry out an approved proposal and save the new dataset version."""
        emitter = self._emitter()
        pending = state["pending"]
        kind = pending["kind"]

        try:
            with emitter.step(f"Applying {kind.replace('_', ' ')}") as step:
                version, summary = self._apply(kind, pending, state, emitter, step.step_id)
                step.set_result(summary=summary)
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Could not apply the change: {exc.message}")]}

        if version is None:
            return {"pending": None, "messages": [AIMessage(f"{summary} (no data changed)")]}

        ref = version.model_dump(mode="json")
        emitter.card("dataset_version", ref, title=f"Saved version {version.version}")
        return {
            "pending": None,
            "dataset": ref,
            "history": [*state.get("history", []), ref],
            "messages": [AIMessage(f"Done: {summary}")],
        }

    def _apply(
        self, kind: str, pending: dict, state: SessionState, emitter: EventEmitter, parent_id: str
    ) -> tuple[DatasetVersion | None, str]:
        """Returns (new version or None if nothing changed, summary)."""
        if kind == PendingKind.DATA_CHANGE:
            # Already computed and saved as a proposal before review: make it current, with a final label.
            version = DatasetVersion.model_validate(pending["version"])
            return version.model_copy(update={"note": pending["summary"][:200]}), pending["summary"]

        request = ExecutionRequest(
            query=pending.get("query", ""), df=self._load(state), dataset_name=state["dataset_name"]
        )
        if kind == PendingKind.CLEANING_PLAN:
            calls = [ToolCall(name=s["name"], args=s.get("args") or {}) for s in pending["steps"]]
            result = ToolExecutor(self._deps.registry, StaticToolPlanner(calls)).execute(request, emitter, parent_id)
        elif kind == PendingKind.SANDBOX_CODE:
            if self._deps.sandbox is None:
                raise ExecutorError("The sandbox is not configured")
            draft = CodeDraft.model_validate(pending["draft"])
            result = self._deps.sandbox.run_draft(request, draft, emitter, parent_id)
        else:
            raise ExecutorError(f"Unknown proposal kind '{kind}'")

        if not result.changed_data:
            return None, result.summary
        return self._deps.store.save(state["session_id"], result.df, note=result.summary[:200]), result.summary

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _emitter() -> EventEmitter:
        return EventEmitter(StreamWriterSink())

    def _load(self, state: SessionState) -> pd.DataFrame:
        return self._deps.store.load(DatasetVersion.model_validate(state["dataset"]))


def _last_user_message(state: SessionState) -> str:
    return next((str(m.content) for m in reversed(state.get("messages", [])) if m.type == "human"), "")


def preview_rows(df: pd.DataFrame, n: int = 10) -> dict[str, Any]:
    """First rows as JSON-safe lists (NaN -> None)."""
    head = df.head(n)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[None if pd.isna(v) else to_python(v) for v in row] for row in head.itertuples(index=False)],
    }
