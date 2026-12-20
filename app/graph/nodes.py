"""Graph nodes for a session.

    upload: ingest -> profile -> plan_cleaning (explains the gaps, offers cleaning; no card yet)
    chat:   respond -> [review -> apply]
            respond first works out the intent: "clean it" / "yes" to the offer opens the
            cleaning plan card, "prepare for ML" the recipe card, "train a model" the training
            plan card; data requests go to the tiers, the rest is answered directly.

Rules:
  * DataFrames never go into state: nodes load them from the DatasetStore.
  * Anything that changes data stops at `review` (interrupt) first.
  * `review` has no side effects before interrupt(): LangGraph re-runs a
    paused node from its top when it resumes.
"""

import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import AIMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from app.core.exceptions import AppError, DatasetError, ExecutorError
from app.core.logger import get_logger
from app.events.emitter import EventEmitter
from app.events.models import EventType, StepStatus
from app.events.sinks import FanOutSink, LoggingSink
from app.executors.code_generator import CodeDraft
from app.executors.models import ExecutionRequest, ExecutionResult
from app.executors.tool_executor import ToolExecutor
from app.executors.tool_planner import StaticToolPlanner, ToolCall
from app.graph.deps import GraphDeps
from app.graph.state import PendingKind, ReviewDecision, SessionState
from app.graph.streaming import StreamWriterSink
from app.infrastructure.storage.base import DatasetVersion
from app.preprocessing.explain import explain_recipe
from app.preprocessing.recipe import Recipe
from app.services.data_brief import build_brief
from app.services.gap_report import describe_gaps
from app.services.intent_classifier import Intent, IntentDecision
from app.services.replies import describe_prepared, describe_saved
from app.services.profiling_service import DatasetProfile
from app.tools.base import to_python
from app.training.comparer import ModelScore
from app.training.explain import describe_result, explain_plan

logger = get_logger(__name__)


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
        df = self._load(state)
        _show_first_rows(emitter, df, "of your data")
        with emitter.step("Profiling dataset") as step:
            profile = self._deps.profiler.profile(df, state["dataset_name"])
            step.set_result(rows=profile.rows, duplicate_rows=profile.duplicate_rows, missing_cells=profile.missing_cells)
        emitter.card("profile", profile.to_card(), title=f"Profile of {profile.dataset_name}")
        brief = build_brief(profile)
        logger.info("data brief: %s chars (~%s tokens) for LLM prompts", f"{len(brief):,}", f"{len(brief) // 4:,}")
        return {"profile": profile.model_dump(mode="json"), "brief": brief}

    def plan_cleaning(self, state: SessionState) -> dict[str, Any]:
        """Explain the gaps in plain language. No approval card yet: it opens when the user
        asks for cleaning ("clean it", or "yes" to this offer), see `_offer_plan`."""
        emitter = self._emitter()
        with emitter.step("Checking what needs cleaning") as step:
            profile = DatasetProfile.model_validate(state["profile"])
            plan = self._deps.cleaning_planner.plan(profile, self._deps.registry.names())
            step.set_result(steps=len(plan.steps))
        return {
            "pending": None,
            "cleaning_offered": bool(plan.steps),
            "messages": [AIMessage(describe_gaps(profile, plan))],
        }

    # ------------------------------------------------------------------
    # Chat flow
    # ------------------------------------------------------------------
    def respond(self, state: SessionState) -> dict[str, Any]:
        """Work out the intent first; only data requests go through the 3-tier chain."""
        emitter = self._emitter()
        query = _last_user_message(state)
        request = self._request(state, query)  # None before any upload
        started = time.perf_counter()
        decision = self._deps.intent_classifier.classify(
            query,
            request.data_summary() if request else "",
            history=_recent_history(state),
            cleaning_offered=bool(state.get("cleaning_offered")),
        )
        logger.info(
            "intent: %s (%d ms)%s",  # ~0 ms = keyword fast path, otherwise the LLM decided
            decision.intent.value,
            (time.perf_counter() - started) * 1000,
            f" | understood as: {decision.standalone_query}" if decision.standalone_query else "",
        )

        if decision.intent == Intent.CLEAN:
            emitter.routing(decision.intent.value, "You asked to clean the data: preparing the cleaning plan")
            return self._offer_plan(state, request)
        if decision.intent == Intent.PREPARE:
            emitter.routing(decision.intent.value, "You asked to prepare the data for a model")
            return self._offer_recipe(state, request, query)
        if decision.intent == Intent.TRAIN:
            emitter.routing(decision.intent.value, "You asked to train a model")
            return self._offer_training(state, query)
        if decision.intent != Intent.DATA:
            emitter.routing(decision.intent.value, "Not a data request: answered directly")
            return {"pending": None, "messages": [AIMessage(self._chat_reply(decision, state))]}
        if request is None:
            return {"messages": [AIMessage("Please upload a CSV file first.")]}

        standalone = decision.standalone_query.strip()
        if standalone and standalone != query:  # follow-up resolved with the conversation
            with emitter.step(f"Understood as: {standalone}"):
                pass
            query = standalone
            request = request.model_copy(update={"query": standalone})

        df = request.df
        try:
            result = self._deps.chain.run(request, emitter)
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Sorry, I couldn't do that: {exc.message}")]}

        # The UI shows the summary; the hidden context note is what the LLM remembers next turn.
        reply = AIMessage(result.summary, additional_kwargs={"context": _context_note(result)})
        pending = self._proposal(state, query, df, result)
        if pending is None:  # read-only answer or chart: nothing to approve
            return {"pending": None, "messages": [reply]}

        emitter.approval_required(pending["kind"], pending, title="Approve this change")
        return {"pending": pending, "messages": [reply]}

    HELP_TEXT = (
        "I can:\n"
        "- **clean** your data (missing values, typos, types, duplicates) - you approve every change\n"
        "- **answer questions**, e.g. *average price per region*\n"
        "- **draw charts**, e.g. *plot sales by month*\n"
        "- **prepare data for a model** (encoding, outliers, class balance)\n"
        "- **train models**: compare many algorithms and keep the best one\n"
    )

    def _offer_plan(self, state: SessionState, request: ExecutionRequest | None) -> dict[str, Any]:
        """Plan on the CURRENT data (it may have changed since upload) and show the approval card."""
        if request is None:
            return {"messages": [AIMessage("Please upload a CSV file first.")]}
        emitter = self._emitter()
        with emitter.step("Planning data cleaning") as step:
            profile = self._deps.profiler.profile(request.df, state["dataset_name"])
            plan = self._deps.cleaning_planner.plan(profile, self._deps.registry.names())
            step.set_result(steps=len(plan.steps))

        if not plan.steps:
            return {
                "pending": None,
                "cleaning_offered": False,
                "messages": [AIMessage("Nothing left to clean - the data looks clean. Ask me anything about it.")],
            }
        pending = {
            "kind": PendingKind.CLEANING_PLAN.value,
            "summary": f"Proposed {len(plan.steps)} cleaning step(s)",
            "steps": [s.model_dump() for s in plan.steps],
            "notes": plan.notes,
        }
        emitter.approval_required(pending["kind"], pending, title="Approve the cleaning plan")
        return {
            "pending": pending,
            "cleaning_offered": False,
            "messages": [AIMessage("Here are the changes. Untick anything you don't want, then approve.")],
        }

    def _offer_recipe(self, state: SessionState, request: ExecutionRequest | None, message: str) -> dict[str, Any]:
        """Explain how each column will be prepared for a model, then ask for approval."""
        if request is None:
            return {"messages": [AIMessage("Please upload a CSV file first.")]}
        emitter = self._emitter()
        with emitter.step("Planning data preparation for ML") as step:
            profile = self._deps.profiler.profile(request.df, state["dataset_name"])
            left = self._deps.cleaning_planner.plan(profile, self._deps.registry.names()).steps
            target = _named_column(message, request.df.columns) or profile.target_guess
            suggest_cleaning = bool(left) and not state.get("cleaning_decided") and not _ANYWAY.search(message)
            recipe = None
            if target and not suggest_cleaning:
                recipe = self._deps.recipe_planner.plan(profile, request.df, target)
            step.set_result(target=target, cleaning_left=len(left))

        version = state["dataset"]["version"]
        if suggest_cleaning:  # never reviewed: suggest it once; the user can still go on
            reply = (f"Before preparing for a model: {len(left)} cleaning step(s) haven't been reviewed yet. "
                     'Say **"clean it"** to see them, or **"prepare anyway"** to use version '
                     f"{version} as it is.")
            return {"cleaning_offered": True, "messages": [AIMessage(reply)]}
        if recipe is None:
            return {"messages": [AIMessage('Which column do you want to predict? For example: "prepare to predict Price".')]}
        pending = {
            "kind": PendingKind.ML_RECIPE.value,
            "summary": f"Prepare the data to predict {recipe.target} ({recipe.task})",
            "recipe": recipe.model_dump(),
        }
        emitter.approval_required(pending["kind"], pending, title="Approve the ML preparation")
        text = explain_recipe(recipe) + f"\n\nThis uses your latest data, version {version}."
        if left:  # the user skipped these on purpose
            text += f" {len(left)} cleaning step(s) you skipped are not applied."
        return {"pending": pending, "cleaning_offered": False, "messages": [AIMessage(text)]}

    def _request(self, state: SessionState, query: str) -> ExecutionRequest | None:
        if not state.get("dataset"):
            return None
        return ExecutionRequest(
            query=query, df=self._load(state), dataset_name=state["dataset_name"], brief=state.get("brief", "")
        )

    def _chat_reply(self, decision: IntentDecision, state: SessionState) -> str:
        """Reply to a message that isn't a data request (no tier runs)."""
        ref = state.get("dataset")
        about = (
            f"You're working on **{state['dataset_name']}** (version {ref['version']})."
            if ref
            else "Upload a CSV file to get started."
        )
        match decision.intent:
            case Intent.GREETING:
                ask = " What would you like to do - clean it, ask a question, or see a chart?" if ref else ""
                return f"👋 Hi! {about}{ask}"
            case Intent.HELP:
                return f"{self.HELP_TEXT}\n{about}"
            case Intent.STATUS:
                return self._status(state, about)
            case Intent.CONCEPT:
                return decision.reply or "Good question - could you say a bit more?"
            case _:
                return f"I can only help with your data. {about} Try: *show missing values per column*."

    @staticmethod
    def _status(state: SessionState, about: str) -> str:
        """Session summary. A later step adds the 'still left' list here."""
        lines = [about]
        changes = [v.get("note", "") for v in state.get("history", [])[1:]]
        lines.append("Changes so far: " + ("; ".join(changes) if changes else "none yet."))
        if training := state.get("training"):
            lines.append(f"Trained model: **{training['best']}** predicts {training['target']} "
                         f"({training['metric']} {_score_text(training['score'])} in cross-validation).")
        elif state.get("recipe"):
            lines.append(f"Data prepared to predict {state['recipe']['recipe']['target']}; no model trained yet.")
        if pending := state.get("pending"):
            lines.append(f"Waiting for your approval: {pending.get('summary', '')}")
        return "\n\n".join(lines)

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
            update: dict[str, Any] = {"pending": None, "messages": [AIMessage(f"Okay, I did not apply it.{note}")]}
            if pending["kind"] == PendingKind.CLEANING_PLAN:
                update["cleaning_decided"] = True
            return Command(goto=END, update=update)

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
        if kind == PendingKind.ML_RECIPE and decision.steps is not None:
            recipe = Recipe.model_validate({**pending["recipe"], "steps": decision.steps})  # bad action -> error
            known = {s["column"] for s in pending["recipe"]["steps"]}
            if unknown := [s.column for s in recipe.steps if s.column not in known]:
                raise ValueError(f"unknown column(s): {unknown}")
            return {**pending, "recipe": recipe.model_dump()}
        if kind == PendingKind.TRAINING_PLAN and decision.steps is not None:
            offered = {m["name"] for m in pending["models"]}
            chosen = {s.get("name") for s in decision.steps}
            if unknown := chosen - offered:
                raise ValueError(f"unknown model(s): {sorted(unknown)}")
            if not chosen:
                raise ValueError("pick at least one model")
            return {**pending, "models": [{**m, "selected": m["name"] in chosen} for m in pending["models"]]}
        if kind == PendingKind.SANDBOX_CODE and decision.code:
            return {**pending, "draft": {**pending["draft"], "code": decision.code}}
        raise ValueError(f"a '{kind}' proposal can't be edited this way (approve or reject it)")

    def apply(self, state: SessionState) -> dict[str, Any]:
        """Carry out an approved proposal and save the new dataset version."""
        emitter = self._emitter()
        pending = state["pending"]
        kind = pending["kind"]
        if kind == PendingKind.ML_RECIPE:  # the prepared copy is not a dataset version
            return self._apply_recipe(state, pending, emitter)
        if kind == PendingKind.TRAINING_PLAN:  # neither is a trained model
            return self._apply_training(state, pending, emitter)

        try:
            with emitter.step(f"Applying {kind.replace('_', ' ')}") as step:
                version, summary, changes = self._apply(kind, pending, state, emitter, step.step_id)
                step.set_result(summary=summary)
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Could not apply the change: {exc.message}")]}

        decided = {"cleaning_decided": True} if kind == PendingKind.CLEANING_PLAN else {}
        if version is None:
            return {"pending": None, **decided, "messages": [AIMessage(f"Nothing needed changing: {summary}")]}

        ref = version.model_dump(mode="json")
        emitter.card("dataset_version", ref, title=f"Saved version {version.version}")
        df = self._deps.store.load(version)
        _show_first_rows(emitter, df, f"of version {version.version}")
        with emitter.step("Refreshing data facts") as step:  # the LLM must see the CHANGED data
            profile = self._deps.profiler.profile(df, state["dataset_name"])
            brief = build_brief(profile)
            step.set_result(brief_chars=len(brief))
        return {
            "pending": None,
            "dataset": ref,
            "history": [*state.get("history", []), ref],
            "profile": profile.model_dump(mode="json"),
            "brief": brief,
            **decided,
            "messages": [AIMessage(describe_saved(version.version, _shape(state["dataset"]), df.shape, changes))],
        }

    def _apply_recipe(self, state: SessionState, pending: dict, emitter: EventEmitter) -> dict[str, Any]:
        """Fit the approved recipe (training rows only) and save the prepared copy."""
        recipe = Recipe.model_validate(pending["recipe"])
        try:
            with emitter.step("Preparing data for ML") as step:
                prepared = self._deps.recipe_builder.build(self._load(state), recipe)
                store = self._deps.recipe_store
                ref = store.save(state["session_id"], prepared, recipe) if store else prepared.details
                step.set_result(summary=prepared.summary)
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Could not prepare the data: {exc.message}")]}
        _show_first_rows(emitter, prepared.train, "of the prepared training data")
        reply = describe_prepared(prepared, recipe, state["dataset"]["version"])
        reply += ' Say **"train a model"** to compare models and find the best one.'
        ref = {**ref, "dataset_version": state["dataset"]["version"]}
        return {"pending": None, "recipe": ref, "training": None, "messages": [AIMessage(reply)]}

    # ------------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------------
    def _offer_training(self, state: SessionState, message: str) -> dict[str, Any]:
        """Explain which models will be compared and how they are scored, then ask for approval."""
        if not state.get("dataset"):
            return {"messages": [AIMessage("Please upload a CSV file first.")]}
        ref, version = state.get("recipe"), state["dataset"]["version"]
        if not ref or self._deps.recipe_store is None:
            return {"messages": [AIMessage(
                "Before training, the data needs to be prepared for a model (categories turned into numbers, "
                'extreme values capped, classes balanced). Say **"prepare it for ML to predict <column>"** first.')]}
        if ref.get("dataset_version", version) != version:
            return {"messages": [AIMessage(
                f"Your data changed after it was prepared (prepared from version {ref['dataset_version']}, "
                f'latest is version {version}). Say **"prepare it for ML"** again so training uses the latest data.')]}

        emitter = self._emitter()
        with emitter.step("Choosing models to compare") as step:
            train, test, saved = self._deps.recipe_store.load(state["session_id"])
            recipe, classes = saved["recipe"], _classes(saved)
            found, metric, folds = self._deps.trainer.plan(recipe, train, classes)
            named = _named_models(message, [c.name for c in found.candidates])
            step.set_result(models=len(found.candidates), named=named)

        pending = {
            "kind": PendingKind.TRAINING_PLAN.value,
            "summary": f"Train and compare models to predict {recipe.target} ({recipe.task})",
            "target": recipe.target, "task": recipe.task, "metric": metric.label, "folds": folds,
            "models": [{"name": c.name, "why": c.why, "selected": not named or c.name in named}
                       for c in found.candidates],
            "skipped": [{"name": n, "reason": r} for n, r in found.skipped],
        }
        emitter.approval_required(pending["kind"], pending, title="Approve the training plan")
        text = explain_plan(recipe.target, recipe.task, found, metric, folds, len(train), len(test),
                            selected=len(named) or None)
        if named:
            text += f"\n\nYou named {', '.join(named)}, so only {'that one is' if len(named) == 1 else 'those are'} ticked."
        text += "\n\nUntick any model you don't want, then approve. Training can take a minute or two."
        return {"pending": pending, "messages": [AIMessage(text)]}

    def _apply_training(self, state: SessionState, pending: dict, emitter: EventEmitter) -> dict[str, Any]:
        """Compare the approved models (live progress per model), keep the best, save it."""
        only = {m["name"] for m in pending["models"] if m.get("selected", True)}
        try:
            train, test, saved = self._deps.recipe_store.load(state["session_id"])
            with emitter.step(f"Comparing {len(only)} models") as step:
                result = self._deps.trainer.train(
                    train, test, saved["recipe"], saved["transformer"], _classes(saved),
                    progress=_model_progress(emitter, step.step_id, pending["metric"]), only=only,
                )
                step.set_result(best=result.best.name, metric=result.metric.label, score=result.best.score)
            store = self._deps.training_store
            payload = (store.save(state["session_id"], result, saved["target_encoder"]) if store
                       else result.to_dict())
        except AppError as exc:
            emitter.error(exc.message, exc.code)
            return {"pending": None, "messages": [AIMessage(f"Could not train the models: {exc.message}")]}

        emitter.card("training_results", payload, title=f"Best model: {result.best.name}")
        training = {"best": result.best.name, "target": result.target, "task": result.task,
                    "metric": result.metric.label, "score": result.best.score, "test": {
                        k: v for k, v in result.test.items() if isinstance(v, float)},
                    "folder": payload.get("folder"), "dataset_version": state["dataset"]["version"]}
        return {"pending": None, "training": training, "messages": [AIMessage(describe_result(result))]}

    def _apply(
        self, kind: str, pending: dict, state: SessionState, emitter: EventEmitter, parent_id: str
    ) -> tuple[DatasetVersion | None, str, list[str]]:
        """Returns (new version or None if nothing changed, summary, one line per change)."""
        if kind == PendingKind.DATA_CHANGE:
            # Already computed and saved as a proposal before review: make it current, with a final label.
            version = DatasetVersion.model_validate(pending["version"])
            changes = [d["summary"] for d in pending.get("tool_details", []) if d.get("summary")]
            note = pending["summary"][:200]
            return version.model_copy(update={"note": note}), pending["summary"], changes or [pending["summary"]]

        request = ExecutionRequest(
            query=pending.get("query", ""),
            df=self._load(state),
            dataset_name=state["dataset_name"],
            brief=state.get("brief", ""),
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

        changes = [s["summary"] for s in result.details.get("steps", []) if s.get("summary")] or [result.summary]
        if not result.changed_data:
            return None, result.summary, changes
        version = self._deps.store.save(state["session_id"], result.df, note=result.summary[:200])
        return version, result.summary, changes

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _emitter() -> EventEmitter:
        """Events go to the UI stream AND the terminal log."""
        return EventEmitter(FanOutSink(StreamWriterSink(), LoggingSink()))

    def _load(self, state: SessionState) -> pd.DataFrame:
        return self._deps.store.load(DatasetVersion.model_validate(state["dataset"]))


def _last_user_message(state: SessionState) -> str:
    return next((str(m.content) for m in reversed(state.get("messages", [])) if m.type == "human"), "")


_ANYWAY = re.compile(r"\b(anyway|as it is|as is|skip (the )?cleaning|without cleaning)\b", re.I)


def _shape(dataset: dict[str, Any]) -> tuple[int, int]:
    """(rows, columns) of a stored dataset version reference."""
    return int(dataset.get("rows") or 0), len(dataset.get("columns") or [])


def _score_text(score: float) -> str:
    return f"{score:,.0f}" if abs(score) >= 100 else f"{score:.3f}"


def _classes(saved: dict[str, Any]) -> list[str] | None:
    encoder = saved.get("target_encoder")
    return [str(c) for c in encoder.classes_] if encoder is not None else None


_MODEL_ALIASES = {"rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM", "svm": "SVC", "knn": "KNN",
                  "logistic": "Logistic Regression", "naive bayes": "Naive Bayes", "polynomial": "Polynomial Regression",
                  "linear regression": "Multiple Linear Regression", "elasticnet": "Elastic Net",
                  "gradient boost": "Gradient Boosting", "decision tree": "Decision Tree", "random forest": "Random Forest"}


def _named_models(message: str, names: list[str]) -> list[str]:
    """Models the user named ('train only random forest and xgboost'); empty = all."""
    text = message.lower()
    found = {n for n in names if re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", text)}
    found |= {full for alias, full in _MODEL_ALIASES.items()
              if full in names and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text)}
    if "SVC" in names and "svm" in text:
        found.add("SVC")
    if "SVR" in names and ("svm" in text or "svr" in text):
        found.add("SVR")
    return [n for n in names if n in found]


def _model_progress(emitter: EventEmitter, parent_id: str, metric: str):
    """One step row per model in the UI: 'Training XGBoost (13/14)' -> done with its score."""
    started: dict[str, str] = {}

    def report(stage: str, name: str, position: int, total: int, score: ModelScore | None) -> None:
        title = f"Training {name} ({position}/{total})"
        base = {"model": name, "position": position, "total": total}
        if stage == "started":
            event = emitter.emit(EventType.STEP_STARTED, title=title, status=StepStatus.RUNNING,
                                 parent_id=parent_id, payload=base)
            started[name] = event.step_id
        elif score is not None and score.error:
            emitter.emit(EventType.STEP_FAILED, title=title, status=StepStatus.FAILED, step_id=started[name],
                         parent_id=parent_id, payload={**base, "error": score.error})
        elif score is not None:
            emitter.emit(EventType.STEP_COMPLETED, title=title, status=StepStatus.COMPLETED,
                         step_id=started[name], parent_id=parent_id,
                         payload={**base, "metric": metric, "score": round(score.score, 4), "overfit": score.overfit,
                                  "duration_ms": int(score.seconds * 1000)})

    return report


def _named_column(message: str, columns: Iterable[str]) -> str | None:
    """The longest column name written in the message ('predict Total Sales' -> 'Total Sales')."""
    text = message.lower()
    named = [str(c) for c in columns if re.search(rf"(?<!\w){re.escape(str(c).lower())}(?!\w)", text)]
    return max(named, key=len) if named else None


PREVIEW_ROWS = 5  # rows shown after upload and after every saved change


def _show_first_rows(emitter: EventEmitter, df: pd.DataFrame, what: str) -> None:
    """Show the first rows as a table in the chat, so the user sees the data itself."""
    head = df.head(PREVIEW_ROWS).copy()
    for column in head.select_dtypes(include=["datetime", "datetimetz"]).columns:
        dates = head[column]
        has_time = bool((dates.dropna() != dates.dropna().dt.normalize()).any())
        head[column] = dates.dt.strftime("%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d")  # readable, display only
    preview = preview_rows(head, n=PREVIEW_ROWS)
    title = f"First {PREVIEW_ROWS} rows {what} ({len(df):,} rows x {df.shape[1]} columns)"
    emitter.table(preview["columns"], preview["rows"], title=title)


HISTORY_MESSAGES = 6  # recent messages the intent LLM sees (short-term memory)
HISTORY_CHARS = 3000  # hard cap on the history text
CONTEXT_ROWS = 5      # result rows remembered per answer


def _recent_history(state: SessionState) -> str:
    """Last few messages BEFORE the current one, oldest first. Assistant replies use their
    hidden context note (SQL, result preview...) when they have one."""
    lines = []
    for m in state.get("messages", [])[:-1][-HISTORY_MESSAGES:]:
        text = m.additional_kwargs.get("context") or str(m.content)
        lines.append(f"{'User' if m.type == 'human' else 'Assistant'}: {text[:800]}")
    return "\n".join(lines)[-HISTORY_CHARS:]


def _context_note(result: ExecutionResult) -> str:
    """What the LLM should remember about an answer: SQL, a few result rows, output, tools used."""
    d = result.details
    parts = [f"({result.tier}) {d.get('explanation') or result.summary}"]
    if sql := d.get("sql"):
        parts.append(f"SQL: {sql}")
    if d.get("columns") and d.get("preview"):
        rows = [" | ".join(map(str, r)) for r in d["preview"][:CONTEXT_ROWS]]
        more = f"\n... {d['row_count']} rows in total" if d.get("row_count", 0) > CONTEXT_ROWS else ""
        parts.append("Result:\n" + " | ".join(d["columns"]) + "\n" + "\n".join(rows) + more)
    if out := d.get("stdout"):
        parts.append(f"Output: {out[:400]}")
    if steps := d.get("steps"):
        parts.append("Tools: " + "; ".join(f"{s.get('tool')}: {s.get('summary')}" for s in steps))
    return "\n".join(parts)[:1500]


def preview_rows(df: pd.DataFrame, n: int = 10) -> dict[str, Any]:
    """First rows as JSON-safe lists (NaN -> None)."""
    head = df.head(n)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[None if pd.isna(v) else to_python(v) for v in row] for row in head.itertuples(index=False)],
    }
