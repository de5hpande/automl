"""Training through the chat graph, offline (keyword intents, no LLM): plan card -> edit -> results.

Run:  python -m pytest tests/training -q
"""

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.core.exceptions import SessionConflictError
from app.executors.chain import ExecutorChain
from app.executors.tier_router import KeywordTierRouter
from app.executors.tool_executor import ToolExecutor
from app.executors.tool_planner import KeywordToolPlanner
from app.graph.builder import build_session_graph
from app.graph.deps import GraphDeps
from app.graph.runner import SessionRunner
from app.infrastructure.storage.local_store import LocalDatasetStore
from app.preprocessing.store import RecipeStore
from app.tools.registry import tool_registry
from app.training.store import TrainingStore


@pytest.fixture()
def session(tmp_path):
    tool_registry.discover()
    store = LocalDatasetStore(tmp_path)
    deps = GraphDeps(
        store=store, registry=tool_registry,
        chain=ExecutorChain([ToolExecutor(tool_registry, KeywordToolPlanner())], KeywordTierRouter()),
        recipe_store=RecipeStore(tmp_path), training_store=TrainingStore(tmp_path),
    )
    saver = InMemorySaver()
    graph = build_session_graph(deps, saver)
    rng = np.random.default_rng(0)
    months = rng.integers(1, 48, 300)
    csv = tmp_path / "churn.csv"
    pd.DataFrame({"plan": rng.choice(["basic", "pro"], 300), "months": months,
                  "churned": np.where(months < 12, "Yes", "No")}).to_csv(csv, index=False)
    cfg = {"configurable": {"thread_id": "t1"}}

    def run(payload):
        for _ in graph.stream(payload, cfg, stream_mode=["custom"]):
            pass
        return graph.get_state(cfg)

    def say(text):
        return run({"action": "chat", "messages": [HumanMessage(text)]})

    run({"action": "upload", "session_id": "t1", "upload_path": str(csv), "dataset_name": "churn.csv",
         "messages": [HumanMessage("Uploaded")]})
    return run, say, SessionRunner(graph, store, saver)


def test_training_needs_prepared_data_first(session):
    _, say, runner = session
    state = say("train a model")
    assert "prepare" in state.values["messages"][-1].content.lower() and not state.next
    with pytest.raises(SessionConflictError):
        runner.training_results("t1")


def test_plan_card_edit_and_results(session):
    run, say, runner = session
    say("prepare it for ML anyway")
    run(Command(resume={"action": "approve"}))
    state = say("train a model")
    pending = state.values["pending"]
    assert pending["kind"] == "training_plan" and state.next == ("review",)
    assert {"Logistic Regression", "Naive Bayes"} <= {m["name"] for m in pending["models"]}

    state = run(Command(resume={"action": "edit", "steps": [{"name": "Logistic Regression"}, {"name": "Decision Tree"}]}))
    training = state.values["training"]
    assert training["best"] in {"Logistic Regression", "Decision Tree"}
    assert "is the best model for predicting churned" in state.values["messages"][-1].content
    results = runner.training_results("t1")
    assert len(results["leaderboard"]) == 2 and "confusion" in results["test"]


def test_unknown_model_in_edit_is_refused(session):
    run, say, _ = session
    say("prepare it for ML anyway")
    run(Command(resume={"action": "approve"}))
    say("train a model")
    state = run(Command(resume={"action": "edit", "steps": [{"name": "Magic Model"}]}))
    assert "unknown model" in state.values["messages"][-1].content and not state.values.get("training")
