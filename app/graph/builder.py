"""Builds the session graph.

    graph = build_session_graph(create_default_deps(), create_checkpointer())
    config = {"configurable": {"thread_id": session_id}}

    # upload
    graph.stream({"action": "upload", "session_id": ..., "upload_path": ...}, config,
                 stream_mode=["custom", "updates"])
    # chat
    graph.stream({"action": "chat", "messages": [HumanMessage("...")]}, config, ...)
    # answer an approval
    graph.stream(Command(resume={"action": "approve"}), config, ...)

"custom" chunks are UI events; an "updates" chunk with "__interrupt__"
means the run paused for approval.
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.deps import GraphDeps
from app.graph.nodes import SessionNodes
from app.graph.state import SessionState


def build_session_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    nodes = SessionNodes(deps)
    builder = StateGraph(SessionState)

    builder.add_node("ingest", nodes.ingest)
    builder.add_node("profile", nodes.profile)
    builder.add_node("plan_cleaning", nodes.plan_cleaning)
    builder.add_node("respond", nodes.respond)
    builder.add_node("review", nodes.review, destinations=("apply", END))
    builder.add_node("apply", nodes.apply)

    builder.add_conditional_edges(START, nodes.route_action, ["ingest", "respond"])
    builder.add_edge("ingest", "profile")
    builder.add_edge("profile", "plan_cleaning")
    builder.add_conditional_edges("plan_cleaning", nodes.needs_review, ["review", END])
    builder.add_conditional_edges("respond", nodes.needs_review, ["review", END])
    builder.add_edge("apply", END)

    return builder.compile(checkpointer=checkpointer)


# ----------------------------------------------------------------------
# Manual check:  python app/graph/builder.py
#   Part 1 runs offline: keyword router, tools tier only, in-memory checkpointer.
#   Part 2 is real: LLM 3-tier chain + PostgreSQL checkpointer
#   (needs OPENAI_API_KEY and DATABASE_URL).
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import uuid

    import pandas as pd
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from app.core.config import get_settings
    from app.executors.chain import ExecutorChain
    from app.executors.tier_router import KeywordTierRouter
    from app.executors.tool_executor import ToolExecutor
    from app.executors.tool_planner import KeywordToolPlanner
    from app.graph.deps import create_default_deps
    from app.infrastructure.storage.base import DatasetVersion
    from app.infrastructure.storage.local_store import LocalDatasetStore
    from app.tools.registry import tool_registry

    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = settings.data_dir / "demo_customers.csv"
    pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3, 4, 5],
            "plan": ["basic", "pro", "pro", None, "basic", "pro"],
            "months": [12, 30, 30, None, 5, 8],
            "signup_date": ["2025-01-03", "2025-02-11", "2025-02-11", "2025-03-09", None, "2025-04-20"],
            "churned": [0, 1, 1, 0, 0, 1],
        }
    ).to_csv(csv_path, index=False)

    def run(graph, payload, config) -> None:
        """Stream one run: print UI events, pauses, and the last assistant message."""
        for mode, chunk in graph.stream(payload, config, stream_mode=["custom", "updates"]):
            if mode == "custom":
                print(f"   [{chunk['type']:<17}] {chunk['status']:<9} {chunk['title']}")
            elif "__interrupt__" in chunk:
                pending = chunk["__interrupt__"][0].value
                print(f"   PAUSED for approval: {pending['kind']} - {pending['summary']}")
                for step in pending.get("steps", []):
                    print(f"      step: {step['name']} {step.get('args', {})} <- {step.get('reason', '')}")
                for note in pending.get("notes", []):
                    print(f"      note: {note}")
        messages = graph.get_state(config).values.get("messages", [])
        if messages:
            print("   assistant:", messages[-1].content)

    def upload(session_id: str) -> dict:
        return {
            "action": "upload",
            "session_id": session_id,
            "upload_path": str(csv_path),
            "dataset_name": "customers.csv",
            "messages": [HumanMessage("Uploaded customers.csv")],
        }

    def chat(text: str) -> dict:
        return {"action": "chat", "messages": [HumanMessage(text)]}

    # --- Part 1: offline ------------------------------------------------
    print("=== Part 1: offline (keyword router, tools tier, in-memory state) ===")
    tool_registry.discover()
    store = LocalDatasetStore(settings.data_dir)
    offline = GraphDeps(
        store=store,
        registry=tool_registry,
        chain=ExecutorChain([ToolExecutor(tool_registry, KeywordToolPlanner())], KeywordTierRouter()),
    )
    graph = build_session_graph(offline, InMemorySaver())
    session = "graph-demo"
    store.delete_session(session)
    config = {"configurable": {"thread_id": session}}

    print("\n1) Upload: the bot explains the gaps (no approval card yet)")
    run(graph, upload(session), config)
    print("\n1b) 'clean it' opens the cleaning plan card")
    run(graph, chat("clean it"), config)
    print("\n2) Edit the plan: keep only drop_duplicates")
    run(graph, Command(resume={"action": "edit", "steps": [{"name": "drop_duplicates"}]}), config)
    print("\n3) Chat 'fill missing values', then reject")
    run(graph, chat("fill missing values"), config)
    run(graph, Command(resume={"action": "reject", "feedback": "not yet"}), config)
    print("\n4) Same request, then approve")
    run(graph, chat("fill missing values"), config)
    run(graph, Command(resume={"action": "approve"}), config)

    final = graph.get_state(config).values
    print("\nAccepted versions:", [(v["version"], v["note"]) for v in final["history"]])
    print("Current data:\n", store.load(DatasetVersion.model_validate(final["dataset"])))
    store.delete_session(session)

    # --- Part 2: real LLM + PostgreSQL -----------------------------------
    if settings.openai_api_key is None or settings.database_url is None:
        print("\nPart 2 skipped: OPENAI_API_KEY and DATABASE_URL are needed.")
    else:
        from app.infrastructure.checkpoint.factory import create_checkpointer

        print("\n=== Part 2: real LLM + PostgreSQL ===")
        deps = create_default_deps(settings)
        graph = build_session_graph(deps, create_checkpointer(settings))
        session = f"demo-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": session}}

        print("\n1) Upload (gaps explained), say 'yes' to the offer, then approve the plan")
        run(graph, upload(session), config)
        run(graph, chat("yes"), config)
        run(graph, Command(resume={"action": "approve"}), config)
        print("\n2) Question (read-only, no approval)")
        run(graph, chat("how many customers are on each plan?"), config)
        print("\n3) Data change (needs approval), then approve")
        run(graph, chat("add a column with months squared"), config)
        run(graph, Command(resume={"action": "approve"}), config)

        # Proof of persistence: a brand-new graph + checkpointer reads the same thread.
        reloaded = build_session_graph(deps, create_checkpointer(settings)).get_state(config).values
        print(f"\nReloaded thread '{session}' from PostgreSQL:")
        print("  messages:", len(reloaded["messages"]), "| current version:", reloaded["dataset"]["version"],
              "| columns:", reloaded["dataset"]["columns"])
        deps.store.delete_session(session)
