"""Checkpointer factory.

The checkpointer saves the graph state after every step, per conversation
(`thread_id`): chat history (state["messages"]), dataset version refs,
pending approvals... so a session survives restarts and a graph paused by
`interrupt()` can resume later.

    postgres -> PostgresSaver (production)
    memory   -> InMemorySaver (tests/offline; lost on restart)
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigError
from app.infrastructure.database.postgres import create_pool


def create_checkpointer(settings: Settings | None = None, pool: ConnectionPool | None = None) -> BaseCheckpointSaver:
    """Build the configured checkpointer (AI_CHECKPOINTER)."""
    s = settings or get_settings()
    match s.checkpointer:
        case "postgres":
            saver = PostgresSaver(pool or create_pool(s))
            saver.setup()  # creates/migrates LangGraph's tables; safe to call every start
            return saver
        case "memory":
            return InMemorySaver()
        case other:
            raise ConfigError(f"Unknown checkpointer '{other}'. Supported: postgres, memory")


# ----------------------------------------------------------------------
# Manual check:  python app/infrastructure/checkpoint/factory.py
# Run it TWICE: the message count grows across runs, proving the chat
# history is persisted in PostgreSQL (not in memory).
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import START, MessagesState, StateGraph

    def reply(state: MessagesState) -> dict:
        """Tiny node: answers with how many messages it has seen."""
        return {"messages": [AIMessage(f"I have seen {len(state['messages'])} message(s) so far.")]}

    builder = StateGraph(MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    graph = builder.compile(checkpointer=create_checkpointer())

    config = {"configurable": {"thread_id": "checkpoint-demo"}}
    result = graph.invoke({"messages": [HumanMessage("hello")]}, config)

    print(f"Thread 'checkpoint-demo' now has {len(result['messages'])} messages:")
    for message in result["messages"]:
        print(f"  {message.type:<6} {message.content}")
