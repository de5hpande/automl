"""Tool planners: decide WHICH tools to run (and with what arguments).

Strategy pattern - ToolExecutor works with any planner:
    KeywordToolPlanner - simple keyword rules, no LLM (testing stand-in)
    LLMToolPlanner     - LLM picks tools + arguments via bind_tools (production)
"""

import re
from abc import ABC, abstractmethod
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.exceptions import ExecutorError
from app.llm.factory import LLMFactory
from app.llm.prompts.tool_planning import TOOL_PLANNER_PROMPT
from app.tools.base import BaseDataTool


class ToolCall(BaseModel):
    """One planned tool run."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolPlanner(ABC):
    """Turns a user request into an ordered list of tool calls."""

    @abstractmethod
    def plan(self, query: str, tools: list[BaseDataTool], data_summary: str = "") -> list[ToolCall]:
        """Return the tools to run, in order. Empty list = no tool fits."""


class KeywordToolPlanner(ToolPlanner):
    """Matches keywords in the request to tool names.

    Testing stand-in for the LLM planner, so the tool tier works
    without an API key. Rules are checked in order.
    """

    # (regex, tool name) - order here = order tools run
    RULES: list[tuple[str, str]] = [
        (r"duplicat", "drop_duplicates"),
        (r"missing|blank|null|empty|fill", "fill_missing"),
    ]

    def plan(self, query: str, tools: list[BaseDataTool], data_summary: str = "") -> list[ToolCall]:
        available = {t.name for t in tools}
        text = query.lower()
        return [
            ToolCall(name=tool_name)
            for pattern, tool_name in self.RULES
            if tool_name in available and re.search(pattern, text)
        ]


class StaticToolPlanner(ToolPlanner):
    """Returns a fixed list of calls, e.g. an approved cleaning plan.

    No LLM and no guessing: what the user approved is exactly what runs.
    """

    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = list(calls)

    def plan(self, query: str, tools: list[BaseDataTool], data_summary: str = "") -> list[ToolCall]:
        return list(self._calls)


class LLMToolPlanner(ToolPlanner):
    """LLM picks tools AND their arguments via `bind_tools` (native tool calling).

    The returned ToolCall list is also what the user sees (and can edit)
    in the approval card before a data change is saved.

    Args:
        llm: Chat model. Defaults to the app's configured model.
    """

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        self._llm = llm or LLMFactory().create()

    def plan(self, query: str, tools: list[BaseDataTool], data_summary: str = "") -> list[ToolCall]:
        if not tools:
            return []

        chain = TOOL_PLANNER_PROMPT | self._llm.bind_tools([t.to_llm_schema() for t in tools])
        try:
            message = chain.invoke({"data": data_summary or "(not provided)", "query": query})
        except Exception as exc:
            raise ExecutorError(f"Tool planning failed: {exc}") from exc

        available = {t.name for t in tools}
        # Ignore any tool name the model invented.
        return [ToolCall(name=c["name"], args=c["args"]) for c in message.tool_calls if c["name"] in available]


# ----------------------------------------------------------------------
# Manual check:  python app/executors/tool_planner.py
#   The LLM section runs only when OPENAI_API_KEY is set.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.tools.registry import tool_registry

    tool_registry.discover()
    planner = KeywordToolPlanner()

    print("=== KeywordToolPlanner ===")
    for query in (
        "remove duplicates and fill missing values",
        "fill the blanks",
        "average sales per region",
    ):
        calls = planner.plan(query, tool_registry.list_tools())
        print(f"{query!r:<45} -> {[c.name for c in calls] or 'no tool fits'}")

    from app.core.config import get_settings

    if get_settings().openai_api_key is None:
        print("\n(LLMToolPlanner skipped: OPENAI_API_KEY not set)")
        raise SystemExit(0)

    summary = '- "customer_id" (int64)\n- "plan" (object)\n- "months" (float64, 2 missing)'
    llm_planner = LLMToolPlanner()
    print("\n=== LLMToolPlanner ===")
    for query in (
        "fill missing months with the median",
        "remove duplicate customers by customer_id, then fill blanks in plan with 'unknown'",
        "fill missing months with the median months of the same plan",
    ):
        calls = llm_planner.plan(query, tool_registry.list_tools(), summary)
        print(f"\n>>> {query}")
        for call in calls or []:
            print(f"    {call.name}({call.args})")
        if not calls:
            print("    no tool fits -> falls forward")
