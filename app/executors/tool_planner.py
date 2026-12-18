"""Tool planners: decide WHICH tools to run (and with what arguments).

Strategy pattern - ToolExecutor works with any planner:
    KeywordToolPlanner - simple keyword rules, no LLM (now, for testing)
    LLMToolPlanner     - LLM picks tools via bind_tools (later step)
"""

import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from app.tools.base import BaseDataTool


class ToolCall(BaseModel):
    """One planned tool run."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolPlanner(ABC):
    """Turns a user request into an ordered list of tool calls."""

    @abstractmethod
    def plan(self, query: str, tools: list[BaseDataTool]) -> list[ToolCall]:
        """Return the tools to run, in order. Empty list = no tool fits."""


class KeywordToolPlanner(ToolPlanner):
    """Matches keywords in the request to tool names.

    Temporary stand-in for the LLM planner, so the tool tier can be
    tested without an API key. Rules are checked in order.
    """

    # (regex, tool name) - order here = order tools run
    RULES: list[tuple[str, str]] = [
        (r"duplicat", "drop_duplicates"),
        (r"missing|blank|null|empty|fill", "fill_missing"),
    ]

    def plan(self, query: str, tools: list[BaseDataTool]) -> list[ToolCall]:
        available = {t.name for t in tools}
        text = query.lower()
        return [
            ToolCall(name=tool_name)
            for pattern, tool_name in self.RULES
            if tool_name in available and re.search(pattern, text)
        ]


# ----------------------------------------------------------------------
# Manual check:  python app/executors/tool_planner.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.tools.registry import tool_registry

    tool_registry.discover()
    planner = KeywordToolPlanner()

    for query in (
        "remove duplicates and fill missing values",
        "fill the blanks",
        "average sales per region",
    ):
        calls = planner.plan(query, tool_registry.list_tools())
        print(f"{query!r:<45} -> {[c.name for c in calls] or 'no tool fits'}")
