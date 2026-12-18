"""Tier routers: decide which tier a request should START at.

Strategy pattern - ExecutorChain works with any router:
    SequentialRouter  - always start at the first tier (safe default)
    KeywordTierRouter - simple keyword rules, no LLM (testing stand-in)
    LLMTierRouter     - LLM decides with structured output (production)

Fallback is NOT the router's job: whatever tier it picks, the chain
still falls forward to the next tiers if that one can't handle it.
"""

import re
from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.exceptions import ExecutorError
from app.llm.factory import LLMFactory
from app.llm.prompts.routing import ROUTER_PROMPT
from app.tools.base import BaseDataTool


class RouteDecision(BaseModel):
    """Router output. Also the structured-output schema the LLM router uses."""

    tier: str = Field(description="Tier to start at: 'tools', 'sql' or 'sandbox'.")
    reason: str = Field(description="One short sentence explaining the choice (shown in the UI).")


class TierRouter(ABC):
    """Picks the starting tier for a request."""

    @abstractmethod
    def route(self, query: str, tiers: list[str], data_summary: str = "") -> RouteDecision:
        """Return the tier to start at. `tiers` = tiers available, in order."""


class SequentialRouter(TierRouter):
    """Always starts at the first tier (plain tools -> sql -> sandbox order)."""

    def route(self, query: str, tiers: list[str], data_summary: str = "") -> RouteDecision:
        return RouteDecision(tier=tiers[0], reason="Default order: start with the first tier")


class KeywordTierRouter(TierRouter):
    """Keyword rules that imitate what the LLM router decides.

    Testing stand-in so routing works without an API key.
    Rules are checked in order; first match wins.
    """

    # (regex, tier, reason)
    RULES: list[tuple[str, str, str]] = [
        (r"plot|chart|graph|heatmap|visuali[sz]e|custom", "sandbox", "Open-ended analysis or custom visual"),
        (r"\b(average|avg|sum|total|count|group|per|top|where|filter)\b", "sql", "Needs aggregation or filtering"),
    ]

    def route(self, query: str, tiers: list[str], data_summary: str = "") -> RouteDecision:
        text = query.lower()
        for pattern, tier, reason in self.RULES:
            if re.search(pattern, text):
                return RouteDecision(tier=tier, reason=reason)
        return RouteDecision(tier=tiers[0], reason="Standard data operation")


class LLMTierRouter(TierRouter):
    """LLM picks the starting tier (structured output -> RouteDecision).

    Args:
        llm:   Chat model. Defaults to the app's configured model.
        tools: Registered tools, listed in the prompt so the LLM knows
               what the tools tier can really do.
    """

    TIER_DESCRIPTIONS = {
        "tools": "Ready-made data operations",
        "sql": (
            "One SQL SELECT over the table: answers questions (aggregations, filters, rankings) "
            "and can rewrite the table (fill/replace/derive columns, including per-group logic)"
        ),
        "sandbox": "Python code (pandas, plotting) in an isolated sandbox: charts, advanced statistics, anything else",
    }

    def __init__(self, llm: BaseChatModel | None = None, tools: list[BaseDataTool] | None = None) -> None:
        model = llm or LLMFactory().create()
        self._chain = ROUTER_PROMPT | model.with_structured_output(RouteDecision)
        self._tools = tools or []

    def route(self, query: str, tiers: list[str], data_summary: str = "") -> RouteDecision:
        try:
            return self._chain.invoke(
                {"tiers": self._describe(tiers), "data": data_summary or "(not provided)", "query": query}
            )
        except Exception as exc:  # provider/network errors -> one clean app error
            raise ExecutorError(f"Routing failed: {exc}") from exc

    def _describe(self, tiers: list[str]) -> str:
        """Tier list for the prompt; the tools tier lists each tool."""
        lines = []
        for tier in tiers:
            lines.append(f"- {tier}: {self.TIER_DESCRIPTIONS.get(tier, tier)}")
            if tier == "tools":
                lines.extend(f"    * {t.name}: {t.description}" for t in self._tools)
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Manual check:  python app/executors/tier_router.py
#   The LLM section runs only when OPENAI_API_KEY is set.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    tiers = ["tools", "sql", "sandbox"]

    for router in (SequentialRouter(), KeywordTierRouter()):
        print(f"=== {type(router).__name__} ===")
        for query in (
            "remove duplicates and fill blanks",
            "average sales per region",
            "plot a correlation heatmap",
        ):
            decision = router.route(query, tiers)
            print(f"  {query!r:<38} -> {decision.tier:<8} ({decision.reason})")

    from app.core.config import get_settings

    if get_settings().openai_api_key is None:
        print("\n(LLMTierRouter skipped: OPENAI_API_KEY not set)")
        raise SystemExit(0)

    from app.tools.registry import tool_registry

    tool_registry.discover()
    summary = '- "customer_id" (int64)\n- "plan" (object)\n- "months" (float64, 2 missing)'
    llm_router = LLMTierRouter(tools=tool_registry.list_tools())
    print("=== LLMTierRouter ===")
    for query in (
        "remove duplicates and fill blanks",
        "average sales per region",
        "plot a correlation heatmap",
        "fill missing months with the median months of the same plan",
    ):
        decision = llm_router.route(query, tiers, summary)
        print(f"  {query!r:<62} -> {decision.tier:<8} ({decision.reason})")
