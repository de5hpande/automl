"""Tier routers: decide which tier a request should START at.

Strategy pattern - ExecutorChain works with any router:
    SequentialRouter  - always start at the first tier (safe default)
    KeywordTierRouter - simple keyword rules, no LLM (testing stand-in)
    LLMTierRouter     - LLM decides with structured output (later step)

Fallback is NOT the router's job: whatever tier it picks, the chain
still falls forward to the next tiers if that one can't handle it.
"""

import re
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Router output. Also the structured-output schema the LLM router will use."""

    tier: str = Field(description="Tier to start at: 'tools', 'sql' or 'sandbox'.")
    reason: str = Field(description="One short sentence explaining the choice (shown in the UI).")


class TierRouter(ABC):
    """Picks the starting tier for a request."""

    @abstractmethod
    def route(self, query: str, tiers: list[str]) -> RouteDecision:
        """Return the tier to start at. `tiers` = tiers available, in order."""


class SequentialRouter(TierRouter):
    """Always starts at the first tier (plain tools -> sql -> sandbox order)."""

    def route(self, query: str, tiers: list[str]) -> RouteDecision:
        return RouteDecision(tier=tiers[0], reason="Default order: start with the first tier")


class KeywordTierRouter(TierRouter):
    """Keyword rules that imitate what the LLM router will decide.

    Temporary stand-in so routing can be tested without an API key.
    Rules are checked in order; first match wins.
    """

    # (regex, tier, reason)
    RULES: list[tuple[str, str, str]] = [
        (r"plot|chart|graph|heatmap|visuali[sz]e|custom", "sandbox", "Open-ended analysis or custom visual"),
        (r"\b(average|avg|sum|total|count|group|per|top|where|filter)\b", "sql", "Needs aggregation or filtering"),
    ]

    def route(self, query: str, tiers: list[str]) -> RouteDecision:
        text = query.lower()
        for pattern, tier, reason in self.RULES:
            if re.search(pattern, text):
                return RouteDecision(tier=tier, reason=reason)
        return RouteDecision(tier=tiers[0], reason="Standard data operation")


# ----------------------------------------------------------------------
# Manual check:  python app/executors/tier_router.py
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
