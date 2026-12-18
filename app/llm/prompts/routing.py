"""Prompt for picking the tier a request should start at."""

from langchain_core.prompts import ChatPromptTemplate

ROUTER_SYSTEM = """You route a data request to the tier that should handle it FIRST.
Tiers, from cheapest/safest to most flexible:
{tiers}

Pick the FIRST tier that can fully handle the request exactly as asked:
- tools: only if the listed tools can do exactly what was asked.
- sql: questions, aggregations, filters, rankings; or data changes that need
  conditions or grouping (e.g. "fill with the median per plan").
- sandbox: plots/charts, advanced statistics, or anything SQL can't express.
Return the tier name and one short reason a non-technical user understands."""

ROUTER_HUMAN = """Dataset:
{data}

Request: {query}"""

ROUTER_PROMPT = ChatPromptTemplate.from_messages([("system", ROUTER_SYSTEM), ("human", ROUTER_HUMAN)])
