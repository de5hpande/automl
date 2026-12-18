"""Prompt for choosing which tools to call (and their arguments)."""

from langchain_core.prompts import ChatPromptTemplate

TOOL_PLANNER_SYSTEM = """You choose data tools to fulfil the user's request.

- Call tools ONLY if they can do exactly what was asked.
- Use real column names from the dataset description.
- If several tools are needed, call them in the order they should run.
- If the tools can't do it exactly (e.g. grouping like "median per plan",
  conditions, questions, plots), call NO tools."""

TOOL_PLANNER_HUMAN = """Dataset:
{data}

Request: {query}"""

TOOL_PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", TOOL_PLANNER_SYSTEM), ("human", TOOL_PLANNER_HUMAN)]
)
