"""Tier 1: run registered tools chosen by a ToolPlanner."""

from typing import Any

from app.core.exceptions import CannotHandleError, ToolError
from app.events.emitter import EventEmitter
from app.executors.base import BaseExecutor
from app.executors.models import ExecutionRequest, ExecutionResult
from app.executors.tool_planner import ToolPlanner
from app.tools.registry import ToolRegistry


class ToolExecutor(BaseExecutor):
    """Runs one or more registered tools, in order, on the dataset.

    Falls back (CannotHandleError) when:
        - the planner finds no suitable tool, or
        - a chosen tool fails (bad arguments, wrong column type, ...),
          so a more flexible tier can try instead.

    Args:
        registry: Where tools are looked up.
        planner:  Decides which tools to run.
    """

    tier = "tools"

    def __init__(self, registry: ToolRegistry, planner: ToolPlanner) -> None:
        self._registry = registry
        self._planner = planner

    def execute(
        self,
        request: ExecutionRequest,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        calls = self._planner.plan(request.query, self._registry.list_tools(), request.data_summary())
        if not calls:
            raise CannotHandleError("No registered tool fits this request")

        df = request.df
        steps: list[dict[str, Any]] = []

        for call in calls:
            tool = self._registry.get(call.name)
            with emitter.step(f"Tool: {tool.name}", parent_id=parent_id, tool=tool.name, args=call.args) as step:
                try:
                    result = tool.execute(df, call.args)
                except ToolError as exc:
                    # Let the next tier try. (The step is marked failed in the UI.)
                    raise CannotHandleError(f"Tool '{tool.name}' failed: {exc.message}") from exc
                step.set_result(summary=result.summary)

            if result.changed_data:
                df = result.df  # next tool works on the updated data
            steps.append({"tool": tool.name, "summary": result.summary, **result.details})

        changed = df is not request.df
        return ExecutionResult(
            tier=self.tier,
            summary="; ".join(s["summary"] for s in steps),
            df=df if changed else None,
            details={"steps": steps},
        )


# ----------------------------------------------------------------------
# Manual check:  python app/executors/tool_executor.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.events.sinks import PrintSink
    from app.executors.chain import ExecutorChain
    from app.executors.tier_router import KeywordTierRouter
    from app.executors.tool_planner import KeywordToolPlanner
    from app.tools.registry import tool_registry

    tool_registry.discover()
    emitter = EventEmitter(PrintSink())
    executor = ToolExecutor(tool_registry, KeywordToolPlanner())

    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3],
            "plan": ["basic", "pro", "pro", None],
            "months": [12, None, None, 5],
        }
    )

    print("=== 1. Tools can handle it ===")
    request = ExecutionRequest(query="remove duplicates and fill missing values", df=data)
    result = executor.execute(request, emitter)
    print("Summary:", result.summary)
    print(result.df, "\n")

    print("=== 2. No tool fits -> CannotHandleError ===")
    try:
        executor.execute(ExecutionRequest(query="average months per plan", df=data), emitter)
    except CannotHandleError as err:
        print("Fallback signal:", err)

    print("\n=== 3. Inside a chain with a router (only Tier 1 exists so far) ===")
    chain = ExecutorChain([executor], KeywordTierRouter())
    print("Tiers:", chain.tiers)
    print("Result:", chain.run(request, emitter).summary)
