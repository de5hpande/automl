"""ExecutorChain: route to a starting tier, then fall forward (Chain of Responsibility)."""

from app.core.exceptions import CannotHandleError, ExecutorError
from app.events.emitter import EventEmitter
from app.executors.base import BaseExecutor
from app.executors.models import ExecutionRequest, ExecutionResult
from app.executors.tier_router import SequentialRouter, TierRouter


class ExecutorChain:
    """Runs a request starting at the routed tier, falling forward on CannotHandleError.

    Args:
        executors: Tiers in escalation order (cheapest/safest first),
                   e.g. [ToolExecutor, SqlExecutor, SandboxExecutor].
        router:    Picks the starting tier. Defaults to SequentialRouter
                   (always start at the first tier).
    """

    def __init__(self, executors: list[BaseExecutor], router: TierRouter | None = None) -> None:
        if not executors:
            raise ValueError("ExecutorChain needs at least one executor")
        self._executors = executors
        self._router = router or SequentialRouter()

    @property
    def tiers(self) -> list[str]:
        """Tier names in escalation order."""
        return [e.tier for e in self._executors]

    def run(
        self,
        request: ExecutionRequest,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        """Route, run, and fall forward until a tier handles the request.

        Raises:
            ExecutorError: if every tier from the starting one onward said
                CannotHandleError. Other errors propagate unchanged
                (a real failure stops the chain).
        """
        start = self._route(request, emitter, parent_id)
        candidates = self._executors[start:]
        reasons: dict[str, str] = {}

        for index, executor in enumerate(candidates):
            try:
                return executor.execute(request, emitter, parent_id)
            except CannotHandleError as exc:
                reasons[executor.tier] = exc.message
                if index + 1 < len(candidates):
                    emitter.fallback(executor.tier, candidates[index + 1].tier, exc.message, parent_id=parent_id)

        raise ExecutorError("No tier could handle the request", details={"reasons": reasons})

    def _route(self, request: ExecutionRequest, emitter: EventEmitter, parent_id: str | None) -> int:
        """Ask the router for a starting tier; return its index in the chain.

        If the router names a tier this chain doesn't have (e.g. "sql"
        before the SQL tier exists), start at the first tier instead.
        """
        decision = self._router.route(request.query, self.tiers, request.data_summary())

        if decision.tier in self.tiers:
            tier, reason = decision.tier, decision.reason
        else:
            tier = self.tiers[0]
            reason = f"{decision.reason} ('{decision.tier}' not available, starting at '{tier}')"

        emitter.routing(tier, reason, parent_id=parent_id)
        return self.tiers.index(tier)


# ----------------------------------------------------------------------
# Manual check:  python app/executors/chain.py
# Uses fake tiers, so routing + fallback are tested on their own.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.events.sinks import PrintSink
    from app.executors.tier_router import KeywordTierRouter

    class FakeExecutor(BaseExecutor):
        """Fake tier that handles a request only if `can_handle` is True."""

        def __init__(self, tier: str, can_handle: bool) -> None:
            self.tier = tier
            self._can_handle = can_handle

        def execute(self, request, emitter, parent_id=None):
            if not self._can_handle:
                raise CannotHandleError(f"{self.tier} can't do this")
            return ExecutionResult(tier=self.tier, summary=f"{self.tier} handled: {request.query}")

    emitter = EventEmitter(PrintSink())

    def ask(chain: ExecutorChain, query: str) -> None:
        print(f"\n>>> {query}")
        try:
            print("Result:", chain.run(ExecutionRequest(query=query, df=pd.DataFrame()), emitter).summary)
        except ExecutorError as err:
            print("Error :", err, err.details)

    print("=== 1. Router skips straight to sql ===")
    ask(
        ExecutorChain(
            [FakeExecutor("tools", True), FakeExecutor("sql", True), FakeExecutor("sandbox", True)],
            KeywordTierRouter(),
        ),
        "average sales per region",
    )

    print("\n=== 2. Router picks sql, sql fails -> falls forward to sandbox ===")
    ask(
        ExecutorChain(
            [FakeExecutor("tools", True), FakeExecutor("sql", False), FakeExecutor("sandbox", True)],
            KeywordTierRouter(),
        ),
        "average sales per region",
    )

    print("\n=== 3. Nothing can handle it ===")
    ask(
        ExecutorChain([FakeExecutor("tools", False), FakeExecutor("sql", False)]),
        "remove duplicates",
    )
