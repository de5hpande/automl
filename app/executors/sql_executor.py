"""Tier 2: natural language -> SQL, run on a temporary DuckDB copy of the data."""

import json
from typing import Any

import duckdb
import pandas as pd

from app.core.exceptions import CannotHandleError
from app.events.emitter import EventEmitter
from app.executors.base import BaseExecutor
from app.executors.models import ExecutionRequest, ExecutionResult
from app.executors.sql_generator import SqlDraft, SqlGenerator
from app.executors.sql_guard import SqlGuard, UnsafeSqlError
from app.infrastructure.database.duckdb_session import DuckDBSession


class SqlExecutor(BaseExecutor):
    """Answers or transforms the data with one generated SELECT query.

    Falls back (CannotHandleError) when:
        - the generator says SQL can't do it, or
        - the SQL is unsafe or keeps failing after `max_attempts`.

    Args:
        generator:    Writes the SQL (LLMSqlGenerator in production).
        guard:        Validates SQL before it runs.
        max_rows:     Row cap for "answer" queries.
        max_attempts: Tries per request (2 = one repair attempt with the error fed back).
        preview_rows: Rows sent to the UI in the table preview.
    """

    tier = "sql"

    def __init__(
        self,
        generator: SqlGenerator,
        guard: SqlGuard | None = None,
        max_rows: int = 1000,
        max_attempts: int = 2,
        preview_rows: int = 20,
    ) -> None:
        self._generator = generator
        self._guard = guard or SqlGuard()
        self._max_rows = max_rows
        self._max_attempts = max_attempts
        self._preview_rows = preview_rows

    def execute(
        self,
        request: ExecutionRequest,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        with DuckDBSession(request.df) as db:
            schema = db.schema()
            error: str | None = None

            for attempt in range(1, self._max_attempts + 1):
                title = "Writing SQL" if attempt == 1 else "Fixing SQL"
                payload = {"previous_error": error} if error else {}
                with emitter.step(title, parent_id=parent_id, **payload) as step:
                    draft = self._generator.generate(request.query, schema, previous_error=error, notes=request.brief)
                    step.set_result(explanation=draft.explanation)

                if not draft.can_answer:
                    raise CannotHandleError(f"SQL can't do this: {draft.explanation}")

                try:
                    sql = self._guard.validate(draft.sql)
                    emitter.sql_query(sql, parent_id=parent_id)
                    limit = None if draft.kind == "transform" else self._max_rows
                    result = db.query(sql, limit=limit)
                except (UnsafeSqlError, duckdb.Error) as exc:
                    error = str(exc)  # fed back to the generator on the next attempt
                    continue

                return self._build_result(draft, sql, result, emitter, parent_id)

        raise CannotHandleError(f"SQL failed after {self._max_attempts} attempt(s): {error}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_result(
        self,
        draft: SqlDraft,
        sql: str,
        result: pd.DataFrame,
        emitter: EventEmitter,
        parent_id: str | None,
    ) -> ExecutionResult:
        """Turn the query result into an ExecutionResult + a table preview event."""
        truncated = draft.kind == "answer" and len(result) > self._max_rows
        if truncated:
            result = result.head(self._max_rows)

        columns, rows = _preview(result, self._preview_rows)
        emitter.table(columns, rows, title=draft.explanation)

        details: dict[str, Any] = {
            "sql": sql,
            "kind": draft.kind,
            "explanation": draft.explanation,
            "row_count": len(result),
            "truncated": truncated,
            "columns": columns,
            "preview": rows,
        }

        if draft.kind == "transform":
            return ExecutionResult(
                tier=self.tier,
                summary=f"Updated dataset with SQL: {len(result)} rows x {len(result.columns)} columns",
                df=result,
                details=details,
            )
        return ExecutionResult(
            tier=self.tier,
            summary=f"Query returned {len(result)} row(s)" + (" (truncated)" if truncated else ""),
            details=details,
        )


def _preview(df: pd.DataFrame, n: int) -> tuple[list[str], list[list[Any]]]:
    """First `n` rows as JSON-safe columns + rows (dates -> ISO strings, NaN -> None)."""
    split = json.loads(df.head(n).to_json(orient="split", date_format="iso", index=False))
    return split["columns"], split["data"]


# ----------------------------------------------------------------------
# Manual check:  python app/executors/sql_executor.py
#   Part 1 runs offline with a fake generator (guard + retry + fallback).
#   Part 2 uses the real LLM inside the full chain (needs OPENAI_API_KEY).
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.core.config import get_settings
    from app.events.sinks import PrintSink

    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "plan": ["basic", "pro", "pro", "basic", "pro"],
            "months": [12, 30, None, None, 6],
        }
    )
    emitter = EventEmitter(PrintSink())

    class FakeGenerator(SqlGenerator):
        """Returns pre-written drafts in order (no LLM)."""

        def __init__(self, drafts: list[SqlDraft]) -> None:
            self._drafts = iter(drafts)

        def generate(self, query, schema, previous_error=None, notes=""):
            if previous_error:
                print(f"    (generator received error: {previous_error[:60]}...)")
            return next(self._drafts)

    def run(executor: SqlExecutor, query: str) -> None:
        print(f"\n>>> {query}")
        try:
            result = executor.execute(ExecutionRequest(query=query, df=data), emitter)
            print("Result:", result.summary)
            if result.changed_data:
                print(result.df)
        except CannotHandleError as err:
            print("Fallback signal:", err)

    print("=== Part 1: offline (fake generator) ===")
    run(
        SqlExecutor(FakeGenerator([SqlDraft(can_answer=True, sql='SELECT "plan", COUNT(*) AS n FROM data GROUP BY 1', explanation="Customers per plan")])),
        "customers per plan",
    )
    run(
        SqlExecutor(
            FakeGenerator(
                [
                    SqlDraft(can_answer=True, sql="DROP TABLE data", explanation="bad"),
                    SqlDraft(can_answer=True, sql="SELECT COUNT(*) AS total FROM data", explanation="Row count"),
                ]
            )
        ),
        "how many rows (first try unsafe -> repaired)",
    )
    run(
        SqlExecutor(FakeGenerator([SqlDraft(can_answer=False, explanation="Charts need code, not SQL")])),
        "plot months",
    )

    print("\n=== Part 2: real LLM in the full chain ===")
    if get_settings().openai_api_key is None:
        print("Skipped: OPENAI_API_KEY not set.")
        raise SystemExit(0)

    from app.executors.chain import ExecutorChain
    from app.executors.sql_generator import LLMSqlGenerator
    from app.executors.tier_router import LLMTierRouter
    from app.executors.tool_executor import ToolExecutor
    from app.executors.tool_planner import LLMToolPlanner
    from app.tools.registry import tool_registry

    tool_registry.discover()
    chain = ExecutorChain(
        [ToolExecutor(tool_registry, LLMToolPlanner()), SqlExecutor(LLMSqlGenerator())],
        LLMTierRouter(tools=tool_registry.list_tools()),
    )
    for query in (
        "average months per plan",
        "fill missing months with the median months of the same plan",
    ):
        print(f"\n>>> {query}")
        result = chain.run(ExecutionRequest(query=query, df=data), emitter)
        print("Result:", result.tier, "|", result.summary)
        if result.changed_data:
            print(result.df)
