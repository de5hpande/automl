"""SQL generators: turn a request + table schema into a SqlDraft.

Strategy pattern - SqlExecutor works with any generator:
    LLMSqlGenerator - LangChain prompt + structured output (production)
    (tests can pass a fake generator that returns fixed drafts)
"""

from abc import ABC, abstractmethod
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.exceptions import ExecutorError
from app.infrastructure.database.duckdb_session import TableSchema
from app.llm.factory import LLMFactory
from app.llm.prompts.sql import SQL_PROMPT


class SqlDraft(BaseModel):
    """What the generator proposes (also the LLM's structured-output schema)."""

    can_answer: bool = Field(description="False if SQL on this table cannot do what was asked.")
    kind: Literal["answer", "transform"] = Field(
        default="answer",
        description="'answer' = question about the data; 'transform' = query returns the whole modified table.",
    )
    sql: str = Field(default="", description="One DuckDB SELECT statement (empty if can_answer is false).")
    explanation: str = Field(description="One short sentence for the user.")


class SqlGenerator(ABC):
    """Writes SQL for a request."""

    @abstractmethod
    def generate(
        self, query: str, schema: TableSchema, previous_error: str | None = None, notes: str = ""
    ) -> SqlDraft:
        """Return a draft. `previous_error` is set when retrying a failed query;
        `notes` is the data brief (facts about the columns), added after the schema."""


class LLMSqlGenerator(SqlGenerator):
    """Uses an LLM with structured output (prompt | llm.with_structured_output).

    Args:
        llm: Chat model to use. Defaults to the app's configured model.
    """

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        model = llm or LLMFactory().create()
        self._chain = SQL_PROMPT | model.with_structured_output(SqlDraft)

    def generate(
        self, query: str, schema: TableSchema, previous_error: str | None = None, notes: str = ""
    ) -> SqlDraft:
        retry_note = (
            f"\nYour previous query failed with this error, fix it:\n{previous_error}" if previous_error else ""
        )
        try:
            return self._chain.invoke(
                {
                    "schema": schema.to_prompt() + (f"\n\nData notes:\n{notes}" if notes else ""),
                    "query": query,
                    "previous_error": retry_note,
                }
            )
        except Exception as exc:  # network/auth/provider errors -> one clean app error
            raise ExecutorError(f"SQL generation failed: {exc}") from exc


# ----------------------------------------------------------------------
# Manual check:  python app/executors/sql_generator.py   (needs OPENAI_API_KEY)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.infrastructure.database.duckdb_session import DuckDBSession

    data = pd.DataFrame(
        {"customer_id": [1, 2, 3, 4], "plan": ["basic", "pro", "pro", "basic"], "months": [12, 30, 5, None]}
    )
    generator = LLMSqlGenerator()

    with DuckDBSession(data) as db:
        schema = db.schema()
        for query in (
            "average months per plan",
            "fill missing months with the median months of the same plan",
            "plot a histogram of months",
        ):
            draft = generator.generate(query, schema)
            print(f"\n>>> {query}")
            print(f"can_answer={draft.can_answer} kind={draft.kind}")
            print(f"sql: {draft.sql}")
            print(f"why: {draft.explanation}")
