"""DuckDBSession: a temporary, locked-down, in-memory database for one request.

    with DuckDBSession(df) as db:
        print(db.schema().to_prompt())
        result = db.query("SELECT plan, AVG(months) FROM data GROUP BY plan")

Safety: after the DataFrame is loaded, external access (files, network,
extensions) is disabled and the configuration is locked, so generated SQL
can only see the table "data".
"""

from typing import Any

import duckdb
import pandas as pd
from pydantic import BaseModel


class ColumnInfo(BaseModel):
    """One column as DuckDB sees it."""

    name: str
    type: str


class TableSchema(BaseModel):
    """Table description given to the LLM so it can write correct SQL."""

    table: str
    row_count: int
    columns: list[ColumnInfo]
    sample_rows: list[dict[str, Any]]

    def to_prompt(self) -> str:
        """Readable text version for the prompt."""
        cols = "\n".join(f'  - "{c.name}" ({c.type})' for c in self.columns)
        samples = "\n".join(f"  {row}" for row in self.sample_rows)
        return f"Table: {self.table} ({self.row_count} rows)\nColumns:\n{cols}\nSample rows:\n{samples}"


class DuckDBSession:
    """Context manager owning one in-memory DuckDB connection.

    Args:
        df:         Data to expose as a table.
        table_name: Name of that table in SQL (default "data").
    """

    def __init__(self, df: pd.DataFrame, table_name: str = "data") -> None:
        self._df = df
        self.table = table_name
        self._con: duckdb.DuckDBPyConnection | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def __enter__(self) -> "DuckDBSession":
        con = duckdb.connect(":memory:")
        # Copy the DataFrame into a real table, then cut off everything else.
        con.register("_source_df", self._df)
        con.execute(f'CREATE TABLE "{self.table}" AS SELECT * FROM _source_df')
        con.unregister("_source_df")
        con.execute("SET enable_external_access = false")  # no files / network / extensions
        con.execute("SET lock_configuration = true")       # SQL can't turn it back on
        self._con = con
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def schema(self, sample_size: int = 3) -> TableSchema:
        """Columns, types, row count and a few sample rows."""
        con = self._connection()
        columns = [ColumnInfo(name=r[0], type=r[1]) for r in con.execute(f'DESCRIBE "{self.table}"').fetchall()]
        row_count = con.execute(f'SELECT COUNT(*) FROM "{self.table}"').fetchone()[0]
        sample = con.execute(f'SELECT * FROM "{self.table}" LIMIT {sample_size}').df()
        return TableSchema(
            table=self.table,
            row_count=row_count,
            columns=columns,
            sample_rows=sample.astype(object).where(sample.notna(), None).to_dict(orient="records"),
        )

    def query(self, sql: str, limit: int | None = None) -> pd.DataFrame:
        """Run a query and return a DataFrame.

        Args:
            limit: If set, fetch at most `limit + 1` rows (one extra row lets
                   the caller detect that the result was truncated).
        """
        if limit is not None:
            sql = f"SELECT * FROM ({sql}) AS _q LIMIT {limit + 1}"
        return self._connection().execute(sql).df()

    def _connection(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            raise RuntimeError("DuckDBSession must be used inside a `with` block")
        return self._con


# ----------------------------------------------------------------------
# Manual check:  python app/infrastructure/database/duckdb_session.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "plan": ["basic", "pro", "pro", "basic"],
            "months": [12, 30, 5, None],
        }
    )

    with DuckDBSession(data) as db:
        print(db.schema().to_prompt(), "\n")
        print(db.query("SELECT plan, AVG(months) AS avg_months FROM data GROUP BY plan ORDER BY plan"), "\n")

        try:
            db.query("SELECT * FROM read_csv('C:/Windows/win.ini')")
        except duckdb.Error as err:
            print("File access blocked:", type(err).__name__)
