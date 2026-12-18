"""SqlGuard: accept only a single read-only SELECT statement.

Uses DuckDB's own parser, so the check matches exactly what DuckDB would run.
(The DuckDB session also blocks file/network access as a second layer.)
"""

import duckdb

from app.core.exceptions import ExecutorError


class UnsafeSqlError(ExecutorError):
    """Generated SQL was empty, unparsable, multi-statement or not a SELECT."""

    code = "unsafe_sql"


class SqlGuard:
    """Validates generated SQL before it runs."""

    def validate(self, sql: str) -> str:
        """Return the cleaned SQL, or raise UnsafeSqlError."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise UnsafeSqlError("SQL is empty")

        try:
            statements = duckdb.extract_statements(cleaned)
        except duckdb.Error as exc:
            raise UnsafeSqlError(f"SQL could not be parsed: {exc}") from exc

        if len(statements) != 1:
            raise UnsafeSqlError(f"Expected 1 statement, got {len(statements)}")
        if statements[0].type != duckdb.StatementType.SELECT:
            raise UnsafeSqlError(f"Only SELECT is allowed, got {statements[0].type.name}")
        return cleaned


# ----------------------------------------------------------------------
# Manual check:  python app/executors/sql_guard.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    guard = SqlGuard()
    for sql in (
        "SELECT plan, COUNT(*) FROM data GROUP BY plan;",
        "DROP TABLE data",
        "SELECT 1; DELETE FROM data",
        "SELEC broken",
        "",
    ):
        try:
            print(f"OK       {guard.validate(sql)!r}")
        except UnsafeSqlError as err:
            print(f"REJECTED {sql!r:<50} -> {err.message}")
