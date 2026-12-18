"""PostgreSQL connection pool (psycopg 3).

One pool per process, shared by the LangGraph checkpointer (chat history
+ graph state) and any future persistent data.
"""

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigError


def create_pool(settings: Settings | None = None, min_size: int = 1, max_size: int = 10) -> ConnectionPool:
    """Open a connection pool and wait until it can connect.

    Raises:
        ConfigError: URL missing, or the database can't be reached.
    """
    s = settings or get_settings()
    if s.database_url is None:
        raise ConfigError("AI_DATABASE_URL is not set. Add it to .env.")

    pool = ConnectionPool(
        conninfo=s.database_url.get_secret_value(),
        min_size=min_size,
        max_size=max_size,
        # Settings required by LangGraph's PostgresSaver.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    try:
        pool.wait(timeout=10)
    except PoolTimeout as exc:
        pool.close()
        raise ConfigError("Could not connect to PostgreSQL. Check AI_DATABASE_URL and that the server is running.") from exc
    return pool


# ----------------------------------------------------------------------
# Manual check:  python app/infrastructure/database/postgres.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    pool = create_pool()
    with pool.connection() as conn:
        row = conn.execute("SELECT version() AS version, current_database() AS db").fetchone()
        print("Connected to:", row["db"])
        print("Server      :", row["version"].split(",")[0])
    pool.close()
