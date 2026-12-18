"""FastAPI app: wiring, startup/shutdown, and error -> HTTP status mapping.

Run the server:  python app/api/main.py
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import health, sessions
from app.core.config import get_settings
from app.core.exceptions import AppError, ConfigError, DatasetError, SessionConflictError, SessionNotFoundError
from app.core.logger import setup_logging
from app.graph.runner import SessionRunner

# Most specific first.
_STATUS_CODES: list[tuple[type[AppError], int]] = [
    (SessionNotFoundError, 404),
    (SessionConflictError, 409),
    (DatasetError, 400),
    (ConfigError, 500),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the graph once at startup (unless a test injected a runner); close the DB pool at shutdown."""
    pool = None
    if app.state.runner is None:
        from app.graph.builder import build_session_graph
        from app.graph.deps import create_default_deps
        from app.infrastructure.checkpoint.factory import create_checkpointer
        from app.infrastructure.database.postgres import create_pool

        settings = get_settings()
        setup_logging(settings.log_level)
        pool = create_pool(settings) if settings.checkpointer == "postgres" else None
        checkpointer = create_checkpointer(settings, pool)
        deps = create_default_deps(settings)
        app.state.runner = SessionRunner(build_session_graph(deps, checkpointer), deps.store, checkpointer)
    yield
    if pool is not None:
        pool.close()


def create_app(runner: SessionRunner | None = None) -> FastAPI:
    """Args:
        runner: Inject a ready runner (tests). None = build the real one at startup.
    """
    app = FastAPI(title="AutoML AI backend", version="0.1.0", lifespan=lifespan)
    app.state.runner = runner
    app.include_router(health.router)
    app.include_router(sessions.router)
    app.add_exception_handler(AppError, _app_error_handler)
    return app


async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    status_code = next((code for cls, code in _STATUS_CODES if isinstance(exc, cls)), 500)
    return JSONResponse(status_code=status_code, content=exc.to_dict())


app = create_app()  # for `uvicorn app.api.main:app`


# ----------------------------------------------------------------------
# Run the real server:  python app/api/main.py   (docs at http://127.0.0.1:8000/docs)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("app.api.main:app", host=s.api_host, port=s.api_port)
