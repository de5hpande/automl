"""Shared exception hierarchy.

Every error raised by our own code inherits from `AppError`, so the API
layer can catch one base class and turn it into a clean error event for
the UI.

    AppError
    ├── ConfigError
    ├── DatasetError
    ├── ToolError
    ├── ExecutorError
    │   └── CannotHandleError   (a tier can't handle a request -> try next tier)
    ├── SandboxError
    └── SessionError
        ├── SessionNotFoundError   (-> HTTP 404)
        └── SessionConflictError   (-> HTTP 409, e.g. chat while an approval is pending)
"""

from typing import Any


class AppError(Exception):
    """Base class for all application errors.

    Attributes:
        message: Human-readable explanation (safe to show in the UI).
        code:    Short machine-readable code, e.g. "dataset_not_found".
        details: Optional extra data for logs / debugging.
    """

    code: str = "app_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error (used when sending error events to the UI)."""
        return {"code": self.code, "message": self.message, "details": self.details}

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ConfigError(AppError):
    """Invalid or missing configuration."""

    code = "config_error"


class DatasetError(AppError):
    """Problem loading, parsing or saving a dataset."""

    code = "dataset_error"


class ToolError(AppError):
    """A Tier-1 tool failed while running."""

    code = "tool_error"


class ExecutorError(AppError):
    """An executor tier failed while running."""

    code = "executor_error"


class CannotHandleError(ExecutorError):
    """Raised by an executor tier that can't handle a request.

    This is NOT a failure of the whole request: the executor chain catches
    it and falls back to the next tier (tools -> SQL -> sandbox).
    """

    code = "cannot_handle"


class SandboxError(AppError):
    """Code execution inside the sandbox failed."""

    code = "sandbox_error"


class SessionError(AppError):
    """A request doesn't fit the session's current state."""

    code = "session_error"


class SessionNotFoundError(SessionError):
    """No conversation exists for this session id."""

    code = "session_not_found"


class SessionConflictError(SessionError):
    """Not allowed right now (e.g. chatting while an approval is pending)."""

    code = "session_conflict"


# ----------------------------------------------------------------------
# Manual check:  python app/core/exceptions.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    try:
        raise DatasetError("File customers.csv not found", details={"path": "data/customers.csv"})
    except AppError as err:  # one base class catches every app error
        print("Caught :", err)
        print("As dict:", err.to_dict())

    fallback = CannotHandleError("No tool can do this")
    print("CannotHandleError is an ExecutorError:", isinstance(fallback, ExecutorError))


class PreprocessingError(AppError):
    """Preparing data for a model failed."""

    code = "preprocessing_error"


class TrainingError(AppError):
    """Training or comparing models failed."""

    code = "training_error"
