"""Base class for executor tiers."""

from abc import ABC, abstractmethod
from typing import ClassVar

from app.events.emitter import EventEmitter
from app.executors.models import ExecutionRequest, ExecutionResult


class BaseExecutor(ABC):
    """One tier of the fallback chain.

    Contract for `execute`:
        - handled          -> return an ExecutionResult
        - not my job       -> raise CannotHandleError (chain tries next tier)
        - real failure     -> raise any other AppError (chain stops)

    Subclasses set `tier`, a short name shown in the UI ("tools", "sql", ...).
    """

    tier: ClassVar[str]

    @abstractmethod
    def execute(
        self,
        request: ExecutionRequest,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        """Handle the request, emitting UI events under `parent_id`."""
