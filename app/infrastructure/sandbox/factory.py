"""Builds the configured SandboxBackend (AI_SANDBOX_BACKEND)."""

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigError
from app.infrastructure.sandbox.base import SandboxBackend


def create_sandbox_backend(settings: Settings | None = None) -> SandboxBackend:
    """Return the backend named in settings. Add new backends here."""
    s = settings or get_settings()
    match s.sandbox_backend:
        case "instabox":
            from app.infrastructure.sandbox.instabox_backend import InstaBoxBackend

            return InstaBoxBackend(s)
        case other:
            raise ConfigError(f"Unknown sandbox backend '{other}'. Supported: instabox")
