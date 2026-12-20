"""Application settings.

All configuration is read from environment variables (or a `.env` file)
in ONE place, so no other module ever calls `os.getenv` directly.

Usage:
    from app.core.config import get_settings
    settings = get_settings()
    print(settings.data_dir)
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings.

    Every field can be overridden with an environment variable that has
    the `AI_` prefix, e.g. `AI_LOG_LEVEL=DEBUG`.
    """

    model_config = SettingsConfigDict(
        env_prefix="AI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # unknown keys in .env are ignored, not an error
        env_ignore_empty=True,  # `KEY=` (blank) in .env means "not set", not ""
    )

    # --- General -------------------------------------------------------
    app_name: str = "automl-ai-backend"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Storage -------------------------------------------------------
    data_dir: Path = Field(
        default=Path("./data"),
        description="Folder where uploaded datasets and their versions are kept.",
    )

    # --- LLM -----------------------------------------------------------
    llm_provider: str = Field(
        default="openai",
        description="LangChain provider name for init_chat_model (openai, anthropic, ...).",
    )
    llm_model: str | None = Field(
        default=None,
        description="Model name, e.g. from your provider's model list. Required to use the LLM.",
    )
    llm_temperature: float = Field(default=0.0, description="0 = deterministic answers (best for SQL/routing).")
    openai_api_key: SecretStr | None = Field(
        default=None,
        # Accept the standard OPENAI_API_KEY name as well as AI_OPENAI_API_KEY.
        validation_alias=AliasChoices("AI_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )

    # --- PostgreSQL (chat history + graph state) -----------------------
    checkpointer: Literal["postgres", "memory"] = Field(
        default="postgres", description="Where LangGraph saves state: postgres (persistent) or memory (tests)."
    )
    database_url: SecretStr | None = Field(
        default=None,
        description="postgresql://user:password@host:5432/dbname",
        validation_alias=AliasChoices("AI_DATABASE_URL", "DATABASE_URL"),
    )

    # --- Sandbox -------------------------------------------------------
    sandbox_backend: str = Field(default="instabox", description="Which SandboxBackend to use.")
    sandbox_machine_name: str = Field(default="automl-sandbox", description="Name of the reused sandbox VM.")
    sandbox_timeout_seconds: int = Field(default=120, description="Max run time per code execution.")
    sandbox_allowed_packages: list[str] = Field(
        default=["seaborn", "scipy", "scikit-learn", "statsmodels", "wordcloud"],
        description="Extra pip packages generated code may install for one run (removed after the run).",
    )
    instabox_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_INSTABOX_API_KEY", "INSTABOX_API_KEY"),
    )

    # --- API (called by the Node.js gateway) ---------------------------
    api_host: str = Field(default="127.0.0.1", description="Interface the API listens on.")
    api_port: int = Field(default=8000, description="Port the API listens on.")
    api_token: SecretStr | None = Field(
        default=None,
        description="Shared secret the gateway sends as X-Internal-Token. Empty = no check (local dev only).",
    )
    max_upload_mb: int = Field(default=100, description="Largest CSV accepted, in MB.")
    upload_url_host_suffix: str = Field(
        default=".amazonaws.com",
        description="upload-from-url only downloads from hosts ending with this (the S3 bucket).",
    )

    @property
    def is_dev(self) -> bool:
        """True when running locally in development mode."""
        return self.environment == "dev"

    def ensure_dirs(self) -> None:
        """Create the folders the app needs, if they don't exist yet."""
        self.data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the single shared Settings instance (created once, then cached)."""
    return Settings()


# ----------------------------------------------------------------------
# Manual check:  python app/core/config.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    settings = get_settings()
    settings.ensure_dirs()

    print("Settings loaded successfully:")
    for key, value in settings.model_dump().items():
        print(f"  {key:<12} = {value}")
    print(f"  is_dev       = {settings.is_dev}")
    print(f"  data_dir exists: {settings.data_dir.exists()}")
