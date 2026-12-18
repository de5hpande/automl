"""LLMFactory: builds LangChain chat models from settings (Factory pattern).

    llm = LLMFactory().create()
    llm.invoke("Hello")

Uses LangChain's `init_chat_model`, so any provider LangChain supports
(openai, anthropic, google_genai, ollama, ...) works by changing
AI_LLM_PROVIDER / AI_LLM_MODEL. The matching langchain-<provider>
package must be installed.
"""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigError


class LLMFactory:
    """Creates chat models with the app's configured provider, model and key.

    Args:
        settings: App settings (defaults to the shared instance).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def create(self, model: str | None = None, temperature: float | None = None, **kwargs: Any) -> BaseChatModel:
        """Build a chat model.

        Args:
            model:       Override the configured model (e.g. a bigger one for hard tasks).
            temperature: Override the configured temperature.
            **kwargs:    Passed through to the provider's chat model class.

        Raises:
            ConfigError: if the model name or API key is missing.
        """
        s = self._settings
        model_name = model or s.llm_model
        if not model_name:
            raise ConfigError("No LLM model configured. Set AI_LLM_MODEL in .env.")

        return init_chat_model(
            model_name,
            model_provider=s.llm_provider,
            temperature=s.llm_temperature if temperature is None else temperature,
            **self._provider_credentials(),
            **kwargs,
        )

    def _provider_credentials(self) -> dict[str, Any]:
        """API key arguments for the configured provider."""
        s = self._settings
        if s.llm_provider == "openai":
            if s.openai_api_key is None:
                raise ConfigError("OPENAI_API_KEY is not set. Add it to .env.")
            return {"api_key": s.openai_api_key.get_secret_value()}
        # Other providers read their own standard env vars (e.g. ANTHROPIC_API_KEY).
        return {}


# ----------------------------------------------------------------------
# Manual check:  python app/llm/factory.py
#   1. Without a key: explains what to set.
#   2. With a key, no model: lists GPT models your key can use.
#   3. With key + model: sends one tiny prompt.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    settings = get_settings()
    print(f"Provider: {settings.llm_provider} | Model: {settings.llm_model or '(not set)'}")

    if settings.llm_provider == "openai" and settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        raise SystemExit(0)

    if not settings.llm_model:
        from openai import OpenAI  # installed with langchain-openai

        client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        names = sorted(m.id for m in client.models.list() if m.id.startswith("gpt"))
        print("Models available to your key (pick one for AI_LLM_MODEL):")
        for name in names:
            print("  ", name)
        raise SystemExit(0)

    llm = LLMFactory().create()
    reply = llm.invoke("Reply with exactly: OK")
    print("LLM reply:", reply.content)
