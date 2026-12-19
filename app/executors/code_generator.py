"""Code generators: turn a request into a Python script (CodeDraft).

Strategy pattern - SandboxExecutor works with any generator:
    LLMCodeGenerator - LangChain prompt + structured output (production)
    (tests can pass a fake generator returning fixed drafts)
"""

from abc import ABC, abstractmethod
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.exceptions import ExecutorError
from app.llm.factory import LLMFactory
from app.llm.prompts.sandbox import SANDBOX_PROMPT


class CodeDraft(BaseModel):
    """Proposed script (also the LLM's structured-output schema)."""

    can_answer: bool = Field(description="False if it can't be done with this data and libraries.")
    kind: Literal["answer", "chart", "transform"] = Field(
        default="answer",
        description="'answer' prints a result; 'chart' saves PNG(s); 'transform' saves OUTPUT_DIR/result.csv.",
    )
    code: str = Field(default="", description="Complete Python script (empty if can_answer is false).")
    explanation: str = Field(description="One short sentence for the user.")
    packages: list[str] = Field(
        default_factory=list,
        description="Extra pip packages the script imports beyond pandas/numpy/matplotlib (only from the allowed list).",
    )


class CodeGenerator(ABC):
    """Writes code for a request."""

    @abstractmethod
    def generate(
        self, query: str, data_summary: str, sample_rows: str, previous_error: str | None = None
    ) -> CodeDraft:
        """Return a draft. `previous_error` is set when retrying failed code."""


class LLMCodeGenerator(CodeGenerator):
    """Uses an LLM with structured output (prompt | llm.with_structured_output).

    Args:
        llm: Chat model. Defaults to the app's configured model.
    """

    def __init__(self, llm: BaseChatModel | None = None, allowed_packages: list[str] | None = None) -> None:
        model = llm or LLMFactory().create()
        self._allowed = allowed_packages if allowed_packages is not None else get_settings().sandbox_allowed_packages
        self._chain = SANDBOX_PROMPT | model.with_structured_output(CodeDraft)

    def generate(
        self, query: str, data_summary: str, sample_rows: str, previous_error: str | None = None
    ) -> CodeDraft:
        retry_note = f"\nYour previous script failed with this error, fix it:\n{previous_error}" if previous_error else ""
        try:
            return self._chain.invoke(
                {
                    "data": data_summary,
                    "sample": sample_rows,
                    "query": query,
                    "previous_error": retry_note,
                    "allowed_packages": ", ".join(self._allowed) or "none",
                }
            )
        except Exception as exc:
            raise ExecutorError(f"Code generation failed: {exc}") from exc


# ----------------------------------------------------------------------
# Manual check:  python app/executors/code_generator.py   (needs OPENAI_API_KEY)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.executors.models import ExecutionRequest

    data = pd.DataFrame({"plan": ["basic", "pro", "pro", "basic"], "months": [12, 30, 5, None]})
    request = ExecutionRequest(query="", df=data)
    generator = LLMCodeGenerator()

    for query in ("plot a histogram of months", "correlation between plan and months", "add a column months_squared"):
        draft = generator.generate(query, request.data_summary(), data.head(3).to_string(index=False))
        print(f"\n>>> {query}\ncan_answer={draft.can_answer} kind={draft.kind}\nwhy: {draft.explanation}")
        print(draft.code)
