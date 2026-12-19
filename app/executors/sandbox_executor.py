"""Tier 3: LLM-written Python code, run in an isolated sandbox."""

import base64
import io
import re

import pandas as pd

from app.core.config import get_settings
from app.core.exceptions import CannotHandleError
from app.events.emitter import EventEmitter
from app.executors.base import BaseExecutor
from app.executors.code_generator import CodeDraft, CodeGenerator
from app.executors.models import ExecutionRequest, ExecutionResult
from app.infrastructure.sandbox.base import SandboxBackend, SandboxCodeError


class SandboxExecutor(BaseExecutor):
    """Writes a script with the LLM and runs it in the sandbox.

    - answer / chart (read-only): run immediately.
    - transform (changes data): by default NOT run; returns needs_approval=True
      with the code. After the user approves, the graph calls `run_draft()`.

    Falls back / gives up (CannotHandleError) when the generator says it can't,
    or the code keeps failing after `max_attempts`. (Last tier: nothing after it.)

    Args:
        generator:           Writes the code (LLMCodeGenerator in production).
        backend:             Where code runs (InstaBoxBackend in production).
        timeout:             Seconds allowed per run.
        max_attempts:        2 = one repair attempt with the error fed back.
        auto_run_transforms: Run transform code without approval (tests/demos only).
        allowed_packages:    Extra pip packages code may install for one run
                             (default: settings.sandbox_allowed_packages).
    """

    tier = "sandbox"
    RESULT_FILE = "result.csv"

    def __init__(
        self,
        generator: CodeGenerator,
        backend: SandboxBackend,
        timeout: int = 120,
        max_attempts: int = 2,
        auto_run_transforms: bool = False,
        allowed_packages: list[str] | None = None,
    ) -> None:
        self._generator = generator
        self._backend = backend
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._auto_run_transforms = auto_run_transforms
        packages = allowed_packages if allowed_packages is not None else get_settings().sandbox_allowed_packages
        self._allowed = {_normalize(p) for p in packages}

    def execute(
        self,
        request: ExecutionRequest,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        sample = request.df.head(3).to_string(index=False)
        error: str | None = None

        for attempt in range(1, self._max_attempts + 1):
            title = "Writing code" if attempt == 1 else "Fixing code"
            payload = {"previous_error": error} if error else {}
            with emitter.step(title, parent_id=parent_id, **payload) as step:
                draft = self._generator.generate(request.query, request.data_summary(), sample, previous_error=error)
                step.set_result(kind=draft.kind, explanation=draft.explanation)

            if not draft.can_answer:
                raise CannotHandleError(f"Code can't do this: {draft.explanation}")

            blocked = [p for p in draft.packages if _normalize(p) not in self._allowed]
            if blocked:  # not run; the LLM gets the reason on the next attempt
                error = f"Package(s) not allowed: {', '.join(blocked)}. Use only: {', '.join(sorted(self._allowed))}"
                continue

            if draft.kind == "transform" and not self._auto_run_transforms:
                return self._pending_approval(draft)

            try:
                return self.run_draft(request, draft, emitter, parent_id)
            except SandboxCodeError as exc:
                error = exc.message  # fed back to the generator on the next attempt

        raise CannotHandleError(f"Code failed after {self._max_attempts} attempt(s): {error}")

    def run_draft(
        self,
        request: ExecutionRequest,
        draft: CodeDraft,
        emitter: EventEmitter,
        parent_id: str | None = None,
    ) -> ExecutionResult:
        """Run an (approved) draft and turn its outputs into an ExecutionResult.

        Raises:
            SandboxCodeError: the code failed or timed out.
        """
        emitter.code_run(draft.code, parent_id=parent_id)
        title = "Running code in sandbox"
        if draft.packages:
            title += f" (temporary install: {', '.join(draft.packages)})"
        with emitter.step(title, parent_id=parent_id) as step:
            result = self._backend.run(
                draft.code,
                {SandboxBackend.DATA_FILE: request.df.to_csv(index=False).encode()},
                timeout=self._timeout,
                packages=draft.packages,
            )
            step.set_result(exit_code=result.exit_code)
            if not result.ok:
                reason = "timed out" if result.timed_out else result.stderr.strip()[-1500:]
                raise SandboxCodeError(f"Code failed: {reason}")

        charts = self._emit_charts(result.files, draft, emitter)
        new_df = self._read_result(result.files) if draft.kind == "transform" else None

        stdout = result.stdout.strip()
        return ExecutionResult(
            tier=self.tier,
            summary=(stdout.splitlines()[0][:200] if stdout else draft.explanation),
            df=new_df,
            details={
                "kind": draft.kind,
                "code": draft.code,
                "explanation": draft.explanation,
                "stdout": stdout[-5000:],
                "charts": charts,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _pending_approval(self, draft: CodeDraft) -> ExecutionResult:
        """Transform proposal: code is returned for review, nothing has run."""
        return ExecutionResult(
            tier=self.tier,
            summary=f"Code ready for review: {draft.explanation}",
            needs_approval=True,
            details={"kind": draft.kind, "code": draft.code, "explanation": draft.explanation, "draft": draft.model_dump()},
        )

    def _emit_charts(self, files: dict[str, bytes], draft: CodeDraft, emitter: EventEmitter) -> list[dict]:
        """Send each PNG to the UI as a chart event; return them for the result details."""
        charts = []
        for name, data in sorted(files.items()):
            if name.lower().endswith(".png"):
                spec = {"type": "image", "format": "png", "filename": name, "data_base64": base64.b64encode(data).decode()}
                emitter.chart(spec, title=draft.explanation)
                charts.append(spec)
        return charts

    def _read_result(self, files: dict[str, bytes]) -> pd.DataFrame:
        """Load OUTPUT_DIR/result.csv written by a transform script."""
        if self.RESULT_FILE not in files:
            raise SandboxCodeError(f"Transform code did not write {self.RESULT_FILE}")
        return pd.read_csv(io.BytesIO(files[self.RESULT_FILE]))


def _normalize(package: str) -> str:
    """pip treats 'Scikit_Learn' and 'scikit-learn' as the same package."""
    return re.sub(r"[-_.]+", "-", package.strip().lower())


# ----------------------------------------------------------------------
# Manual check:  python app/executors/sandbox_executor.py
#   Part 1 runs offline (fake generator + fake backend).
#   Part 2 uses the real LLM + InstaBox in the full 3-tier chain
#   (needs OPENAI_API_KEY and INSTABOX_API_KEY).
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.core.config import get_settings
    from app.events.sinks import PrintSink
    from app.infrastructure.sandbox.base import SandboxResult

    data = pd.DataFrame({"plan": ["basic", "pro", "pro", "basic"], "months": [12, 30, 5, None]})
    emitter = EventEmitter(PrintSink())

    class FakeGenerator(CodeGenerator):
        """Returns pre-written drafts in order (no LLM)."""

        def __init__(self, drafts):
            self._drafts = iter(drafts)

        def generate(self, query, data_summary, sample_rows, previous_error=None):
            if previous_error:
                print(f"    (generator received error: {previous_error[:50]}...)")
            return next(self._drafts)

    class FakeBackend(SandboxBackend):
        """Pretends to run code: 'fail' in the code -> error, else canned outputs."""

        def run(self, code, input_files=None, timeout=120, packages=()):
            if "fail" in code:
                return SandboxResult(exit_code=1, stderr="Traceback ...\nNameError: name 'x' is not defined")
            return SandboxResult(
                stdout="Average months: 15.67",
                files={"chart.png": b"\x89PNG fake", "result.csv": b"plan,months\nbasic,12\npro,30\n"},
            )

    def run(executor, query):
        print(f"\n>>> {query}")
        try:
            result = executor.execute(ExecutionRequest(query=query, df=data), emitter)
            print("Result:", result.summary, "| needs_approval:", result.needs_approval, "| changed data:", result.changed_data)
            return result
        except CannotHandleError as err:
            print("Fallback signal:", err)

    print("=== Part 1: offline ===")
    backend = FakeBackend()
    run(
        SandboxExecutor(FakeGenerator([CodeDraft(can_answer=True, kind="chart", code="plot()", explanation="Months chart")]), backend),
        "plot months",
    )
    run(
        SandboxExecutor(
            FakeGenerator(
                [
                    CodeDraft(can_answer=True, kind="answer", code="fail", explanation="bad"),
                    CodeDraft(can_answer=True, kind="answer", code="print()", explanation="Average months"),
                ]
            ),
            backend,
        ),
        "average months (first try fails -> repaired)",
    )
    run(
        SandboxExecutor(
            FakeGenerator(
                [
                    CodeDraft(can_answer=True, kind="answer", code="print()", explanation="x", packages=["requests"]),
                    CodeDraft(can_answer=True, kind="chart", code="plot()", explanation="Seaborn chart", packages=["seaborn"]),
                ]
            ),
            backend,
            allowed_packages=["seaborn"],
        ),
        "blocked package (requests) -> repaired with an allowed one (seaborn)",
    )
    draft = CodeDraft(can_answer=True, kind="transform", code="transform()", explanation="Double months")
    executor = SandboxExecutor(FakeGenerator([draft]), backend)
    pending = run(executor, "double the months")
    print("Code waiting for approval:", pending.details["code"])
    approved = executor.run_draft(ExecutionRequest(query="double the months", df=data), draft, emitter)
    print("After approval -> new data:\n", approved.df)

    print("\n=== Part 2: real LLM + InstaBox, full 3-tier chain ===")
    settings = get_settings()
    if settings.openai_api_key is None or settings.instabox_api_key is None:
        print("Skipped: needs OPENAI_API_KEY and INSTABOX_API_KEY.")
        raise SystemExit(0)

    from app.executors.chain import ExecutorChain
    from app.executors.code_generator import LLMCodeGenerator
    from app.executors.sql_executor import SqlExecutor
    from app.executors.sql_generator import LLMSqlGenerator
    from app.executors.tier_router import LLMTierRouter
    from app.executors.tool_executor import ToolExecutor
    from app.executors.tool_planner import LLMToolPlanner
    from app.infrastructure.sandbox.factory import create_sandbox_backend
    from app.tools.registry import tool_registry

    tool_registry.discover()
    settings.ensure_dirs()
    chain = ExecutorChain(
        [
            ToolExecutor(tool_registry, LLMToolPlanner()),
            SqlExecutor(LLMSqlGenerator()),
            SandboxExecutor(LLMCodeGenerator(), create_sandbox_backend(), timeout=settings.sandbox_timeout_seconds),
        ],
        LLMTierRouter(tools=tool_registry.list_tools()),
    )
    for query in (
        "plot a histogram of months",
        "plot a seaborn boxplot of months by plan",
        "add a column with months squared",
    ):
        print(f"\n>>> {query}")
        result = chain.run(ExecutionRequest(query=query, df=data), emitter)
        print("Result:", result.tier, "|", result.summary, "| needs_approval:", result.needs_approval)
        for chart in result.details.get("charts", []):
            out = settings.data_dir / chart["filename"]
            out.write_bytes(base64.b64decode(chart["data_base64"]))
            print("chart saved to", out.resolve())
