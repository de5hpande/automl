"""SandboxBackend contract shared by every backend.

Contract for `run(code, input_files)`:
    - input files are placed in $INPUT_DIR (e.g. $INPUT_DIR/data.csv)
    - the code runs with Python; files it writes to $OUTPUT_DIR are returned
    - a non-zero exit code is a normal result (not an exception)
    - infrastructure problems (network, auth, machine) raise SandboxError
"""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from app.core.exceptions import SandboxError


class SandboxCodeError(SandboxError):
    """The generated code ran but failed (non-zero exit or timeout)."""

    code = "sandbox_code_error"


class SandboxResult(BaseModel):
    """Outcome of one code run."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    files: dict[str, bytes] = Field(default_factory=dict)  # output file name -> content

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class SandboxBackend(ABC):
    """Runs Python code in an isolated environment."""

    @abstractmethod
    def run(self, code: str, input_files: dict[str, bytes] | None = None, timeout: int = 120) -> SandboxResult:
        """Run `code` with `input_files` available in $INPUT_DIR."""
