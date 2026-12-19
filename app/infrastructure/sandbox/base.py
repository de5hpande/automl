"""SandboxBackend contract shared by every backend.

Contract for `run(code, input_files, timeout, packages)`:
    - input files are placed in $INPUT_DIR; $DATA_FILE points to $INPUT_DIR/data.csv
    - `packages` are installed for THIS run only and removed with it
    - the code runs with Python; files it writes to $OUTPUT_DIR are returned
    - a non-zero exit code is a normal result (not an exception)
    - infrastructure problems (network, auth, machine) raise SandboxError
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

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

    DATA_FILE = "data.csv"   # name the dataset gets inside $INPUT_DIR

    @abstractmethod
    def run(
        self,
        code: str,
        input_files: dict[str, bytes] | None = None,
        timeout: int = 120,
        packages: Sequence[str] = (),
    ) -> SandboxResult:
        """Run `code` with `input_files` in $INPUT_DIR and `packages` installed for this run only."""
