"""InstaBoxBackend: runs code on an InstaBox cloud VM (instabox.sh).

One long-lived machine is reused for every run (free tier: 1 machine and
a limited number of starts per day). On first use the machine is created
and a Python venv with pandas/numpy/matplotlib is installed under
/data/home, which survives idle pauses. Each run gets its own folder:

    /data/home/automl/runs/<run_id>/
        input/    <- input files (e.g. data.csv)
        output/   <- files the code writes; returned to the caller
        main.py   <- the code

(File name is not `instabox.py` on purpose: that would shadow the SDK
package when this file is run directly.)
"""

import shlex
from collections.abc import Sequence
from uuid import uuid4

from instabox import Client, InstaboxError, NotFoundError

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigError, SandboxError
from app.core.logger import get_logger
from app.infrastructure.sandbox.base import SandboxBackend, SandboxResult

logger = get_logger(__name__)


class InstaBoxBackend(SandboxBackend):
    """SandboxBackend on a reused InstaBox machine.

    Args:
        settings: App settings (API key, machine name).
        client:   Pre-built SDK client (tests); built from settings if omitted.
    """

    ROOT = "/data/home/automl"
    PACKAGES = ("pandas", "numpy", "matplotlib")
    MAX_TIMEOUT = 600                       # InstaBox per-command limit (seconds)
    MAX_OUTPUT_FILE_BYTES = 20 * 1024 * 1024

    def __init__(self, settings: Settings | None = None, client: Client | None = None) -> None:
        s = settings or get_settings()
        if client is None:
            if s.instabox_api_key is None:
                raise ConfigError("INSTABOX_API_KEY is not set. Add it to .env.")
            client = Client(api_key=s.instabox_api_key.get_secret_value())
        self._client = client
        self._machine_name = s.sandbox_machine_name
        self._machine = ""          # machine ID, resolved in _ensure_ready()
        self._python = f"{self.ROOT}/venv/bin/python"
        self._ready = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(
        self, code: str, input_files: dict[str, bytes] | None = None, timeout: int = 120, packages: Sequence[str] = ()
    ) -> SandboxResult:
        self._ensure_ready()
        run_dir = f"{self.ROOT}/runs/{uuid4().hex[:12]}"
        try:
            for name, data in (input_files or {}).items():
                self._client.files.write(self._machine, f"{run_dir}/input/{name}", data)
            self._client.files.write(self._machine, f"{run_dir}/main.py", code)

            env = {
                "INPUT_DIR": f"{run_dir}/input",
                "DATA_FILE": f"{run_dir}/input/{self.DATA_FILE}",
                "OUTPUT_DIR": f"{run_dir}/output",
                "MPLBACKEND": "Agg",
            }
            if packages:
                failed = self._install_run_packages(run_dir, packages)
                if failed is not None:
                    return failed            # shown to the LLM on the repair attempt
                env["PYTHONPATH"] = f"{run_dir}/libs"   # only this run sees them

            result = self._client.machines.exec(
                self._machine,
                f"mkdir -p output && {shlex.quote(self._python)} main.py",
                cwd=run_dir,
                env=env,
                timeout=min(timeout, self.MAX_TIMEOUT),
            )
            return SandboxResult(
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                timed_out=result.timed_out,
                files=self._collect_outputs(f"{run_dir}/output"),
            )
        except InstaboxError as exc:
            raise SandboxError(f"InstaBox call failed: {exc}") from exc
        finally:
            self._cleanup(run_dir)           # also deletes libs/ -> temporary packages are gone

    def _install_run_packages(self, run_dir: str, packages: Sequence[str]) -> SandboxResult | None:
        """Install `packages` into <run_dir>/libs for this run only.

        1. Dry run against the base venv: pip reports only what is MISSING
           (pandas/numpy already there are not reinstalled).
        2. Install exactly those pinned versions into libs/ with --no-deps.
        The base venv is never changed; libs/ is deleted with the run folder.

        Returns None on success, or a failed SandboxResult with pip's error.
        """
        pip = f"{self.ROOT}/venv/bin/pip"
        wanted = " ".join(shlex.quote(p) for p in packages)
        script = (
            "set -e\n"
            f"{pip} install --quiet --disable-pip-version-check --dry-run --report report.json {wanted}\n"
            f"NEEDED=$({shlex.quote(self._python)} -c \"import json; r = json.load(open('report.json')); "
            "print(' '.join(i['metadata']['name'] + '==' + i['metadata']['version'] for i in r['install']))\")\n"
            f'if [ -n "$NEEDED" ]; then {pip} install --quiet --disable-pip-version-check --no-deps --target libs $NEEDED; fi\n'
        )
        logger.info("Installing %s for one sandbox run", ", ".join(packages))
        result = self._client.machines.exec(self._machine, ["bash", "-c", script], cwd=run_dir, timeout=self.MAX_TIMEOUT)
        if result.exit_code == 0:
            return None
        return SandboxResult(
            stderr=f"Installing {', '.join(packages)} failed:\n{result.stderr[-2000:]}",
            exit_code=result.exit_code,
            timed_out=result.timed_out,
        )

    # ------------------------------------------------------------------
    # Machine setup (runs once per process)
    # ------------------------------------------------------------------
    def _ensure_ready(self) -> None:
        """Create/start the machine and install packages if needed."""
        if self._ready:
            return
        try:
            try:
                machine = self._client.machines.get(self._machine_name)
            except NotFoundError:
                logger.info("Creating InstaBox machine '%s'", self._machine_name)
                machine = self._client.machines.create(name=self._machine_name)
            # The files API needs the machine ID (exec accepts names, files does not).
            self._machine = machine.id
            self._client.machines.ensure_running(self._machine)

            if not self._packages_installed():
                self._install_packages()
        except InstaboxError as exc:
            raise SandboxError(f"Could not prepare the sandbox machine: {exc}") from exc
        self._ready = True

    def _packages_installed(self) -> bool:
        check = self._client.machines.exec(
            self._machine, [self._python, "-c", "import " + ", ".join(self.PACKAGES)], timeout=60
        )
        return check.exit_code == 0

    def _install_packages(self) -> None:
        logger.info("Installing %s in the sandbox (first run only)...", ", ".join(self.PACKAGES))
        command = (
            f"mkdir -p {self.ROOT} && python3 -m venv {self.ROOT}/venv && "
            f"{self.ROOT}/venv/bin/pip install --quiet {' '.join(self.PACKAGES)}"
        )
        result = self._client.machines.exec(self._machine, command, timeout=self.MAX_TIMEOUT)
        if result.exit_code != 0:
            raise SandboxError("Package install in sandbox failed", details={"stderr": result.stderr[-2000:]})

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _collect_outputs(self, out_dir: str) -> dict[str, bytes]:
        """Read every file the code wrote to the output folder."""
        if not self._client.files.exists(self._machine, out_dir):
            return {}
        return {
            entry.name: self._client.files.read_bytes(
                self._machine, f"{out_dir}/{entry.name}", max_bytes=self.MAX_OUTPUT_FILE_BYTES
            )
            for entry in self._client.files.list(self._machine, out_dir)
            if not entry.type.startswith("dir")
        }

    def _cleanup(self, run_dir: str) -> None:
        """Delete the run folder; a failure here is logged, never raised."""
        try:
            self._client.files.remove(self._machine, run_dir)
        except InstaboxError:
            logger.warning("Could not remove sandbox folder %s", run_dir)


# ----------------------------------------------------------------------
# Manual check:  python app/infrastructure/sandbox/instabox_backend.py
#   Needs INSTABOX_API_KEY. The FIRST run creates the VM and installs
#   pandas/numpy/matplotlib (can take a few minutes); later runs are quick.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.core.logger import setup_logging

    setup_logging()
    settings = get_settings()
    if settings.instabox_api_key is None:
        print("INSTABOX_API_KEY is not set. Add it to .env first.")
        raise SystemExit(0)

    code = '''
import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(os.path.join(os.environ["INPUT_DIR"], "data.csv"))
print("rows:", len(df), "| mean months:", df["months"].mean())

df.plot.bar(x="plan", y="months", title="Months by customer")
plt.savefig(os.path.join(os.environ["OUTPUT_DIR"], "chart.png"), dpi=100, bbox_inches="tight")
df.assign(months_x2=df["months"] * 2).to_csv(os.path.join(os.environ["OUTPUT_DIR"], "result.csv"), index=False)
'''
    csv = b"plan,months\nbasic,12\npro,30\npro,6\n"

    backend = InstaBoxBackend(settings)
    result = backend.run(code, {"data.csv": csv})
    print("exit code :", result.exit_code, "| ok:", result.ok)
    print("stdout    :", result.stdout.strip())
    print("stderr    :", result.stderr.strip()[-300:] or "(none)")
    print("files     :", {name: f"{len(data)} bytes" for name, data in result.files.items()})

    if "chart.png" in result.files:
        settings.ensure_dirs()
        out = settings.data_dir / "sandbox_demo_chart.png"
        out.write_bytes(result.files["chart.png"])
        print("chart saved to", out.resolve())

    print("\nFailing code check:")
    bad = backend.run("raise ValueError('boom')")
    print("exit code :", bad.exit_code, "| stderr tail:", bad.stderr.strip().splitlines()[-1])

    print("\nTemporary package check (seaborn for one run only):")
    probe = "import seaborn; print('seaborn', seaborn.__version__, 'from', seaborn.__file__)"
    with_pkg = backend.run(probe, packages=["seaborn"])
    print("with packages   :", with_pkg.stdout.strip() or with_pkg.stderr.strip()[-300:])
    without = backend.run(probe)
    print("next run, none  :", without.stderr.strip().splitlines()[-1] if without.stderr.strip() else without.stdout.strip())
