"""LocalDatasetStore: versions as Parquet files on local disk.

    data/sessions/<session_id>/v1.parquet, v2.parquet, ...

Parquet keeps column types (numbers, dates) unlike CSV.
"""

import re
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa

from app.core.exceptions import DatasetError
from app.infrastructure.storage.base import DatasetStore, DatasetVersion

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class LocalDatasetStore(DatasetStore):
    """Args:
        root: Base folder (usually settings.data_dir).
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def save(self, session_id: str, df: pd.DataFrame, note: str = "") -> DatasetVersion:
        folder = self._session_dir(session_id)
        folder.mkdir(parents=True, exist_ok=True)

        version = self._next_version(folder)
        path = folder / f"v{version}.parquet"
        self._write_parquet(df, path)

        return DatasetVersion(
            session_id=session_id,
            version=version,
            key=path.relative_to(self._root).as_posix(),
            rows=len(df),
            columns=[str(c) for c in df.columns],
            note=note,
        )

    def load(self, version: DatasetVersion) -> pd.DataFrame:
        path = self._root / version.key
        if not path.exists():
            raise DatasetError(f"Dataset version {version.version} not found", details={"key": version.key})
        return pd.read_parquet(path)

    def delete_session(self, session_id: str) -> None:
        shutil.rmtree(self._session_dir(session_id), ignore_errors=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _session_dir(self, session_id: str) -> Path:
        """Folder for a session. The id is validated so it can't escape the root folder."""
        if not _SAFE_ID.match(session_id):
            raise DatasetError("Invalid session id (allowed: letters, digits, '-', '_')")
        return self._root / "sessions" / session_id

    @staticmethod
    def _next_version(folder: Path) -> int:
        numbers = [int(p.stem[1:]) for p in folder.glob("v*.parquet") if p.stem[1:].isdigit()]
        return max(numbers, default=0) + 1

    @staticmethod
    def _write_parquet(df: pd.DataFrame, path: Path) -> None:
        """Write Parquet; columns with mixed types (e.g. numbers + text) are saved as text."""
        try:
            df.to_parquet(path, index=False)
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            safe = df.copy()
            for column in safe.columns:
                if safe[column].dtype == object:
                    safe[column] = safe[column].astype("string")
            safe.to_parquet(path, index=False)


# ----------------------------------------------------------------------
# Manual check:  python app/infrastructure/storage/local_store.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.core.config import get_settings

    store = LocalDatasetStore(get_settings().data_dir)
    session = "store-demo"
    store.delete_session(session)  # start clean

    v1 = store.save(session, pd.DataFrame({"plan": ["basic", "pro"], "months": [12, None]}), note="Uploaded demo.csv")
    v2 = store.save(session, pd.DataFrame({"plan": ["basic", "pro"], "months": [12.0, 12.0]}), note="Filled missing months")
    print("v1:", v1.model_dump(mode="json"))
    print("v2:", v2.model_dump(mode="json"))
    print("Loaded v1:\n", store.load(v1))

    mixed = store.save(session, pd.DataFrame({"code": [1, "A7", 3.5]}), note="mixed types")
    print("Mixed-type column saved as text:", store.load(mixed)["code"].tolist())

    try:
        store.save("../escape", pd.DataFrame())
    except DatasetError as err:
        print("Unsafe id rejected:", err)
    store.delete_session(session)
