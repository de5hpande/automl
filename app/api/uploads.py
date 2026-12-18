"""Saves an uploaded CSV to data/uploads/<session_id>/<safe name>.csv."""

import re
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import DatasetError

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK = 1024 * 1024


def save_upload(file: UploadFile, session_id: str, settings: Settings) -> Path:
    """Write the upload to disk in chunks, enforcing type and size limits.

    Raises:
        DatasetError: not a .csv, empty, or larger than AI_MAX_UPLOAD_MB.
    """
    original = Path(file.filename or "data.csv").name
    if not original.lower().endswith(".csv"):
        raise DatasetError("Only .csv files are supported")

    folder = settings.data_dir / "uploads" / session_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _UNSAFE_CHARS.sub("_", original)

    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    with path.open("wb") as out:
        while chunk := file.file.read(_CHUNK):
            written += len(chunk)
            if written > limit:
                break
            out.write(chunk)

    if written == 0 or written > limit:
        path.unlink(missing_ok=True)
        raise DatasetError("The file is empty" if written == 0 else f"The file is larger than {settings.max_upload_mb} MB")
    return path
