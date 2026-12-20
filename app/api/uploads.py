"""Saves an uploaded CSV to data/uploads/<session_id>/<safe name>.csv.

Two ways in: a multipart upload (save_upload) or a download link to a file
the Node gateway already put in S3 (download_upload).
"""

import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import DatasetError

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK = 1024 * 1024
_DOWNLOAD_TIMEOUT_SECONDS = 60


def save_upload(file: UploadFile, session_id: str, settings: Settings) -> Path:
    """Write the upload to disk in chunks, enforcing type and size limits.

    Raises:
        DatasetError: not a .csv, empty, or larger than AI_MAX_UPLOAD_MB.
    """
    original = Path(file.filename or "data.csv").name
    if not original.lower().endswith(".csv"):
        raise DatasetError("Only .csv files are supported")

    path = _upload_path(session_id, original, settings)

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


def _upload_path(session_id: str, file_name: str, settings: Settings) -> Path:
    """data/uploads/<session_id>/<file name with unsafe characters replaced>."""
    folder = settings.data_dir / "uploads" / session_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder / _UNSAFE_CHARS.sub("_", Path(file_name).name)


def download_upload(url: str, file_name: str, session_id: str, settings: Settings) -> Path:
    """Download a CSV from a presigned link (S3), with the same rules as save_upload.

    Only HTTPS links to hosts ending with AI_UPLOAD_URL_HOST_SUFFIX are accepted,
    so this route can't be used to make the server fetch arbitrary URLs.

    Raises:
        DatasetError: bad link, not a .csv, download failed, empty or too large.
    """
    if not file_name.lower().endswith(".csv"):
        raise DatasetError("Only .csv files are supported")

    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or not host.endswith(settings.upload_url_host_suffix):
        raise DatasetError("The download link is not allowed")

    path = _upload_path(session_id, file_name, settings)
    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with httpx.stream("GET", url, timeout=_DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=False) as response:
            if response.status_code != 200:
                raise DatasetError(
                    f"Could not download the file (HTTP {response.status_code}). The link may have expired"
                )
            with path.open("wb") as out:
                for chunk in response.iter_bytes(_CHUNK):
                    written += len(chunk)
                    if written > limit:
                        break
                    out.write(chunk)
    except httpx.HTTPError as exc:
        path.unlink(missing_ok=True)
        raise DatasetError(f"Could not download the file: {exc}") from exc
    except DatasetError:
        path.unlink(missing_ok=True)
        raise

    if written == 0 or written > limit:
        path.unlink(missing_ok=True)
        raise DatasetError("The file is empty" if written == 0 else f"The file is larger than {settings.max_upload_mb} MB")
    return path
