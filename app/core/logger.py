"""Logging setup.

Call `setup_logging()` once at startup, then in any module:

    from app.core.logger import get_logger
    logger = get_logger(__name__)
    logger.info("something happened")
"""

import logging
import sys

from app.core.config import get_settings

# One consistent format for every log line in the app.
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def setup_logging(level: str | None = None) -> None:
    """Configure the root logger.

    Args:
        level: Optional override (e.g. "DEBUG"). Defaults to the
            `log_level` from settings.
    """
    level = level or get_settings().log_level

    # A Windows console (cp1252) can't print characters such as the greeting emoji:
    # replace them instead of failing the log line.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.handlers.clear()  # avoid duplicate lines if called twice
    root.addHandler(handler)
    root.setLevel(level)

    # Quiet down chatty third-party libraries.
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (pass `__name__` from the calling module)."""
    return logging.getLogger(name)


# ----------------------------------------------------------------------
# Manual check:  python app/core/logger.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    setup_logging("DEBUG")
    log = get_logger("demo")
    log.debug("debug message")
    log.info("info message")
    log.warning("warning message")
    log.error("error message")
