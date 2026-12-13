"""Bounded rotating files, path guards, and redaction shared by applications."""

import copy
import json
import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .paths import aliases, protected_variants

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_BACKUPS = 3
CONTEXT_FIELDS = (
    "run_id",
    "command",
    "pid",
    "worker_pid",
    "phase",
    "job_id",
    "request_id",
    "video_id",
    "model",
    "elapsed_seconds",
    "completed",
    "total",
)
_STANDARD_RECORD_FIELDS = set(logging.makeLogRecord({}).__dict__) | {
    "message",
    "asctime",
}

# Loggers of the libraries and shared workflows; each process adds its own adapter.
LIBRARY_NAMESPACES = (
    "yt_workflows",
    "transcript_collector",
    "video_search",
    "video_filter",
)


def redact(value: object) -> str:
    """Do not persist credentials, signed download URLs, or exception payloads."""
    text = str(value)
    text = re.sub(
        r"(?i)\b(cookies?|authorization)\b\s*[:=]\s*[^\r\n]*",
        r"\1=[redacted]",
        text,
    )
    text = re.sub(r"https?://[^\s<>\"']+", "[URL redacted]", text)
    return re.sub(
        r"(?i)\b(cookies?|authorization|token|access_token|secret|api[_-]?key|password|signature)\b\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1=[redacted]",
        text,
    )


class LogFormatter(logging.Formatter):
    """Structured text or JSONL formatter that redacts sensitive fields."""

    def __init__(self, *, json_lines: bool):
        super().__init__()
        self.json_lines = json_lines

    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, str | int | float] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        for name in CONTEXT_FIELDS:
            value = getattr(record, name, None)
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                fields[name] = redact(value) if isinstance(value, str) else value
        if record.exc_info:
            # Exception text can contain transcript/query bodies. Keep only its type.
            error_type = record.exc_info[0]
            fields["error_type"] = error_type.__name__ if error_type else "Exception"
        if self.json_lines:
            return json.dumps(fields, ensure_ascii=False)
        context = " ".join(
            f"{key}={fields[key]}" for key in CONTEXT_FIELDS if key in fields
        )
        return (
            f"{fields['timestamp']} {fields['level']} {fields['logger']} "
            f"{fields['message']}" + (f" [{context}]" if context else "")
        )


def validate_log_path(
    log_file: str | Path,
    protected_paths: Iterable[str | Path | None],
    *,
    backup_count: int = DEFAULT_BACKUPS,
) -> None:
    """Guard every file this handler can open, before creating directories or files."""
    if not str(log_file).strip():
        raise ValueError("Log file path cannot be empty.")
    path = Path(log_file).expanduser().resolve()
    writable_paths = [
        path,
        Path(str(path) + ".lock"),
        *(Path(str(path) + f".{number}") for number in range(1, backup_count + 1)),
    ]
    protected = {
        variant
        for item in protected_paths
        if item is not None
        for variant in protected_variants(item)
    }
    for candidate in writable_paths:
        target = candidate.resolve()
        if any(aliases(source, target) for source in protected):
            raise ValueError(
                "Log files must differ from every input, cache, report and SQLite sidecar path."
            )


class LockedRotatingFileHandler(RotatingFileHandler):
    """Serialize rollover/write and reopen the active pathname after every lock."""

    def __init__(self, filename, **kwargs):
        super().__init__(Path(filename).expanduser().resolve(), delay=True, **kwargs)
        self.lock_path = Path(self.baseFilename + ".lock")

    def emit(self, record):
        if fcntl is None:
            super().emit(record)
            return
        try:
            with self.lock_path.open("a") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    if self.stream is not None:
                        self.stream.close()
                        self.stream = None
                    super().emit(record)
                finally:
                    if self.stream is not None:
                        self.stream.close()
                        self.stream = None
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError:
            self.handleError(record)


class SafeExternalHandler(logging.Handler):
    """Forward sanitized LogRecords to a caller-provided handler without closing it."""

    def __init__(self, target: logging.Handler):
        super().__init__(logging.NOTSET)
        self.target = target

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < self.target.level:
            return
        try:
            sanitized = copy.copy(record)
            sanitized.msg = redact(record.getMessage())
            sanitized.args = ()
            for key, value in list(sanitized.__dict__.items()):
                if key not in _STANDARD_RECORD_FIELDS and isinstance(value, str):
                    sanitized.__dict__[key] = redact(value)
            if record.exc_info:
                error_type = record.exc_info[0]
                type_name = error_type.__name__ if error_type else "Exception"
                sanitized.exc_text = None
                if error_type is not None:
                    try:
                        safe_exc: BaseException = error_type(type_name)
                        safe_type = error_type
                    except Exception:
                        safe_exc = RuntimeError(type_name)
                        safe_type = RuntimeError
                    sanitized.exc_info = (safe_type, safe_exc, record.exc_info[2])
                else:
                    sanitized.exc_info = None
            self.target.handle(sanitized)
        except Exception:
            self.handleError(record)
