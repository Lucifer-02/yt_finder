"""Test package: CLI runs inside this process must not write the repository's log."""

import atexit
import tempfile
from pathlib import Path

from yt_cli import logging_config

_logs = tempfile.TemporaryDirectory(prefix="yt-finder-test-logs-")
atexit.register(_logs.cleanup)
logging_config.DEFAULT_LOG_FILE = str(Path(_logs.name) / "cli.jsonl")
