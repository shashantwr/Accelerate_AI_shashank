"""Audit logger — append-only JSONL per run + Python rotating log file.

Every pipeline event is written to two places:
  1. audit_logs/{run_id}.jsonl  — machine-readable per-run event trail
  2. logs/fin_expenses.log      — human-readable rotating log (10 MB x 5 backups)

This dual-sink design lets Streamlit read per-run events from JSONL while
operators tail the rotating log for live troubleshooting.
"""

import json
import logging
import logging.handlers
import uuid
from datetime import datetime, timezone
from pathlib import Path

from core.config import AUDIT_DIR, LOGS_DIR

# ---------------------------------------------------------------------------
# Rotating file logger — shared across all AuditLogger instances
# ---------------------------------------------------------------------------

_LOG_FILE = LOGS_DIR / "fin_expenses.log"

_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_FILE,
    maxBytes=10 * 1024 * 1024,  # 10 MB per file
    backupCount=5,
    encoding="utf-8",
)
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")
)

_logger = logging.getLogger("fin_expenses")
if not _logger.handlers:
    _logger.setLevel(logging.DEBUG)
    _logger.addHandler(_file_handler)
    _logger.addHandler(_console_handler)
    _logger.propagate = False


def get_logger(name: str = "fin_expenses") -> logging.Logger:
    """Return the shared application logger (or a child logger by name)."""
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# AuditLogger — per-run JSONL + structured log emission
# ---------------------------------------------------------------------------

class AuditLogger:
    """Append-only JSONL audit trail logger with parallel structured logging."""

    def __init__(self, run_id: str | None = None):
        self.run_id = run_id or str(uuid.uuid4())
        self.log_file = AUDIT_DIR / f"{self.run_id}.jsonl"
        self._logger = logging.getLogger(f"fin_expenses.audit.{self.run_id[:8]}")

    def log(self, agent: str, action: str, **kwargs) -> None:
        """Write one event to JSONL file and to the rotating log."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "agent": agent,
            "action": action,
            **kwargs,
        }

        # 1. Append to per-run JSONL
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        # 2. Emit to rotating log file
        status = str(kwargs.get("status", "")).lower()
        extras = {k: v for k, v in kwargs.items() if k not in ("status", "rationale")}
        msg = f"[{self.run_id[:8]}] {agent} | {action}"
        if extras:
            msg += f" | {json.dumps(extras, default=str)}"

        if status in ("failed", "error") or "failed" in action or "error" in action:
            _logger.error(msg)
        elif status in ("success", "completed") or "completed" in action:
            _logger.info(msg)
        else:
            _logger.debug(msg)

    def get_logs(self) -> list[dict]:
        """Return all events for this run as a list of dicts."""
        if not self.log_file.exists():
            return []
        with open(self.log_file, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
