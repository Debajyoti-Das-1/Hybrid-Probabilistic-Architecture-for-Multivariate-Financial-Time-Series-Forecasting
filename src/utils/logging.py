"""Structured logging — use Python logging, not print.

Console output: human-readable timestamps.
File output: JSONL for programmatic analysis of training runs.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def setup_logger(
    name: str = "hybrid_ts",
    level: int = logging.INFO,
    log_dir: str | Path | None = None,
) -> logging.Logger:
    """Create a configured logger with console + optional JSONL file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # Console handler
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # JSONL file handler (for training logs)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fpath = log_dir / f"training_run_{ts}.jsonl"
        file_handler = logging.FileHandler(fpath)
        file_handler.setFormatter(JSONLFormatter())
        logger.addHandler(file_handler)

    return logger


class JSONLFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        # Attach extra structured data if present
        if hasattr(record, "metrics"):
            entry["metrics"] = record.metrics
        return json.dumps(entry)


def log_metrics(logger: logging.Logger, epoch: int, metrics: dict[str, Any]) -> None:
    """Log a metrics dict as a structured JSONL record."""
    record = logger.makeRecord(
        name=logger.name,
        level=logging.INFO,
        fn="",
        lno=0,
        msg=f"Epoch {epoch}: {metrics}",
        args=(),
        exc_info=None,
    )
    record.metrics = {"epoch": epoch, **metrics}  # type: ignore[attr-defined]
    logger.handle(record)