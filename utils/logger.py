"""Structured logging with automatic secret redaction for Araya."""

from __future__ import annotations

import logging
import re
import sys
from typing import Iterable


class SecretMaskingFilter(logging.Filter):
    """Redacts API keys, Discord tokens, and configured secrets from log output."""

    _PATTERNS = [
        re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
        re.compile(r"[MN][A-Za-z\d]{23,28}\.[\w\-]{6}\.[\w\-]{27,}"),
    ]

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 8]

    def _mask(self, text: str) -> str:
        masked = text
        for secret in self._secrets:
            if secret in masked:
                masked = masked.replace(secret, "[REDACTED]")
        for pattern in self._PATTERNS:
            masked = pattern.sub("[REDACTED]", masked)
        return masked

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        masked = self._mask(formatted)
        if masked != formatted:
            record.msg = masked
            record.args = ()
        return True


def setup_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> logging.Logger:
    """Configure root logger for console/Render log streaming with secret redaction."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    handler.addFilter(SecretMaskingFilter(secrets=secrets))
    root.addHandler(handler)

    logging.getLogger("discord.gateway").setLevel(logging.WARNING)
    logging.getLogger("discord.client").setLevel(logging.INFO)
    logging.getLogger("discord.ext.voice_recv").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)

    return logging.getLogger("araya")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
