"""
researchpilot/core/logger.py
─────────────────────────────
Structured, coloured logging via loguru.
Import `log` from here everywhere — never use print() or stdlib logging.
"""

import sys

from loguru import logger

from core.config import settings


def _configure_logger() -> None:
    logger.remove()  # remove default handler

    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    )

    logger.add(
        sys.stderr,
        format=fmt,
        level=settings.log_level,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    logger.add(
        settings.output_dir / "researchpilot.log",
        format=fmt,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="gz",
        enqueue=True,        # thread-safe async write
    )


_configure_logger()

# Public alias
log = logger
