"""Structured logging.

structlog renders both our own loggers and the standard-library loggers used by uvicorn,
Celery and third-party libraries, so every line has the same format. Context bound with
``bind_request_context`` (request ID, job ID) is attached to every line logged in that
context, including inside Celery tasks.

Entry points (API, worker, CLI) call ``configure_logging`` once at startup.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_SHARED_PROCESSORS: list[Any] = [
    structlog.contextvars.merge_contextvars,
    structlog.stdlib.add_log_level,
    structlog.stdlib.add_logger_name,
    structlog.stdlib.ExtraAdder(),
    structlog.processors.TimeStamper(fmt="iso", utc=True),
    structlog.processors.StackInfoRenderer(),
]


def _forward_loguru_record(message: Any) -> None:
    record = message.record
    details = record["extra"].get("extra") or {}
    logging.getLogger(f"gitingest.{record['name']}").log(
        record["level"].no, record["message"], extra={"details": details} if details else None
    )


def _tame_gitingest() -> None:
    """Undo GitIngest's import-time logging takeover.

    On first import, GitIngest calls ``logging.basicConfig(force=True)`` at level 0 (routing
    every library's debug logs into loguru) and adds a loguru sink with ``diagnose=True``,
    which prints local variable values in tracebacks. Importing it here, before our own
    configuration, guarantees our configuration is the one that sticks. GitIngest's own
    warnings and errors are forwarded into our logs.
    """
    import gitingest  # noqa: F401  (import for its side effects, then undo them)
    from loguru import logger as loguru_logger

    loguru_logger.remove()
    loguru_logger.add(_forward_loguru_record, level="WARNING")


def configure_logging(level: str = "INFO", *, json: bool = False) -> None:
    _tame_gitingest()
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )

    structlog.configure(
        processors=[
            *_SHARED_PROCESSORS,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_SHARED_PROCESSORS,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info if json else structlog.dev.set_exc_info,
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())

    # Third-party loggers that are noisy at INFO.
    for noisy in ("httpx", "httpcore", "urllib3", "git", "sentence_transformers", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    # structlog loggers are lazy proxies: they pick up configure_logging() whenever it runs.
    return structlog.stdlib.get_logger(name)


def bind_request_context(**values: Any) -> None:
    structlog.contextvars.bind_contextvars(**values)


def clear_request_context() -> None:
    structlog.contextvars.clear_contextvars()
