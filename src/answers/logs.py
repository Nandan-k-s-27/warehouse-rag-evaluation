"""One JSON object per line on stderr."""

import logging
import sys
import traceback
from typing import Any

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

STACK_FRAMES = 20


def error_fields(error: BaseException) -> dict[str, Any]:
    """Where an error was raised. A message can hold a question or a password, so only our own are kept."""
    frames = traceback.extract_tb(error.__traceback__)[-STACK_FRAMES:]
    fields: dict[str, Any] = {
        "kind": type(error).__name__,
        "stack": [f"{frame.filename}:{frame.lineno} in {frame.name}" for frame in frames],
    }
    if type(error).__module__.startswith("answers."):
        fields["message"] = str(error)
    return fields


def _safe_exc_info(_: WrappedLogger, __: str, event: EventDict) -> EventDict:
    """Instead of the usual traceback text, which ends with the message of the exception."""
    exc_info = event.pop("exc_info", None)
    if isinstance(exc_info, BaseException):
        error: BaseException | None = exc_info
    elif isinstance(exc_info, tuple):
        error = exc_info[1]
    else:
        error = sys.exc_info()[1] if exc_info else None
    if error is not None:
        event.update(error_fields(error))
    return event


class _JsonHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Our handler on the root logger, so that it can be told from those of others."""


def configure(level: str) -> None:
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    structlog.configure(
        processors=[*shared, _safe_exc_info, structlog.processors.JSONRenderer()],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
        cache_logger_on_first_use=False,
    )
    # The same lines for uvicorn and the libraries, which log through the standard module.
    handler = _JsonHandler(sys.stderr)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            # A record holds the exception; ProcessorFormatter puts it in the event before these run.
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                _safe_exc_info,
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if not isinstance(h, _JsonHandler)] + [handler]
    root.setLevel(level)
    for noisy in ("anthropic", "httpx", "httpx2", "httpcore", "urllib3", "presidio-analyzer", "azure"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
