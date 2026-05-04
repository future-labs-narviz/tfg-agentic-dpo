"""Configuración centralizada del logging estructurado con structlog.

Ofrece dos formatos de salida intercambiables mediante la variable de entorno
``LOG_FORMAT``:

* ``console`` (por defecto, desarrollo local): renderizado a color con tracebacks
  embellecidos por rich.
* ``json`` (producción, jobs remotos): cada entrada es un objeto JSON parseable
  por sistemas de agregación tipo Loki, Datadog o el propio HF Jobs viewer.

El nivel se controla con ``LOG_LEVEL`` (``DEBUG``, ``INFO``, ``WARNING``,
``ERROR``).

Patrón de uso recomendado en cada módulo::

    from tfg_dpo.utils.logging import get_logger
    log = get_logger(__name__)
    log.info("dataset.built", n_pairs=1234, modality="agentic")
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Literal, cast

import structlog
from structlog.stdlib import BoundLogger
from structlog.types import EventDict, Processor

LogFormat = Literal["console", "json"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _drop_color_message_key(_logger: Any, _name: str, event_dict: EventDict) -> EventDict:
    """Elimina la clave duplicada que añade structlog.dev.ConsoleRenderer."""
    event_dict.pop("color_message", None)
    return event_dict


def _build_processors(fmt: LogFormat) -> list[Processor]:
    """Construye la cadena de procesadores según el formato seleccionado."""
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        _drop_color_message_key,
    ]
    if fmt == "json":
        return [*shared, structlog.processors.JSONRenderer()]
    return [*shared, structlog.dev.ConsoleRenderer(colors=True)]


def configure_logging(
    level: LogLevel = "INFO",
    fmt: LogFormat = "console",
) -> None:
    """Configura structlog y el logging estándar de la stdlib.

    Esta función es idempotente: invocaciones sucesivas reescriben la
    configuración. Debe llamarse una sola vez al inicio del proceso, típicamente
    desde el entrypoint CLI o desde tests vía fixture.
    """
    structlog.configure(
        processors=_build_processors(fmt),
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level)),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    # Redirige la stdlib para que respete el mismo nivel.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level),
        force=True,
    )


def get_logger(name: str | None = None) -> BoundLogger:
    """Devuelve un logger estructurado ligado al nombre solicitado."""
    return cast("BoundLogger", structlog.get_logger(name))


def bind_logger(**context: Any) -> BoundLogger:
    """Crea un logger con contexto pre-vinculado a través de contextvars.

    Útil para propagar identificadores (``run_id``, ``experiment``, ``modality``)
    a todas las entradas emitidas dentro del scope actual.
    """
    structlog.contextvars.bind_contextvars(**context)
    return cast("BoundLogger", structlog.get_logger())
