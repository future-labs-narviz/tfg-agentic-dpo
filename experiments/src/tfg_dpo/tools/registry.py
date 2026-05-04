"""Registro centralizado de herramientas disponibles para el agente.

Las subclases de :class:`tfg_dpo.tools.base.Tool` se registran de forma
automática mediante el decorador :func:`register_tool`. El registro permite
descubrir herramientas por nombre o por modalidad y exportar todos los specs
a la vez (para inyección en el prompt del LLM o generación del dataset).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeVar

from tfg_dpo.tools.base import Tool, ToolSpec

T = TypeVar("T", bound="type[Tool[Any]]")

REGISTRY: dict[str, type[Tool[Any]]] = {}


def register_tool(cls: T) -> T:
    """Decorador que registra una subclase de :class:`Tool` en el registro global."""
    name = cls.name
    if name in REGISTRY and REGISTRY[name] is not cls:
        msg = f"Tool {name!r} ya registrada con una clase distinta: {REGISTRY[name].__name__}"
        raise ValueError(msg)
    REGISTRY[name] = cls
    return cls


def get_tool(name: str) -> Tool[Any]:
    """Devuelve una instancia de la herramienta registrada bajo ``name``."""
    if name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY)) or "(ninguna)"
        msg = f"Tool {name!r} no registrada. Disponibles: {available}"
        raise KeyError(msg)
    return REGISTRY[name]()


def list_tools(modality: str | None = None) -> list[ToolSpec]:
    """Devuelve los specs de todas las herramientas, opcionalmente filtradas."""
    specs = [cls.spec() for cls in REGISTRY.values()]
    if modality is not None:
        specs = [s for s in specs if s.modality == modality]
    return sorted(specs, key=lambda s: s.name)


def list_names(modality: str | None = None) -> list[str]:
    """Devuelve los nombres de todas las herramientas registradas, ordenados."""
    return [s.name for s in list_tools(modality)]


def export_openai_functions(modality: str | None = None) -> list[dict[str, Any]]:
    """Serializa todas las herramientas al formato function calling."""
    classes: Iterable[type[Tool[Any]]] = REGISTRY.values()
    if modality is not None:
        classes = [c for c in classes if c.modality == modality]
    return [c.to_openai_function() for c in sorted(classes, key=lambda c: c.name)]
