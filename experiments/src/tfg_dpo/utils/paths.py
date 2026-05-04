"""Resolución y gestión de rutas del proyecto."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Devuelve la raíz del paquete experiments/ resolviendo desde este módulo.

    La raíz se calcula como el ancestro tres niveles por encima de este fichero:
    ``utils/paths.py`` → ``utils/`` → ``tfg_dpo/`` → ``src/`` → ``experiments/``.
    """
    return Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    """Convierte ``path`` en una ruta absoluta.

    Si la ruta ya es absoluta se devuelve tal cual. Si es relativa se resuelve
    contra ``base`` (por defecto, :func:`project_root`).
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return ((base or project_root()) / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Crea el directorio (y sus padres) si no existe y devuelve la ruta."""
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p
