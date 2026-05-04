"""Wrapper sobre Hugging Face Jobs para lanzar entrenamientos remotos.

HF Jobs ofrece compute on-demand (CPU + GPUs T4 / L4 / A10G / A100 80 GB) por
minuto, accesible desde el CLI ``hf jobs`` o desde la API Python de
``huggingface_hub``. Este módulo encapsula el caso de uso del TFG: lanzar
un script Python con sus dependencias en un contenedor estándar.

Diseño:

* :class:`JobSpec` describe de forma declarativa el job (script, config,
  flavor, timeout, secrets, env vars).
* :func:`submit_uv_job` construye el comando ``hf jobs uv run`` y lo lanza
  vía ``subprocess.run``. Devuelve un :class:`JobHandle` con el identificador
  del job y el comando ejecutado, para trazabilidad en logs.
* La invocación real es opcional: si ``dry_run=True`` se devuelve el spec
  sin lanzar nada (modo recomendado para validación previa).

El módulo no depende de torch ni de modelos; solo de subprocess y stdlib,
de modo que es testeable sin extras de training.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from tfg_dpo.utils.logging import get_logger

log = get_logger(__name__)


Flavor = Literal[
    "cpu-basic",
    "cpu-upgrade",
    "t4-small",
    "t4-medium",
    "l4x1",
    "l4x4",
    "a10g-small",
    "a10g-large",
    "a100-large",
]
"""Flavors expuestos por HF Jobs (a fecha de mayo 2026).

Para entrenamientos DPO grandes (Qwen3.6-27B-FP8) se recomienda
``a100-large`` (1x A100 80 GB). Los smoke tests se ejecutan en
``t4-small`` (1x T4 16 GB) por su coste muy bajo (~0,25 USD/hora).
"""


def list_flavors() -> tuple[Flavor, ...]:
    """Devuelve la tupla de flavors soportados."""
    return (
        "cpu-basic",
        "cpu-upgrade",
        "t4-small",
        "t4-medium",
        "l4x1",
        "l4x4",
        "a10g-small",
        "a10g-large",
        "a100-large",
    )


@dataclass(slots=True)
class JobSpec:
    """Especificación declarativa de un job remoto."""

    script_path: Path
    flavor: Flavor = "t4-small"
    timeout_min: int = 360
    extras: tuple[str, ...] = ("training", "eval")
    env: dict[str, str] = field(default_factory=dict)
    secrets: tuple[str, ...] = ("HF_TOKEN",)
    """Variables de entorno secretas que se inyectan desde HF (no se loggean)."""

    detach: bool = True
    """Si True, el job se lanza en segundo plano y devuelve el id inmediatamente."""

    extra_args: tuple[str, ...] = ()
    """Argumentos adicionales que se pasan al script Python."""


@dataclass(frozen=True, slots=True)
class JobHandle:
    """Resultado de la submisión: id del job y comando que se ejecutó."""

    job_id: str
    command: tuple[str, ...]
    spec: JobSpec
    dry_run: bool


def build_uv_command(spec: JobSpec) -> list[str]:
    """Construye el comando ``hf jobs uv run`` que ejecutará el job.

    El comando se separa de la submisión para facilitar tests y para permitir
    inspeccionarlo manualmente antes de lanzar (``dry_run``).
    """
    cmd: list[str] = ["hf", "jobs", "uv", "run"]
    cmd.extend(["--flavor", spec.flavor])
    cmd.extend(["--timeout", f"{spec.timeout_min}m"])
    if spec.detach:
        cmd.append("--detach")
    for extra in spec.extras:
        cmd.extend(["--with", f".[{extra}]"])
    for key, value in spec.env.items():
        cmd.extend(["--env", f"{key}={value}"])
    for secret in spec.secrets:
        cmd.extend(["--secrets", secret])
    cmd.append(str(spec.script_path))
    cmd.extend(spec.extra_args)
    return cmd


def submit_uv_job(spec: JobSpec, *, dry_run: bool = False) -> JobHandle:
    """Lanza el job descrito por ``spec``.

    Si ``dry_run=True`` no invoca al CLI y devuelve un :class:`JobHandle`
    con ``job_id="DRY_RUN"`` y el comando completo. Útil para validar la
    configuración antes de gastar créditos.
    """
    if not spec.script_path.exists() and not dry_run:
        msg = f"script_path no encontrado: {spec.script_path}"
        raise FileNotFoundError(msg)

    command = build_uv_command(spec)
    if dry_run:
        log.info("job.dry_run", command=command)
        return JobHandle(job_id="DRY_RUN", command=tuple(command), spec=spec, dry_run=True)

    if shutil.which("hf") is None:
        msg = (
            "El CLI 'hf' no está disponible en PATH. Instálalo con: "
            "pip install --upgrade huggingface_hub"
        )
        raise RuntimeError(msg)

    log.info("job.submit", flavor=spec.flavor, timeout_min=spec.timeout_min)
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    job_id = _extract_job_id(completed.stdout) or "UNKNOWN"
    log.info("job.submitted", job_id=job_id)
    return JobHandle(job_id=job_id, command=tuple(command), spec=spec, dry_run=False)


def _extract_job_id(stdout: str) -> str | None:
    """Extrae el job_id del output del CLI ``hf jobs``."""
    for line in stdout.splitlines():
        line_lower = line.lower()
        if "job id" in line_lower or "job:" in line_lower:
            parts = line.strip().rsplit(maxsplit=1)
            if parts:
                return parts[-1].strip(":,;")
    return None
