"""Paquete tfg_dpo — implementación de los experimentos del TFG.

Estructura por capas:
  - ``tfg_dpo.config``    — settings y carga de configuración por YAML.
  - ``tfg_dpo.tools``     — herramientas Pydantic disponibles para el agente.
  - ``tfg_dpo.data``      — esquemas de preferencias, generadores y validadores.
  - ``tfg_dpo.training``  — wrappers DPO (TRL, Diffusion-DPO, TTS-DPO).
  - ``tfg_dpo.eval``      — métricas y runners de evaluación.
  - ``tfg_dpo.utils``     — logging estructurado, semillas, paths.
  - ``tfg_dpo.cli``       — entrypoints de línea de comandos.

Ejemplo de uso desde código:
    >>> from tfg_dpo.config import load_experiment
    >>> cfg = load_experiment("configs/agentic_dpo.yaml")
    >>> cfg.training.beta
    0.1
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
