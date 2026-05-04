"""Esquemas de preferencias y generación de datasets.

Componentes:
  - :mod:`tfg_dpo.data.schemas` — modelos Pydantic (``ToolCall``,
    ``Trajectory``, ``PreferencePair``).
  - :mod:`tfg_dpo.data.prompts` — catálogo de prompts agénticos por escenario.
  - :mod:`tfg_dpo.data.mutations` — operadores de mutación que producen
    trayectorias rechazadas a partir de las preferidas.
  - :mod:`tfg_dpo.data.agentic` — generador de pares preferida/rechazada
    para el experimento DPO agéntico.
  - :mod:`tfg_dpo.data.pickapic` — loader y conversor de Pick-a-Pic v2 para
    Diffusion-DPO sobre ERNIE-Image.
  - :mod:`tfg_dpo.data.tts_synth` — generador sintético de pares de TTS con
    perturbaciones prosódicas controladas.
  - :mod:`tfg_dpo.data.validators` — comprobaciones de integridad y
    estadísticas de calidad.
  - :mod:`tfg_dpo.data.hub` — subida y descarga de datasets en HF Hub.
"""

from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)

__all__ = [
    "Modality",
    "PreferencePair",
    "PreferenceReason",
    "ToolCall",
    "Trajectory",
    "TrajectoryStatus",
]
