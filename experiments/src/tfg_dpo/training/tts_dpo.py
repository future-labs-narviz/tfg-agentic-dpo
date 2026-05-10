"""DPO sobre Qwen3-TTS reutilizando la infraestructura de ``dpo_agent``.

El dataset TTS producido por :mod:`tfg_dpo.data.tts_synth` sigue exactamente
el mismo formato (``prompt``, ``chosen``, ``rejected`` serializados como JSON
de tool calls) que el dataset agéntico, por lo que el wrapper de
entrenamiento es un alias semántico de :func:`tfg_dpo.training.dpo_agent.run_dpo_training`
con dos diferencias:

1. Validación de modalidad en :func:`run_tts_dpo_training` para evitar
   pasar configs equivocadas.
2. Defaults de hiperparámetros distintos en los configs YAML
   (β = 0,5 y lr = 1e-5 para TTS, frente a β = 0,1 y lr = 3e-6 para
   agentic), reflejados en ``configs/tts_dpo.yaml``.
"""

from __future__ import annotations

from pathlib import Path

from tfg_dpo.config.experiment import ExperimentConfig
from tfg_dpo.training.dpo_agent import TrainingSummary, run_dpo_training
from tfg_dpo.utils.logging import get_logger

log = get_logger(__name__)


def run_tts_dpo_training(
    cfg: ExperimentConfig,
    *,
    output_dir: Path,
    local_jsonl: str | Path | None = None,
    hub_token: str | None = None,
    quantization: str | None = None,
    report_to: str | None = "none",
) -> TrainingSummary:
    """Ejecuta el ciclo DPO sobre un modelo TTS.

    Validaciones específicas:

    * ``cfg.modality`` debe ser ``"tts"``.
    * Se permite ``trust_remote_code`` por defecto, ya que la familia
      Qwen3-TTS publica el tokenizador y el decoder de audio como código
      personalizado en el repo HF.
    """
    if cfg.modality != "tts":
        msg = f"run_tts_dpo_training requiere modality='tts', recibido {cfg.modality!r}."
        raise ValueError(msg)

    log.info("tts_dpo.start", run=cfg.output.run_name, model=cfg.model.repo_id)
    return run_dpo_training(
        cfg,
        output_dir=output_dir,
        local_jsonl=local_jsonl,
        hub_token=hub_token,
        quantization=quantization,
        report_to=report_to,
    )
