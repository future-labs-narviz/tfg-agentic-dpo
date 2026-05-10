"""Wrappers de entrenamiento DPO sobre TRL, diffusers y TTS.

Submódulos:

* :mod:`tfg_dpo.training.lora` — conversión a ``peft.LoraConfig``.
* :mod:`tfg_dpo.training.callbacks` — callback structlog para Trainer.
* :mod:`tfg_dpo.training.dataset_loader` — carga JSONL/Hub para DPOTrainer.
* :mod:`tfg_dpo.training.dpo_agent` — DPO agéntico sobre Qwen3.6-27B-FP8.
* :mod:`tfg_dpo.training.tts_dpo` — DPO sobre Qwen3-TTS (reusa dpo_agent).
* :mod:`tfg_dpo.training.diffusion_dpo` — Diffusion-DPO sobre ERNIE-Image.

Requiere ``uv sync --extra training``.
"""

from tfg_dpo.training.diffusion_dpo import (
    DiffusionDPOSummary,
    compute_diffusion_dpo_loss,
    run_diffusion_dpo_training,
)
from tfg_dpo.training.dpo_agent import (
    TrainingSummary,
    build_dpo_config,
    load_model_and_tokenizer,
    run_dpo_training,
)
from tfg_dpo.training.lora import summarize as summarize_lora
from tfg_dpo.training.lora import to_peft_config
from tfg_dpo.training.tts_dpo import run_tts_dpo_training

__all__ = [
    "DiffusionDPOSummary",
    "TrainingSummary",
    "build_dpo_config",
    "compute_diffusion_dpo_loss",
    "load_model_and_tokenizer",
    "run_diffusion_dpo_training",
    "run_dpo_training",
    "run_tts_dpo_training",
    "summarize_lora",
    "to_peft_config",
]
