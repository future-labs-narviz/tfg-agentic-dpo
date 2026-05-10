"""Tests del módulo training/tts_dpo (validaciones de modalidad)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tfg_dpo.config.experiment import (
    DataConfig,
    ExperimentConfig,
    LoraConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from tfg_dpo.training.tts_dpo import run_tts_dpo_training


def _experiment(modality: str = "tts", beta: float = 0.5) -> ExperimentConfig:
    return ExperimentConfig(
        name="x",
        modality=modality,  # type: ignore[arg-type]
        model=ModelConfig(repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        lora=LoraConfig(),
        data=DataConfig(repo_id="user/dataset"),
        training=TrainingConfig(beta=beta, learning_rate=1e-5),
        output=OutputConfig(run_name="run-tts"),
    )


class TestModalityGuard:
    def test_rejects_wrong_modality(self, tmp_path: Path) -> None:
        cfg = _experiment(modality="agentic", beta=0.1)
        with pytest.raises(ValueError, match="modality='tts'"):
            run_tts_dpo_training(cfg, output_dir=tmp_path)
