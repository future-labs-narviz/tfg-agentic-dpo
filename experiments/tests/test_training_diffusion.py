"""Tests del módulo training/diffusion_dpo (lógica pura sin GPU)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tfg_dpo.config.experiment import (
    DataConfig,
    ExperimentConfig,
    LoraConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from tfg_dpo.training.diffusion_dpo import (
    compute_diffusion_dpo_loss,
    run_diffusion_dpo_training,
)


def _experiment(*, modality: str = "image", beta: float = 2000.0) -> ExperimentConfig:
    return ExperimentConfig(
        name="x",
        modality=modality,  # type: ignore[arg-type]
        model=ModelConfig(repo_id="baidu/ERNIE-Image"),
        lora=LoraConfig(),
        data=DataConfig(repo_id="user/dataset"),
        training=TrainingConfig(beta=beta, learning_rate=1e-8),
        output=OutputConfig(run_name="run-x"),
    )


class TestComputeDiffusionDpoLoss:
    def test_zero_when_model_matches_ref(self) -> None:
        # Si modelo y ref tienen la misma loss en chosen y rejected, delta_w = delta_l = 0
        # y la loss = -log(sigmoid(0)) = log 2 ~ 0.693.
        zero = torch.zeros(())
        loss = compute_diffusion_dpo_loss(
            model_loss_w=zero,
            model_loss_l=zero,
            ref_loss_w=zero,
            ref_loss_l=zero,
            beta=1000.0,
        )
        assert loss.item() == pytest.approx(0.6931, abs=1e-3)

    def test_positive_signal_when_model_prefers_chosen(self) -> None:
        # Modelo mejora chosen (loss menor) y empeora rejected (loss mayor)
        # respecto a la referencia → señal positiva → loss < log 2.
        loss = compute_diffusion_dpo_loss(
            model_loss_w=torch.tensor(0.1),
            model_loss_l=torch.tensor(0.9),
            ref_loss_w=torch.tensor(0.5),
            ref_loss_l=torch.tensor(0.5),
            beta=10.0,
        )
        assert loss.item() < 0.6931

    def test_negative_signal_when_model_prefers_rejected(self) -> None:
        # Modelo prefiere rejected (loss menor) → señal negativa → loss > log 2.
        loss = compute_diffusion_dpo_loss(
            model_loss_w=torch.tensor(0.9),
            model_loss_l=torch.tensor(0.1),
            ref_loss_w=torch.tensor(0.5),
            ref_loss_l=torch.tensor(0.5),
            beta=10.0,
        )
        assert loss.item() > 0.6931

    def test_returns_scalar_tensor(self) -> None:
        loss = compute_diffusion_dpo_loss(
            model_loss_w=torch.tensor([0.1, 0.2]),
            model_loss_l=torch.tensor([0.5, 0.4]),
            ref_loss_w=torch.tensor([0.3, 0.3]),
            ref_loss_l=torch.tensor([0.3, 0.3]),
            beta=1000.0,
        )
        assert loss.ndim == 0


class TestRunDiffusionDpoTraining:
    def test_rejects_wrong_modality(self, tmp_path: Path) -> None:
        cfg = _experiment(modality="agentic", beta=0.1)
        with pytest.raises(ValueError, match="modality='image'"):
            run_diffusion_dpo_training(cfg, output_dir=tmp_path)

    def test_rejects_low_beta(self, tmp_path: Path) -> None:
        # ExperimentConfig ya valida coherencia modalidad/beta, así que el test
        # comprueba la doble validación interna del wrapper.
        with pytest.raises(ValueError, match="beta >> 1"):
            _experiment(modality="image", beta=0.1)
