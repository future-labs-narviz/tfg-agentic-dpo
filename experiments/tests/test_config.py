"""Tests de carga y validación de configuración."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tfg_dpo.config.experiment import (
    DataConfig,
    ExperimentConfig,
    LoraConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
    load_experiment,
)
from tfg_dpo.config.settings import Settings

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestExperimentConfigLoading:
    @pytest.mark.parametrize(
        "filename",
        ["agentic_dpo.yaml", "diffusion_dpo_ernie.yaml", "tts_dpo.yaml"],
    )
    def test_real_configs_load(self, filename: str) -> None:
        path = CONFIG_DIR / filename
        assert path.exists(), f"Config faltante: {path}"
        cfg = load_experiment(path)
        assert isinstance(cfg, ExperimentConfig)
        assert cfg.name
        assert cfg.modality in {"agentic", "image", "video", "music", "tts"}

    def test_unknown_field_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text(
            """
name: x
modality: agentic
unknown_field: 1
model:
  repo_id: x/y
data:
  repo_id: u/v
output:
  run_name: r
""",
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_experiment(path)

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_experiment(tmp_path / "missing.yaml")


class TestModalityCoherence:
    def _base(self, modality: str, beta: float) -> dict:
        return {
            "name": "x",
            "modality": modality,
            "model": {"repo_id": "a/b"},
            "data": {"repo_id": "u/v"},
            "training": {"beta": beta},
            "output": {"run_name": "r"},
        }

    def test_image_requires_high_beta(self) -> None:
        with pytest.raises(ValidationError, match="beta >> 1"):
            ExperimentConfig.model_validate(self._base("image", 0.1))

    def test_agentic_requires_low_beta(self) -> None:
        with pytest.raises(ValidationError, match=r"beta ∈ \(0, 1\]"):
            ExperimentConfig.model_validate(self._base("agentic", 5.0))

    def test_image_with_high_beta_ok(self) -> None:
        cfg = ExperimentConfig.model_validate(self._base("image", 2000.0))
        assert cfg.training.beta == 2000.0


class TestSubConfigs:
    def test_lora_defaults(self) -> None:
        lora = LoraConfig()
        assert lora.r == 16
        assert lora.alpha == 32
        assert lora.dropout == 0.05

    def test_training_seed_non_negative(self) -> None:
        with pytest.raises(ValidationError):
            TrainingConfig(seed=-1)

    def test_data_max_samples_positive(self) -> None:
        with pytest.raises(ValidationError):
            DataConfig(repo_id="a/b", max_train_samples=0)

    def test_model_max_seq_length_bounded(self) -> None:
        with pytest.raises(ValidationError):
            ModelConfig(repo_id="a/b", max_seq_length=999_999)


class TestSettings:
    def test_repo_id_format(self) -> None:
        with pytest.raises(ValidationError, match="Repo HF inválido"):
            Settings(hf_datasets_repo="invalid")

    def test_token_or_raise_without_token(self) -> None:
        s = Settings(hf_token=None)
        assert not s.has_hf_token
        with pytest.raises(RuntimeError, match="HF_TOKEN no configurado"):
            s.hf_token_or_raise()


class TestOutputConfig:
    def test_save_total_limit_positive(self) -> None:
        with pytest.raises(ValidationError):
            OutputConfig(run_name="r", save_total_limit=0)
