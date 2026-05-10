"""Tests de la construcción de DPOConfig sin cargar el modelo."""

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
from tfg_dpo.training.dpo_agent import build_dpo_config


def _experiment(*, push_to_hub: bool = False, hub_repo_id: str | None = None) -> ExperimentConfig:
    return ExperimentConfig(
        name="x",
        modality="agentic",
        model=ModelConfig(repo_id="Qwen/Qwen3.6-27B-FP8"),
        lora=LoraConfig(),
        data=DataConfig(repo_id="user/dataset"),
        training=TrainingConfig(beta=0.1, learning_rate=3e-6),
        output=OutputConfig(run_name="run-x", push_to_hub=push_to_hub, hub_repo_id=hub_repo_id),
    )


class TestBuildDpoConfig:
    def test_basic_fields_propagate(self, tmp_path: Path) -> None:
        cfg = _experiment()
        dpo = build_dpo_config(cfg, output_dir=tmp_path)
        assert dpo.beta == pytest.approx(0.1)
        assert dpo.learning_rate == pytest.approx(3e-6)
        assert dpo.num_train_epochs == 3
        assert dpo.run_name == "run-x"
        assert dpo.bf16 is True
        assert dpo.fp16 is False
        assert dpo.output_dir == str(tmp_path)
        # transformers normaliza ``report_to="none"`` a una lista vacía.
        assert dpo.report_to in ([], "none", ["none"])

    def test_push_requires_hub_repo(self, tmp_path: Path) -> None:
        cfg = _experiment(push_to_hub=True, hub_repo_id=None)
        with pytest.raises(ValueError, match="hub_repo_id"):
            build_dpo_config(cfg, output_dir=tmp_path)

    def test_push_with_repo_ok(self, tmp_path: Path) -> None:
        cfg = _experiment(push_to_hub=True, hub_repo_id="user/models")
        dpo = build_dpo_config(cfg, output_dir=tmp_path)
        assert dpo.push_to_hub is True
        assert dpo.hub_model_id == "user/models"
        assert dpo.hub_private_repo is True

    def test_dtype_fp16_flips_flags(self, tmp_path: Path) -> None:
        cfg = _experiment()
        cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"dtype": "fp16"})})
        dpo = build_dpo_config(cfg, output_dir=tmp_path)
        assert dpo.bf16 is False
        assert dpo.fp16 is True
