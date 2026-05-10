"""Tests del helper LoRA → PEFT."""

from __future__ import annotations

import pytest

from tfg_dpo.config.experiment import LoraConfig
from tfg_dpo.training.lora import summarize, to_peft_config


class TestToPeftConfig:
    def test_basic_conversion(self) -> None:
        cfg = LoraConfig(r=8, alpha=16, dropout=0.1, target_modules=["q_proj"], bias="none")
        peft_cfg = to_peft_config(cfg)
        assert peft_cfg.r == 8
        assert peft_cfg.lora_alpha == 16
        assert peft_cfg.lora_dropout == pytest.approx(0.1)
        assert set(peft_cfg.target_modules) == {"q_proj"}
        assert peft_cfg.bias == "none"
        assert peft_cfg.task_type == "CAUSAL_LM"

    def test_task_type_override(self) -> None:
        cfg = LoraConfig()
        peft_cfg = to_peft_config(cfg, task_type="FEATURE_EXTRACTION")
        assert peft_cfg.task_type == "FEATURE_EXTRACTION"

    def test_default_target_modules_for_attention(self) -> None:
        cfg = LoraConfig()
        peft_cfg = to_peft_config(cfg)
        assert set(peft_cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj"}

    def test_target_modules_accept_set_or_list(self) -> None:
        cfg = LoraConfig(target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        peft_cfg = to_peft_config(cfg)
        # PEFT internamente normaliza a set; aceptamos cualquier iterable.
        assert set(peft_cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj"}


class TestSummarize:
    def test_summary_keys(self) -> None:
        cfg = LoraConfig(r=32, alpha=64)
        summary = summarize(cfg)
        assert summary["r"] == 32
        assert summary["alpha"] == 64
        assert "target_modules" in summary
        assert summary["bias"] == "none"
