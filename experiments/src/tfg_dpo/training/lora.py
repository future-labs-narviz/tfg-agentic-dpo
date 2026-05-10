"""Conversión de :class:`tfg_dpo.config.LoraConfig` a ``peft.LoraConfig``.

PEFT define su propia ``LoraConfig`` como dataclass; aquí se realiza la
traducción de campos para mantener nuestro Pydantic ``LoraConfig`` como
fuente única de verdad sin acoplar el resto del código a PEFT.

El import de PEFT es perezoso: el paquete core no depende de él, solo se
carga al construir realmente la configuración para un trainer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tfg_dpo.config.experiment import LoraConfig

if TYPE_CHECKING:
    from peft import LoraConfig as PeftLoraConfig


def to_peft_config(cfg: LoraConfig, *, task_type: str = "CAUSAL_LM") -> PeftLoraConfig:
    """Construye una ``peft.LoraConfig`` equivalente a la nuestra.

    Args:
        cfg: configuración Pydantic validada.
        task_type: tipo de tarea PEFT. Para LLMs ``CAUSAL_LM``; para
            difusión, ``FEATURE_EXTRACTION`` (PEFT no tiene una etiqueta
            específica para diffusers).

    Returns:
        Instancia de :class:`peft.LoraConfig` lista para inyectar en
        ``DPOTrainer(peft_config=...)``.
    """
    from peft import LoraConfig as PeftLoraConfig  # noqa: PLC0415

    return PeftLoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias=cfg.bias,
        target_modules=list(cfg.target_modules),
        task_type=task_type,
    )


def summarize(cfg: LoraConfig) -> dict[str, Any]:
    """Devuelve un resumen serializable del LoRA config (para logs/reports)."""
    return {
        "r": cfg.r,
        "alpha": cfg.alpha,
        "dropout": cfg.dropout,
        "target_modules": list(cfg.target_modules),
        "bias": cfg.bias,
    }
