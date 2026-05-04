"""Configuración por experimento: modelos Pydantic + carga desde YAML.

Cada experimento DPO se describe en un fichero YAML que se valida con
:class:`ExperimentConfig`. La validación es estricta: cualquier campo
desconocido produce un error, lo que evita configuraciones silenciosamente
incorrectas (por ejemplo, claves mal escritas).

Campos cubiertos:
  * ``name`` / ``description`` — metadatos del experimento.
  * ``modality`` — tipo de DPO (agentic, image, video, music, tts).
  * ``model`` — checkpoint base, dtype, atención, longitud de contexto.
  * ``lora`` — hiperparámetros LoRA.
  * ``data`` — repo HF del dataset y splits.
  * ``training`` — hiperparámetros DPO (β, lr, épocas, batch, warmup, etc.).
  * ``eval`` — métricas seleccionadas y tamaño del subset.
  * ``output`` — repo HF de checkpoints y nombre del run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Modality = Literal["agentic", "image", "video", "music", "tts"]
DType = Literal["bf16", "fp16", "fp8", "fp32"]
AttnImpl = Literal["eager", "sdpa", "flash_attention_2"]


class _StrictModel(BaseModel):
    """Base con validación estricta común a todas las configs."""

    model_config = ConfigDict(extra="forbid", frozen=False, str_strip_whitespace=True)


class ModelConfig(_StrictModel):
    """Modelo base sobre el que se ejecuta DPO."""

    repo_id: str = Field(description="Repo HF del modelo, p.ej. 'Qwen/Qwen3.6-27B-FP8'.")
    revision: str = Field(default="main", description="Branch o tag del repo HF.")
    dtype: DType = Field(default="bf16")
    attn_implementation: AttnImpl = Field(default="sdpa")
    max_seq_length: Annotated[int, Field(gt=0, le=131072)] = 8192
    trust_remote_code: bool = Field(default=False)


class LoraConfig(_StrictModel):
    """Hiperparámetros LoRA / PEFT."""

    r: Annotated[int, Field(gt=0, le=256)] = 16
    alpha: Annotated[int, Field(gt=0, le=256)] = 32
    dropout: Annotated[float, Field(ge=0.0, le=1.0)] = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    bias: Literal["none", "all", "lora_only"] = "none"


class DataConfig(_StrictModel):
    """Origen de datos del experimento."""

    repo_id: str = Field(description="Repo HF del dataset de preferencias.")
    split_train: str = Field(default="train")
    split_eval: str = Field(default="validation")
    max_train_samples: int | None = Field(default=None, ge=1)
    max_eval_samples: int | None = Field(default=None, ge=1)
    streaming: bool = Field(default=False)


class TrainingConfig(_StrictModel):
    """Hiperparámetros del DPOTrainer."""

    beta: Annotated[float, Field(gt=0.0)] = 0.1
    learning_rate: Annotated[float, Field(gt=0.0)] = 3e-6
    num_epochs: Annotated[int, Field(gt=0)] = 3
    per_device_train_batch_size: Annotated[int, Field(gt=0)] = 1
    gradient_accumulation_steps: Annotated[int, Field(gt=0)] = 16
    warmup_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.1
    weight_decay: Annotated[float, Field(ge=0.0)] = 0.0
    lr_scheduler_type: Literal["linear", "cosine", "constant"] = "cosine"
    max_grad_norm: Annotated[float, Field(gt=0.0)] = 1.0
    optim: Literal["adamw_torch", "adamw_torch_fused", "paged_adamw_8bit"] = "adamw_torch"
    save_steps: Annotated[int, Field(gt=0)] = 100
    eval_steps: Annotated[int, Field(gt=0)] = 100
    logging_steps: Annotated[int, Field(gt=0)] = 10
    seed: Annotated[int, Field(ge=0)] = 42


class EvalConfig(_StrictModel):
    """Configuración de la evaluación cuantitativa."""

    metrics: list[str] = Field(
        default_factory=lambda: ["tool_call_accuracy"],
        description="Métricas a calcular. Las disponibles dependen de la modalidad.",
    )
    n_samples: Annotated[int, Field(gt=0)] = 100
    batch_size: Annotated[int, Field(gt=0)] = 4


class OutputConfig(_StrictModel):
    """Destino de los artefactos generados (checkpoints, logs)."""

    run_name: str = Field(description="Identificador único del run.")
    push_to_hub: bool = Field(default=True)
    hub_repo_id: str | None = Field(default=None, description="Override del repo de modelos.")
    save_total_limit: Annotated[int, Field(gt=0)] = 3


class ExperimentConfig(_StrictModel):
    """Descripción completa de un experimento DPO."""

    name: str
    description: str = ""
    modality: Modality
    model: ModelConfig
    lora: LoraConfig = Field(default_factory=LoraConfig)
    data: DataConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    output: OutputConfig

    @model_validator(mode="after")
    def _check_modality_consistency(self) -> ExperimentConfig:
        """Comprueba coherencias entre modalidad e hiperparámetros típicos."""
        if self.modality in {"image", "video"} and self.training.beta < 100:
            msg = (
                f"Para modalidad {self.modality!r} se espera beta >> 1 "
                f"(Diffusion-DPO usa típicamente 1000-5000). Recibido: "
                f"{self.training.beta}"
            )
            raise ValueError(msg)
        if self.modality == "agentic" and self.training.beta > 1.0:
            msg = (
                f"Para modalidad 'agentic' se espera beta ∈ (0, 1]. Recibido: {self.training.beta}"
            )
            raise ValueError(msg)
        return self


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Carga y valida un ``ExperimentConfig`` desde un YAML.

    Lanza ``FileNotFoundError`` si el path no existe y
    ``pydantic.ValidationError`` si el YAML no cumple el esquema.
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        msg = f"Fichero de configuración no encontrado: {p}"
        raise FileNotFoundError(msg)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ExperimentConfig.model_validate(raw)
