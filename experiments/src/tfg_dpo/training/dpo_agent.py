"""Wrapper de entrenamiento DPO agéntico sobre Qwen3.6-27B-FP8.

El módulo organiza el flujo en tres pasos puros y testeables:

1. :func:`build_dpo_config` — construye la ``trl.DPOConfig`` desde la
   :class:`tfg_dpo.config.ExperimentConfig`. Operación pura, sin red.
2. :func:`load_model_and_tokenizer` — descarga el modelo y el tokenizer
   desde HF Hub, opcionalmente con cuantización 8/4-bit.
3. :func:`run_dpo_training` — orquestación end-to-end: carga datos, construye
   el trainer, ejecuta ``train()`` y devuelve un resumen.

Los imports pesados (``torch``, ``transformers``, ``trl``) se hacen
perezosamente para que las funciones puras (paso 1) sean testeables sin
extras de training instalados.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tfg_dpo.config.experiment import ExperimentConfig
from tfg_dpo.training.callbacks import make_structured_callback
from tfg_dpo.training.dataset_loader import load_for_experiment
from tfg_dpo.training.lora import to_peft_config
from tfg_dpo.utils.logging import get_logger
from tfg_dpo.utils.paths import ensure_dir
from tfg_dpo.utils.seeds import seed_everything

if TYPE_CHECKING:
    from trl import DPOConfig  # type: ignore[attr-defined]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    """Resumen serializable devuelto al final del entrenamiento."""

    run_name: str
    output_dir: Path
    train_runtime_s: float
    train_samples_per_second: float
    final_loss: float | None
    pushed_repo: str | None


def build_dpo_config(
    cfg: ExperimentConfig,
    *,
    output_dir: Path,
    push_to_hub: bool | None = None,
    hub_repo: str | None = None,
    hub_token: str | None = None,
    report_to: str | None = "none",
) -> DPOConfig:
    """Traduce la configuración del experimento a ``trl.DPOConfig``.

    Args:
        cfg: configuración del experimento, validada por Pydantic.
        output_dir: directorio donde se guardan checkpoints y logs.
        push_to_hub: override del flag declarado en ``cfg.output``.
        hub_repo: repositorio HF Hub destino (override del config).
        hub_token: token con permiso de escritura en el repo destino.
        report_to: ``none``/``tensorboard``/``wandb``/``trackio``.
    """
    from trl import DPOConfig as _DPOConfig  # type: ignore[attr-defined] # noqa: PLC0415

    push = cfg.output.push_to_hub if push_to_hub is None else push_to_hub
    repo = hub_repo or cfg.output.hub_repo_id
    if push and not repo:
        msg = "push_to_hub habilitado pero falta hub_repo_id en la configuración."
        raise ValueError(msg)

    return _DPOConfig(
        output_dir=str(output_dir),
        beta=cfg.training.beta,
        learning_rate=cfg.training.learning_rate,
        num_train_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        max_grad_norm=cfg.training.max_grad_norm,
        optim=cfg.training.optim,
        save_steps=cfg.training.save_steps,
        eval_steps=cfg.training.eval_steps,
        logging_steps=cfg.training.logging_steps,
        seed=cfg.training.seed,
        save_total_limit=cfg.output.save_total_limit,
        push_to_hub=push,
        hub_model_id=repo,
        hub_token=hub_token,
        hub_private_repo=True,
        report_to=report_to,
        run_name=cfg.output.run_name,
        bf16=cfg.model.dtype == "bf16",
        fp16=cfg.model.dtype == "fp16",
        remove_unused_columns=False,
    )


def load_model_and_tokenizer(
    cfg: ExperimentConfig,
    *,
    device_map: str | None = "auto",
    quantization: str | None = None,
) -> tuple[Any, Any]:
    """Descarga el modelo y el tokenizer del Hub.

    Args:
        cfg: configuración del experimento.
        device_map: mapeo a dispositivos para grandes modelos
            (``auto``/``balanced``/``sequential`` o ``None``).
        quantization: ``None`` / ``"8bit"`` / ``"4bit"`` (requiere
            bitsandbytes en Linux).
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "fp8": torch.float8_e4m3fn,
    }
    torch_dtype = dtype_map.get(cfg.model.dtype, torch.bfloat16)

    quantization_config: Any = None
    if quantization in {"8bit", "4bit"}:
        from transformers import BitsAndBytesConfig  # noqa: PLC0415

        quantization_config = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_8bit=quantization == "8bit",
            load_in_4bit=quantization == "4bit",
            bnb_4bit_compute_dtype=torch_dtype,
        )

    log.info(
        "model.load",
        repo=cfg.model.repo_id,
        revision=cfg.model.revision,
        dtype=cfg.model.dtype,
        attn=cfg.model.attn_implementation,
        quantization=quantization,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.repo_id,
        revision=cfg.model.revision,
        torch_dtype=torch_dtype,
        attn_implementation=cfg.model.attn_implementation,
        device_map=device_map,
        quantization_config=quantization_config,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.repo_id,
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def run_dpo_training(
    cfg: ExperimentConfig,
    *,
    output_dir: Path,
    local_jsonl: str | Path | None = None,
    hub_token: str | None = None,
    quantization: str | None = None,
    report_to: str | None = "none",
) -> TrainingSummary:
    """Ejecuta el ciclo completo de entrenamiento DPO agéntico.

    Devuelve un :class:`TrainingSummary` con las métricas finales y la URL
    del repositorio HF Hub (si ``push_to_hub`` está activado).
    """
    from trl import DPOTrainer  # type: ignore[attr-defined] # noqa: PLC0415

    seed_everything(cfg.training.seed)
    output_path = ensure_dir(output_dir)

    train_ds, eval_ds = load_for_experiment(cfg.data, local_jsonl=local_jsonl)

    dpo_config = build_dpo_config(
        cfg,
        output_dir=output_path,
        hub_token=hub_token,
        report_to=report_to,
    )
    peft_config = to_peft_config(cfg.lora)
    callback = make_structured_callback(run_name=cfg.output.run_name, modality=cfg.modality)

    model, tokenizer = load_model_and_tokenizer(cfg, quantization=quantization)
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[callback],
    )

    log.info("training.start", run=cfg.output.run_name, n_train=len(train_ds), n_eval=len(eval_ds))
    train_result = trainer.train()

    pushed: str | None = None
    if dpo_config.push_to_hub:
        trainer.push_to_hub(commit_message=f"Final checkpoint for {cfg.output.run_name}")
        pushed = dpo_config.hub_model_id

    metrics = train_result.metrics
    return TrainingSummary(
        run_name=cfg.output.run_name,
        output_dir=output_path,
        train_runtime_s=float(metrics.get("train_runtime", 0.0)),
        train_samples_per_second=float(metrics.get("train_samples_per_second", 0.0)),
        final_loss=metrics.get("train_loss"),
        pushed_repo=pushed,
    )
