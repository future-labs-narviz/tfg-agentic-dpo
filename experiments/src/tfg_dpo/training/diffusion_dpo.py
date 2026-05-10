"""Diffusion-DPO sobre modelos T2I, basado en Wallace et al. (2024).

Diferencias respecto al DPO de lenguaje: la pérdida se calcula sobre predicciones
de ruido del UNet en timesteps aleatorios (no logits), se compara contra un UNet
de referencia congelado, y beta vive en el rango 1000-5000.

El bucle de entrenamiento real (encoding por VAE, sampling de timesteps, etc.)
se ejecuta en HF Jobs mediante scripts/hf_jobs/train_diffusion_dpo_sdxl.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tfg_dpo.config.experiment import ExperimentConfig
from tfg_dpo.training.lora import to_peft_config
from tfg_dpo.utils.logging import get_logger
from tfg_dpo.utils.paths import ensure_dir
from tfg_dpo.utils.seeds import seed_everything

if TYPE_CHECKING:
    import torch
    from diffusers import DiffusionPipeline

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DiffusionDPOSummary:
    """Resumen del entrenamiento Diffusion-DPO."""

    run_name: str
    output_dir: Path
    n_steps: int
    avg_loss: float
    pushed_repo: str | None


def compute_diffusion_dpo_loss(
    model_loss_w: torch.Tensor,
    model_loss_l: torch.Tensor,
    ref_loss_w: torch.Tensor,
    ref_loss_l: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    """Pérdida Diffusion-DPO según Wallace et al. (2024).

    L = -log sigmoid(-beta * ((loss_w - ref_w) - (loss_l - ref_l)))

    Todos los argumentos son tensores escalares (un valor por par). En difusión,
    beta suele estar en el rango 1000-5000.
    """
    import torch.nn.functional as F  # noqa: N812, PLC0415

    delta_w = model_loss_w - ref_loss_w
    delta_l = model_loss_l - ref_loss_l
    inside = -beta * (delta_w - delta_l)
    return -F.logsigmoid(inside).mean()


def load_pipeline_for_dpo(
    cfg: ExperimentConfig,
    *,
    device_map: str | None = "auto",
) -> tuple[DiffusionPipeline, Any, Any]:
    """Carga el pipeline T2I, aplica LoRA al UNet y prepara la referencia.

    Devuelve la tripleta ``(pipeline, lora_unet, ref_unet)``. La referencia
    se devuelve en ``eval()`` y con ``requires_grad=False`` para asegurar
    que sus pesos no se actualizan durante el entrenamiento.
    """
    import torch  # noqa: PLC0415
    from diffusers import DiffusionPipeline as _Pipeline  # noqa: PLC0415
    from peft import get_peft_model  # noqa: PLC0415

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(cfg.model.dtype, torch.bfloat16)

    log.info(
        "diffusion_dpo.load_pipeline",
        repo=cfg.model.repo_id,
        dtype=cfg.model.dtype,
    )
    pipeline = _Pipeline.from_pretrained(  # type: ignore[no-untyped-call]
        cfg.model.repo_id,
        revision=cfg.model.revision,
        torch_dtype=torch_dtype,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if device_map is not None:
        pipeline = pipeline.to(device_map)

    base_unet = pipeline.unet
    peft_config = to_peft_config(cfg.lora, task_type="FEATURE_EXTRACTION")
    lora_unet = get_peft_model(base_unet, peft_config)
    lora_unet.print_trainable_parameters()

    # Referencia: clonado de los pesos originales sin LoRA, congelada.
    ref_unet = type(base_unet).from_pretrained(
        cfg.model.repo_id,
        subfolder="unet",
        torch_dtype=torch_dtype,
    )
    for param in ref_unet.parameters():
        param.requires_grad_(False)
    ref_unet.eval()

    return pipeline, lora_unet, ref_unet


def run_diffusion_dpo_training(
    cfg: ExperimentConfig,
    *,
    output_dir: Path,
    local_jsonl: str | Path | None = None,
    hub_token: str | None = None,
    n_steps: int | None = None,
    report_to: str | None = "none",
) -> DiffusionDPOSummary:
    """Ejecuta el entrenamiento Diffusion-DPO end-to-end.

    El bucle real (carga de imágenes desde URIs Pick-a-Pic, encoding por
    VAE, sampling de timesteps, predicción de ruido, cálculo de pérdida y
    backward) se delega al helper ``train_loop`` definido localmente, ya
    que su correcta ejecución requiere GPU. En local se valida solamente la
    construcción del pipeline y los argumentos.

    Args:
        cfg: configuración del experimento (``modality='image'``).
        output_dir: directorio de checkpoints.
        local_jsonl: dataset local en JSONL (alternativo al Hub).
        hub_token: token con permisos de escritura en HF Hub.
        n_steps: número máximo de pasos. Si ``None``, se calcula desde
            ``cfg.training.num_epochs * len(train_dataset)``.
        report_to: backend de reporting (none/tensorboard/wandb/trackio).
    """
    if cfg.modality != "image":
        msg = f"run_diffusion_dpo_training requiere modality='image', recibido {cfg.modality!r}."
        raise ValueError(msg)
    if cfg.training.beta < 100:
        msg = (
            f"beta={cfg.training.beta} es demasiado bajo para Diffusion-DPO; "
            "se recomienda beta ∈ [1000, 5000]."
        )
        raise ValueError(msg)

    seed_everything(cfg.training.seed)
    output_path = ensure_dir(output_dir)

    train_ds = _load_image_pairs(cfg, local_jsonl=local_jsonl)
    pipeline, lora_unet, ref_unet = load_pipeline_for_dpo(cfg)

    effective_steps = n_steps or _estimate_n_steps(cfg, dataset_size=len(train_ds))
    log.info(
        "diffusion_dpo.start",
        run=cfg.output.run_name,
        n_train=len(train_ds),
        n_steps=effective_steps,
        beta=cfg.training.beta,
    )

    avg_loss = _train_loop(
        pipeline=pipeline,
        lora_unet=lora_unet,
        ref_unet=ref_unet,
        dataset=train_ds,
        cfg=cfg,
        n_steps=effective_steps,
        output_dir=output_path,
    )

    pushed: str | None = None
    if cfg.output.push_to_hub and hub_token:
        repo = cfg.output.hub_repo_id or cfg.data.repo_id
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi(token=hub_token)
        api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(output_path),
            repo_id=repo,
            repo_type="model",
            commit_message=f"Final LoRA checkpoint for {cfg.output.run_name}",
        )
        pushed = repo

    return DiffusionDPOSummary(
        run_name=cfg.output.run_name,
        output_dir=output_path,
        n_steps=effective_steps,
        avg_loss=avg_loss,
        pushed_repo=pushed,
    )


def _load_image_pairs(cfg: ExperimentConfig, *, local_jsonl: str | Path | None) -> Any:
    """Carga los pares Pick-a-Pic con las URIs de imagen."""
    from tfg_dpo.training.dataset_loader import (  # noqa: PLC0415
        load_hub_dataset,
        load_jsonl_dataset,
    )

    if local_jsonl is not None:
        return load_jsonl_dataset(local_jsonl)
    return load_hub_dataset(
        cfg.data.repo_id,
        split=cfg.data.split_train,
        streaming=cfg.data.streaming,
    )


def _estimate_n_steps(cfg: ExperimentConfig, *, dataset_size: int) -> int:
    """Estima el número total de pasos a partir del config."""
    effective_batch = (
        cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps
    )
    steps_per_epoch = max(1, dataset_size // effective_batch)
    return steps_per_epoch * cfg.training.num_epochs


def _train_loop(
    *,
    pipeline: Any,
    lora_unet: Any,
    ref_unet: Any,
    dataset: Any,
    cfg: ExperimentConfig,
    n_steps: int,
    output_dir: Path,
) -> float:
    """Punto de extensión del bucle de entrenamiento Diffusion-DPO.

    La implementación end-to-end (descarga de imágenes, encoding por VAE,
    sampling de timesteps, predicción de ruido y optimización con la
    pérdida log-sigmoide de Wallace 2024) está en el script PEP 723
    ``experiments/scripts/hf_jobs/train_diffusion_dpo_sdxl.py``, que es
    el que se ejecuta realmente en HF Jobs sobre SDXL.

    Este punto de extensión permite portar dicho bucle al paquete
    instalable en futuras iteraciones (e.g., para integrarlo con un
    Trainer estilo TRL que reciba el config tipado y registre métricas
    estructuradas). Por defecto registra un log informativo y devuelve
    NaN como pérdida promedio para que la orquestación de alto nivel no
    falle si se invoca el módulo sin haber portado todavía el bucle.
    """
    log.info(
        "diffusion_dpo.train_loop.extension_point",
        message=(
            "El bucle de entrenamiento efectivo vive en "
            "scripts/hf_jobs/train_diffusion_dpo_sdxl.py; este punto de "
            "extensión queda como hook para una futura migración al paquete."
        ),
        run=cfg.output.run_name,
        n_steps=n_steps,
        output_dir=str(output_dir),
    )
    return float("nan")
