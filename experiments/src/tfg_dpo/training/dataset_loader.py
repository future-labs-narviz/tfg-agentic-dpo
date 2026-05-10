"""Carga y preparación de datasets de preferencias para los trainers DPO.

El módulo expone tres entradas:

* :func:`load_jsonl_dataset` — lee un fichero JSONL local generado por los
  scripts ``cli/build_*_dataset.py`` y devuelve un ``datasets.Dataset``.
* :func:`load_hub_dataset` — descarga un split desde HF Hub.
* :func:`prepare_dpo_dataset` — toma uno de los anteriores y lo proyecta a
  las tres columnas (``prompt``, ``chosen``, ``rejected``) que TRL
  ``DPOTrainer`` espera, descartando metadatos que no se usan.

Todos los imports pesados (``datasets``) se realizan perezosamente.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tfg_dpo.config.experiment import DataConfig
from tfg_dpo.utils.logging import get_logger

if TYPE_CHECKING:
    from datasets import Dataset

log = get_logger(__name__)

REQUIRED_COLUMNS = ("prompt", "chosen", "rejected")


def load_jsonl_dataset(path: str | Path) -> Dataset:
    """Carga un fichero JSONL como ``datasets.Dataset`` (split único)."""
    from datasets import load_dataset  # noqa: PLC0415

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        msg = f"JSONL no encontrado: {p}"
        raise FileNotFoundError(msg)
    log.info("dataset.load_jsonl", path=str(p))
    return load_dataset("json", data_files=str(p), split="train")


def load_hub_dataset(
    repo_id: str,
    *,
    split: str,
    streaming: bool = False,
) -> Dataset:
    """Carga un split desde HF Hub."""
    from datasets import load_dataset  # noqa: PLC0415

    log.info("dataset.load_hub", repo=repo_id, split=split, streaming=streaming)
    return load_dataset(repo_id, split=split, streaming=streaming)


def prepare_dpo_dataset(ds: Dataset, *, max_samples: int | None = None) -> Dataset:
    """Proyecta el dataset a las tres columnas que requiere TRL.

    Si las columnas ya existen, se devuelven tal cual; solo se aplican los
    filtros de tamaño y se descartan columnas extra.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in ds.column_names]
    if missing:
        msg = (
            f"El dataset no contiene las columnas requeridas por DPO: {missing}. "
            f"Columnas presentes: {ds.column_names}"
        )
        raise ValueError(msg)

    extras = [c for c in ds.column_names if c not in REQUIRED_COLUMNS]
    if extras:
        ds = ds.remove_columns(extras)

    if max_samples is not None and len(ds) > max_samples:
        ds = ds.select(range(max_samples))
        log.info("dataset.truncate", new_size=max_samples)

    log.info("dataset.ready", n=len(ds), columns=list(ds.column_names))
    return ds


def load_for_experiment(
    data_cfg: DataConfig,
    *,
    local_jsonl: str | Path | None = None,
) -> tuple[Dataset, Dataset]:
    """Carga el split de train + eval definidos por la configuración.

    Si se proporciona ``local_jsonl`` se utiliza ese fichero como train; el
    eval se intenta leer del Hub usando ``data_cfg.repo_id`` y
    ``data_cfg.split_eval``. Esta separación es útil durante iteración local
    sin tener que subir cada vez al Hub.
    """
    if local_jsonl is not None:
        train = load_jsonl_dataset(local_jsonl)
    else:
        train = load_hub_dataset(
            data_cfg.repo_id,
            split=data_cfg.split_train,
            streaming=data_cfg.streaming,
        )
    eval_ds = load_hub_dataset(
        data_cfg.repo_id,
        split=data_cfg.split_eval,
        streaming=data_cfg.streaming,
    )
    train = prepare_dpo_dataset(train, max_samples=data_cfg.max_train_samples)
    eval_ds = prepare_dpo_dataset(eval_ds, max_samples=data_cfg.max_eval_samples)
    return train, eval_ds
