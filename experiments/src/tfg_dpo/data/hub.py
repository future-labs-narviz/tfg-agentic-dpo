"""Subida y descarga de datasets de preferencias en Hugging Face Hub.

Wrappers delgados sobre :mod:`huggingface_hub` y :mod:`datasets`. Mantienen las
dependencias pesadas (``datasets``) opcionales para los tests unitarios: las
funciones de subida se importan perezosamente.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tfg_dpo.data.schemas import PreferencePair
from tfg_dpo.utils.logging import get_logger

if TYPE_CHECKING:
    from datasets import Dataset

log = get_logger(__name__)


def pairs_to_records(pairs: Iterable[PreferencePair]) -> list[dict[str, Any]]:
    """Serializa los pares a una lista de dicts JSON-serializables.

    El esquema sigue el formato preferido por TRL DPOTrainer: ``prompt``,
    ``chosen``, ``rejected`` (los dos últimos como cadenas JSON con la
    secuencia de tool calls), más metadatos para trazabilidad.
    """
    records: list[dict[str, Any]] = []
    for pair in pairs:
        trl_dict = pair.to_trl_dict()
        records.append(
            {
                **trl_dict,
                "id": pair.id,
                "modality": pair.modality.value,
                "preference_reason": pair.preference_reason.value,
                "seed": pair.seed,
                "generated_at": pair.generated_at.isoformat(),
                "metadata": json.dumps(pair.metadata, ensure_ascii=False),
            },
        )
    return records


def write_jsonl(pairs: Iterable[PreferencePair], path: str | Path) -> Path:
    """Escribe los pares en disco como JSONL (una línea = un par)."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    records = pairs_to_records(pairs)
    with out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    log.info("dataset.written", path=str(out), n=len(records))
    return out


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Lee un fichero JSONL devolviendo la lista de dicts."""
    p = Path(path).expanduser().resolve()
    with p.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def to_hf_dataset(pairs: Iterable[PreferencePair]) -> Dataset:
    """Convierte los pares a un ``datasets.Dataset`` (carga perezosa de la lib)."""
    from datasets import Dataset  # noqa: PLC0415

    return Dataset.from_list(pairs_to_records(pairs))


def push_to_hub(
    pairs: Iterable[PreferencePair],
    repo_id: str,
    *,
    token: str,
    private: bool = True,
    commit_message: str = "Upload preference pairs",
    split: str = "train",
) -> str:
    """Sube los pares a un repositorio de tipo dataset en HF Hub.

    Args:
        pairs: iterable de :class:`PreferencePair`.
        repo_id: identificador ``usuario/nombre`` del repo.
        token: token HF con permisos de escritura.
        private: si el repo creado debe ser privado (no afecta a repos existentes).
        commit_message: mensaje del commit en el dataset card.
        split: nombre del split (``train`` por defecto).

    Returns:
        URL del dataset publicado en HF Hub.
    """
    from huggingface_hub import HfApi  # noqa: PLC0415

    ds = to_hf_dataset(pairs)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    ds.push_to_hub(
        repo_id=repo_id,
        token=token,
        commit_message=commit_message,
        split=split,
        private=private,
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    log.info("dataset.pushed", repo_id=repo_id, n=len(ds), url=url)
    return url
