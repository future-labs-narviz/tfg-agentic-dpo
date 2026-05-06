"""Loader y conversor del dataset Pick-a-Pic v2 a pares de preferencia.

Pick-a-Pic v2 (Kirstain et al., 2023) es un dataset de preferencias humanas
sobre imágenes generadas por modelos de difusión. Cada registro contiene un
prompt, dos imágenes y una etiqueta humana indicando cuál se prefiere.

Para Diffusion-DPO sobre ERNIE-Image:

* Se usa la variante ``yuvalkirstain/pickapic_v2_no_images`` (~50 MB) que
  contiene únicamente metadatos y URLs, evitando la descarga de los 120 GB
  del dataset completo durante el filtrado.
* Solo se conservan los pares con etiqueta humana inequívoca
  (``label_0 ∈ {0, 1}`` y ``label_1`` complementaria).
* Se aplica un filtro adicional opcional sobre el margen de score.
* La salida es una lista de :class:`PreferencePair` con
  ``modality=Modality.IMAGE`` y ``preference_reason=HUMAN_PREFERENCE``.

El loader expone dos rutas de datos:

* :meth:`PickAPicLoader.from_hf_hub` — carga real desde HF Hub vía la
  biblioteca ``datasets``. Solo se importa perezosamente.
* :meth:`PickAPicLoader.from_records` — pipeline en memoria para tests u
  otros orígenes que ya proporcionen los registros.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)
from tfg_dpo.utils.logging import get_logger

if TYPE_CHECKING:
    from datasets import Dataset, IterableDataset

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PickAPicSample:
    """Registro normalizado extraído de Pick-a-Pic v2."""

    prompt: str
    chosen_uri: str
    rejected_uri: str
    score_margin: float
    chosen_uid: str = ""
    rejected_uid: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PickAPicConfig:
    """Configuración del loader."""

    repo_id: str = "yuvalkirstain/pickapic_v2_no_images"
    split: str = "train"
    streaming: bool = True
    max_samples: int | None = 10_000
    min_score_margin: float = 1.0
    drop_ties: bool = True

    # Mapeo de campos del dataset → campos canónicos. Permite alinearse con
    # variantes del schema sin tocar la lógica de extracción.
    field_caption: str = "caption"
    field_label_0: str = "label_0"
    field_label_1: str = "label_1"
    field_url_0: str = "jpg_0_url"
    field_url_1: str = "jpg_1_url"
    field_uid_0: str = "image_0_uid"
    field_uid_1: str = "image_1_uid"
    field_score_0: str = "image_0_score"
    field_score_1: str = "image_1_score"


class PickAPicLoader:
    """Loader principal para Pick-a-Pic v2."""

    def __init__(self, config: PickAPicConfig | None = None) -> None:
        self.config = config or PickAPicConfig()

    def from_records(self, records: Iterable[dict[str, Any]]) -> Iterator[PickAPicSample]:
        """Convierte un iterable de records en :class:`PickAPicSample`.

        Aplica los filtros de margen y empate definidos en :attr:`config`.
        """
        cfg = self.config
        accepted = 0
        for record in records:
            sample = self._extract(record)
            if sample is None:
                continue
            if cfg.drop_ties and sample.score_margin <= 0.0:
                continue
            if abs(sample.score_margin) < cfg.min_score_margin:
                continue
            yield sample
            accepted += 1
            if cfg.max_samples is not None and accepted >= cfg.max_samples:
                break

    def from_hf_hub(self) -> Iterator[PickAPicSample]:
        """Carga el dataset real desde HF Hub y lo procesa con :meth:`from_records`."""
        ds = self._load_dataset()
        return self.from_records(_iter_dataset(ds))

    def _extract(self, record: dict[str, Any]) -> PickAPicSample | None:
        cfg = self.config
        label_0 = record.get(cfg.field_label_0)
        label_1 = record.get(cfg.field_label_1)
        if label_0 is None or label_1 is None:
            return None
        # Pick-a-Pic codifica preferencia humana como one-hot.
        # Aceptamos también formato ``label ∈ {0.0, 0.5, 1.0}`` típico.
        if label_0 == label_1:
            return None
        chosen_idx = 0 if float(label_0) > float(label_1) else 1

        url_chosen = record.get(cfg.field_url_0 if chosen_idx == 0 else cfg.field_url_1)
        url_rejected = record.get(cfg.field_url_1 if chosen_idx == 0 else cfg.field_url_0)
        if not url_chosen or not url_rejected:
            return None

        score_chosen = float(
            record.get(cfg.field_score_0 if chosen_idx == 0 else cfg.field_score_1, 0.0)
        )
        score_rejected = float(
            record.get(cfg.field_score_1 if chosen_idx == 0 else cfg.field_score_0, 0.0)
        )
        margin = score_chosen - score_rejected

        return PickAPicSample(
            prompt=str(record[cfg.field_caption]),
            chosen_uri=str(url_chosen),
            rejected_uri=str(url_rejected),
            score_margin=margin,
            chosen_uid=str(record.get(cfg.field_uid_0 if chosen_idx == 0 else cfg.field_uid_1, "")),
            rejected_uid=str(
                record.get(cfg.field_uid_1 if chosen_idx == 0 else cfg.field_uid_0, "")
            ),
        )

    def _load_dataset(self) -> Dataset | IterableDataset:
        from datasets import load_dataset  # noqa: PLC0415

        log.info(
            "pickapic.load",
            repo=self.config.repo_id,
            split=self.config.split,
            streaming=self.config.streaming,
        )
        return load_dataset(
            self.config.repo_id,
            split=self.config.split,
            streaming=self.config.streaming,
        )


def _iter_dataset(ds: Dataset | IterableDataset) -> Iterator[dict[str, Any]]:
    """Itera sobre un Dataset o IterableDataset devolviendo dicts."""
    yield from ds


def sample_to_pair(sample: PickAPicSample, idx: int) -> PreferencePair:
    """Convierte un :class:`PickAPicSample` en :class:`PreferencePair`."""
    chosen = _build_image_trajectory(
        sample.prompt,
        uri=sample.chosen_uri,
        uid=sample.chosen_uid,
        idx=idx,
        side="chosen",
    )
    rejected = _build_image_trajectory(
        sample.prompt,
        uri=sample.rejected_uri,
        uid=sample.rejected_uid,
        idx=idx,
        side="rejected",
    )
    return PreferencePair(
        id=f"pickapic_{idx:06d}",
        prompt=sample.prompt,
        modality=Modality.IMAGE,
        chosen=chosen,
        rejected=rejected,
        preference_reason=PreferenceReason.HUMAN_PREFERENCE,
        seed=idx,
        metadata={
            "source": "pickapic_v2",
            "score_margin": round(sample.score_margin, 4),
        },
    )


def _build_image_trajectory(
    prompt: str,
    *,
    uri: str,
    uid: str,
    idx: int,
    side: str,
) -> Trajectory:
    return Trajectory(
        id=f"pickapic_{idx:06d}_{side}",
        prompt=prompt,
        modality=Modality.IMAGE,
        tool_calls=[
            ToolCall(
                tool_name="generate_image",
                arguments={"prompt": prompt},
                output={"uri": uri, "uid": uid, "from_dataset": "pickapic_v2"},
                cost_usd=0.02,
            ),
        ],
        final_response=f"Image: {uri}",
        status=TrajectoryStatus.SUCCESS,
        metadata={"side": side, "uid": uid},
    )


def build_pickapic_pairs(
    config: PickAPicConfig | None = None,
    *,
    records: Iterable[dict[str, Any]] | None = None,
) -> list[PreferencePair]:
    """Construye la lista de pares desde HF Hub (por defecto) o desde records.

    Si ``records`` se proporciona, se usan en lugar de la descarga real del Hub
    (útil en tests). En cualquier caso se aplican los filtros declarados en
    :class:`PickAPicConfig`.
    """
    loader = PickAPicLoader(config)
    iterator = loader.from_records(records) if records is not None else loader.from_hf_hub()
    return [sample_to_pair(sample, i) for i, sample in enumerate(iterator)]
