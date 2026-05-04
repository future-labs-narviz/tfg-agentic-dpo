"""Esquemas Pydantic para los datasets de preferencias.

Cada par tiene id, prompt, modality, chosen/rejected (tool_calls + final_response),
preference_reason y metadata. Las trayectorias preferidas se generan a partir
de plantillas; las rechazadas aplicando mutations sobre las preferidas.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

class Modality(StrEnum):
    """Modalidad de la trayectoria/preferencia."""

    AGENTIC = "agentic"
    IMAGE = "image"
    VIDEO = "video"
    MUSIC = "music"
    TTS = "tts"


class TrajectoryStatus(StrEnum):
    """Estado final de una trayectoria agéntica."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class PreferenceReason(StrEnum):
    """Categoría que justifica por qué la rechazada es peor que la preferida.

    Las categorías están alineadas con los operadores de mutación implementados
    en :mod:`tfg_dpo.data.mutations`.
    """

    WRONG_TOOL = "wrong_tool"
    MISSING_ARG = "missing_arg"
    BAD_VALUE = "bad_value"
    REDUNDANT_CALL = "redundant_call"
    WRONG_ORDER = "wrong_order"
    OVER_ENGINEER = "over_engineer"
    WRONG_MODEL = "wrong_model"
    NO_RESPONSE = "no_response"
    HUMAN_PREFERENCE = "human_preference"
    PROSODY_OFF = "prosody_off"
    WRONG_LANGUAGE = "wrong_language"
    TEXT_DROP = "text_drop"


class _StrictModel(BaseModel):
    """Base con validación estricta y serialización determinista."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolCall(_StrictModel):
    """Una invocación individual a una herramienta dentro de una trayectoria."""

    tool_name: Annotated[str, Field(min_length=1)]
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    cost_usd: Annotated[float, Field(ge=0.0)] = 0.0
    latency_ms: Annotated[float, Field(ge=0.0)] = 0.0


class Trajectory(_StrictModel):
    """Secuencia ordenada de tool calls que un agente ejecuta para un prompt."""

    id: Annotated[str, Field(min_length=1)]
    prompt: Annotated[str, Field(min_length=1)]
    modality: Modality
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_response: str = ""
    status: TrajectoryStatus = TrajectoryStatus.SUCCESS
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(tc.cost_usd for tc in self.tool_calls), 4)

    @property
    def n_calls(self) -> int:
        return len(self.tool_calls)


class PreferencePair(_StrictModel):
    """Par (preferida, rechazada) que alimenta al DPOTrainer."""

    id: Annotated[str, Field(min_length=1)]
    prompt: Annotated[str, Field(min_length=1)]
    modality: Modality
    chosen: Trajectory
    rejected: Trajectory
    preference_reason: PreferenceReason
    seed: Annotated[int, Field(ge=0)] = 0
    generated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("rejected")
    @classmethod
    def _check_modalities_match(cls, v: Trajectory, info: Any) -> Trajectory:
        chosen = info.data.get("chosen")
        if chosen is not None and v.modality != chosen.modality:
            msg = (
                f"Las modalidades de chosen y rejected no coinciden: "
                f"{chosen.modality} vs {v.modality}"
            )
            raise ValueError(msg)
        return v

    @field_validator("rejected")
    @classmethod
    def _check_distinct(cls, v: Trajectory, info: Any) -> Trajectory:
        chosen = info.data.get("chosen")
        if chosen is not None and v == chosen:
            msg = "chosen y rejected son idénticas; el par no aporta señal de preferencia."
            raise ValueError(msg)
        return v

    def to_trl_dict(self) -> dict[str, str]:
        """Convierte el par al formato esperado por TRL ``DPOTrainer``.

        TRL espera tres claves: ``prompt``, ``chosen``, ``rejected``, todas en
        forma de string. Se serializan las trayectorias como JSON para el caso
        agéntico; para modalidades de generación pura se exportan los assets.
        """
        import json as _json  # noqa: PLC0415  — import local para test sin pyyaml

        return {
            "prompt": self.prompt,
            "chosen": _json.dumps(
                {"tool_calls": [tc.model_dump() for tc in self.chosen.tool_calls]},
                ensure_ascii=False,
            ),
            "rejected": _json.dumps(
                {"tool_calls": [tc.model_dump() for tc in self.rejected.tool_calls]},
                ensure_ascii=False,
            ),
        }
