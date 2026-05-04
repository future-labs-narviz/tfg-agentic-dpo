"""Herramienta de generación musical (ACE-Step v1.5 por defecto)."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tfg_dpo.tools.base import Tool, ToolResult
from tfg_dpo.tools.registry import register_tool


class MusicArgs(BaseModel):
    """Argumentos aceptados por :class:`MusicGenerationTool`."""

    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str, Field(min_length=5, max_length=500)]
    duration_s: Annotated[float, Field(ge=5.0, le=240.0)] = 30.0
    tempo_bpm: Annotated[int, Field(ge=40, le=240)] | None = None
    key: str | None = Field(default=None, max_length=10)
    instrumental_only: bool = Field(default=True)
    sample_rate: Literal[16000, 24000, 44100, 48000] = 44100
    seed: Annotated[int, Field(ge=0)] = 0
    model_repo: Literal["ACE-Step/Ace-Step1.5", "facebook/musicgen-large"] = "ACE-Step/Ace-Step1.5"


@register_tool
class MusicGenerationTool(Tool[MusicArgs]):
    """Genera una pieza musical a partir de una descripción textual.

    Utiliza por defecto ACE-Step v1.5 (febrero 2026, Apache 2.0) con su
    arquitectura híbrida LM + DiT que permite control fino de tempo y tonalidad.
    """

    name = "generate_music"
    modality = "music"
    Args = MusicArgs
    estimated_cost_usd = 0.10
    description = (
        "Generate a music clip from a natural language prompt using a "
        "text-to-music model. Optionally accepts tempo and key constraints."
    )

    def run(self, args: MusicArgs) -> ToolResult:
        asset_id = _stable_hash("music", args.model_dump())
        return ToolResult(
            tool_name=self.name,
            success=True,
            output={
                "asset_id": asset_id,
                "uri": f"hf-asset://music/{asset_id}.flac",
                "format": "flac",
                "duration_s": args.duration_s,
                "sample_rate": args.sample_rate,
                "model_repo": args.model_repo,
            },
            cost_usd=self.estimated_cost_usd,
        )


def _stable_hash(prefix: str, payload: dict[str, Any]) -> str:
    raw = prefix + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
