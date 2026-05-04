"""Herramienta de generación de efectos sonoros (TangoFlux + HunyuanVideo-Foley)."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tfg_dpo.tools.base import Tool, ToolResult
from tfg_dpo.tools.registry import register_tool


class SFXArgs(BaseModel):
    """Argumentos aceptados por :class:`SoundEffectsTool`."""

    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str, Field(min_length=3, max_length=300)]
    duration_s: Annotated[float, Field(ge=0.5, le=30.0)] = 5.0
    source_video_uri: str | None = Field(
        default=None,
        description="URI de un asset de vídeo previo para generación tipo foley.",
    )
    sample_rate: Literal[16000, 24000, 44100, 48000] = 44100
    seed: Annotated[int, Field(ge=0)] = 0
    model_repo: Literal[
        "declare-lab/TangoFlux",
        "tencent/HunyuanVideo-Foley",
    ] = "declare-lab/TangoFlux"


@register_tool
class SoundEffectsTool(Tool[SFXArgs]):
    """Genera un efecto de sonido a partir de un prompt textual.

    Si se proporciona ``source_video_uri`` la herramienta se enruta hacia
    HunyuanVideo-Foley (síntesis foley alineada al vídeo). En caso contrario
    utiliza TangoFlux entrenado con CRPO.
    """

    name = "generate_sfx"
    modality = "sfx"
    Args = SFXArgs
    estimated_cost_usd = 0.05
    description = (
        "Generate a sound effect from a text prompt. If a source video URI is "
        "provided, the model produces foley-style audio aligned to the video; "
        "otherwise it generates a free-standing SFX clip."
    )

    def run(self, args: SFXArgs) -> ToolResult:
        if args.source_video_uri is not None:
            effective_repo = "tencent/HunyuanVideo-Foley"
        else:
            effective_repo = args.model_repo

        asset_id = _stable_hash("sfx", args.model_dump())
        return ToolResult(
            tool_name=self.name,
            success=True,
            output={
                "asset_id": asset_id,
                "uri": f"hf-asset://sfx/{asset_id}.flac",
                "format": "flac",
                "duration_s": args.duration_s,
                "sample_rate": args.sample_rate,
                "is_foley": args.source_video_uri is not None,
                "model_repo": effective_repo,
            },
            cost_usd=self.estimated_cost_usd,
        )


def _stable_hash(prefix: str, payload: dict[str, Any]) -> str:
    raw = prefix + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
