"""Herramienta de generación de vídeo (Wan 2.2-T2V-A14B por defecto)."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tfg_dpo.tools.base import Tool, ToolResult
from tfg_dpo.tools.registry import register_tool


class VideoArgs(BaseModel):
    """Argumentos aceptados por :class:`VideoGenerationTool`."""

    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str, Field(min_length=10, max_length=1000)]
    duration_s: Annotated[float, Field(ge=1.0, le=30.0)] = 5.0
    fps: Annotated[int, Field(ge=12, le=30)] = 24
    width: Annotated[int, Field(ge=256, le=1920, multiple_of=8)] = 480
    height: Annotated[int, Field(ge=256, le=1080, multiple_of=8)] = 480
    negative_prompt: str | None = Field(default=None, max_length=500)
    num_inference_steps: Annotated[int, Field(ge=10, le=200)] = 50
    guidance_scale: Annotated[float, Field(ge=1.0, le=20.0)] = 5.0
    seed: Annotated[int, Field(ge=0)] = 0
    model_repo: Literal[
        "Wan-AI/Wan2.2-T2V-A14B",
        "Wan-AI/Wan2.2-I2V-A14B",
        "Wan-AI/Wan2.2-TI2V-5B",
        "Wan-AI/Wan2.2-S2V-14B",
    ] = "Wan-AI/Wan2.2-T2V-A14B"


@register_tool
class VideoGenerationTool(Tool[VideoArgs]):
    """Genera un clip de vídeo a partir de una descripción textual.

    En la fase actual la ejecución está simulada de forma determinística para
    permitir la generación reproducible de datasets de preferencias. La
    integración real con el backend Wan 2.2 se activa cuando el paquete se
    instala con ``--extra training``.
    """

    name = "generate_video"
    modality = "video"
    Args = VideoArgs
    estimated_cost_usd = 0.50
    description = (
        "Generate a short video clip from a natural language prompt using a "
        "text-to-video diffusion model (Wan 2.2 family). Supports control over "
        "duration, frame rate, resolution and sampling parameters."
    )

    def run(self, args: VideoArgs) -> ToolResult:
        asset_id = _stable_hash("video", args.model_dump())
        n_frames = int(args.duration_s * args.fps)
        return ToolResult(
            tool_name=self.name,
            success=True,
            output={
                "asset_id": asset_id,
                "uri": f"hf-asset://video/{asset_id}.mp4",
                "format": "mp4",
                "duration_s": args.duration_s,
                "fps": args.fps,
                "n_frames": n_frames,
                "resolution": f"{args.width}x{args.height}",
                "model_repo": args.model_repo,
            },
            cost_usd=self.estimated_cost_usd,
        )


def _stable_hash(prefix: str, payload: dict[str, Any]) -> str:
    raw = prefix + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
