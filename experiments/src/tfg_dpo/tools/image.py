"""Herramienta de generación de imagen (ERNIE-Image por defecto)."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tfg_dpo.tools.base import Tool, ToolResult
from tfg_dpo.tools.registry import register_tool


class ImageArgs(BaseModel):
    """Argumentos aceptados por :class:`ImageGenerationTool`."""

    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str, Field(min_length=5, max_length=1000)]
    negative_prompt: str | None = Field(default=None, max_length=500)
    width: Annotated[int, Field(ge=256, le=2048, multiple_of=8)] = 1024
    height: Annotated[int, Field(ge=256, le=2048, multiple_of=8)] = 1024
    num_inference_steps: Annotated[int, Field(ge=10, le=200)] = 30
    guidance_scale: Annotated[float, Field(ge=1.0, le=20.0)] = 7.5
    num_images: Annotated[int, Field(ge=1, le=8)] = 1
    seed: Annotated[int, Field(ge=0)] = 0
    model_repo: Literal[
        "baidu/ERNIE-Image",
        "stabilityai/stable-diffusion-3.5-large",
        "black-forest-labs/FLUX.1-dev",
    ] = "baidu/ERNIE-Image"


@register_tool
class ImageGenerationTool(Tool[ImageArgs]):
    """Genera una o varias imágenes a partir de una descripción textual.

    Por defecto utiliza ERNIE-Image (Baidu, abril 2026, Apache 2.0). Para los
    experimentos de Diffusion-DPO se utiliza este mismo modelo como base.
    """

    name = "generate_image"
    modality = "image"
    Args = ImageArgs
    estimated_cost_usd = 0.02
    description = (
        "Generate one or more images from a natural language prompt using a "
        "text-to-image diffusion model. Supports negative prompts, custom "
        "resolution and CFG guidance scale."
    )

    def run(self, args: ImageArgs) -> ToolResult:
        asset_id = _stable_hash("image", args.model_dump())
        return ToolResult(
            tool_name=self.name,
            success=True,
            output={
                "asset_id": asset_id,
                "uris": [f"hf-asset://image/{asset_id}_{i}.png" for i in range(args.num_images)],
                "format": "png",
                "resolution": f"{args.width}x{args.height}",
                "n_images": args.num_images,
                "model_repo": args.model_repo,
            },
            cost_usd=self.estimated_cost_usd * args.num_images,
        )


def _stable_hash(prefix: str, payload: dict[str, Any]) -> str:
    raw = prefix + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
