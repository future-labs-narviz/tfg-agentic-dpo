"""Herramienta de síntesis de voz (Qwen3-TTS por defecto)."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tfg_dpo.tools.base import Tool, ToolResult
from tfg_dpo.tools.registry import register_tool

Language = Literal["es", "en", "fr", "de", "it", "pt", "ja", "zh", "ko", "ar"]


class TTSArgs(BaseModel):
    """Argumentos aceptados por :class:`TextToSpeechTool`."""

    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, Field(min_length=1, max_length=5000)]
    language: Language = "es"
    voice_id: str = Field(default="default", max_length=64)
    speed: Annotated[float, Field(ge=0.5, le=2.0)] = 1.0
    pitch_semitones: Annotated[float, Field(ge=-12.0, le=12.0)] = 0.0
    sample_rate: Literal[16000, 22050, 24000, 44100] = 24000
    seed: Annotated[int, Field(ge=0)] = 0
    model_repo: Literal[
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-0.6B",
    ] = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


@register_tool
class TextToSpeechTool(Tool[TTSArgs]):
    """Sintetiza voz a partir de texto en uno de los 10 idiomas soportados.

    Por defecto utiliza la familia Qwen3-TTS (Apache 2.0, enero 2026) que cubre
    los principales idiomas y soporta control de velocidad y tono.
    """

    name = "synthesize_speech"
    modality = "tts"
    Args = TTSArgs
    estimated_cost_usd = 0.01
    description = (
        "Synthesize speech audio from a text input using a text-to-speech "
        "model. Supports 10 languages, custom voice ID and prosody control "
        "(speed and pitch)."
    )

    def run(self, args: TTSArgs) -> ToolResult:
        asset_id = _stable_hash("tts", args.model_dump())
        n_chars = len(args.text)
        approx_duration_s = round(n_chars / 15.0 / args.speed, 2)
        return ToolResult(
            tool_name=self.name,
            success=True,
            output={
                "asset_id": asset_id,
                "uri": f"hf-asset://tts/{asset_id}.wav",
                "format": "wav",
                "language": args.language,
                "voice_id": args.voice_id,
                "approx_duration_s": approx_duration_s,
                "sample_rate": args.sample_rate,
                "model_repo": args.model_repo,
            },
            cost_usd=self.estimated_cost_usd,
        )


def _stable_hash(prefix: str, payload: dict[str, Any]) -> str:
    raw = prefix + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
