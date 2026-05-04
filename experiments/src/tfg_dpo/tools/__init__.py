"""Herramientas Pydantic disponibles para el agente DPO.

Cada herramienta sigue el contrato definido en :class:`tfg_dpo.tools.base.Tool`:
recibe argumentos validados por un esquema Pydantic, devuelve un
:class:`tfg_dpo.tools.base.ToolResult` y declara un coste estimado.

El registro central :data:`tfg_dpo.tools.registry.REGISTRY` expone todas las
herramientas registradas mediante el decorador
:func:`tfg_dpo.tools.registry.register_tool`.
"""

from tfg_dpo.tools.base import (
    Tool,
    ToolError,
    ToolResult,
    ToolSpec,
)
from tfg_dpo.tools.image import ImageGenerationTool
from tfg_dpo.tools.music import MusicGenerationTool
from tfg_dpo.tools.registry import REGISTRY, get_tool, list_tools, register_tool
from tfg_dpo.tools.sfx import SoundEffectsTool
from tfg_dpo.tools.tts import TextToSpeechTool
from tfg_dpo.tools.video import VideoGenerationTool

__all__ = [
    "REGISTRY",
    "ImageGenerationTool",
    "MusicGenerationTool",
    "SoundEffectsTool",
    "TextToSpeechTool",
    "Tool",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "VideoGenerationTool",
    "get_tool",
    "list_tools",
    "register_tool",
]
