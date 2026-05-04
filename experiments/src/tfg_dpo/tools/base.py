"""Contrato base para las herramientas Pydantic disponibles para el agente.

El diseño sigue tres ideas:

1. **Esquema de argumentos como subclase de ``pydantic.BaseModel``**: cada
   herramienta declara explícitamente sus parámetros con tipado, validación y
   documentación. El esquema JSON resultante se inyecta en el prompt del LLM.

2. **Ejecución determinista y serializable**: ``Tool.run`` recibe argumentos ya
   validados y devuelve un :class:`ToolResult` que puede serializarse a JSON
   sin pérdida.

3. **Separación nítida entre metadata y comportamiento**: :class:`ToolSpec`
   contiene únicamente lo necesario para describir la herramienta al LLM y
   puede transmitirse independientemente de la implementación.

En la fase de generación de datasets las herramientas se invocan en modo
``dry_run`` (no se llama al modelo subyacente, solo se simula la firma) para
producir trayectorias sintéticas. En la fase de evaluación pueden ejecutarse
realmente contra los modelos backend.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolError(Exception):
    """Error elevado cuando la ejecución de una herramienta falla.

    Se utiliza para distinguir errores de la herramienta (modelo caído,
    parámetros incompatibles) de errores genéricos del runtime.
    """


class ToolResult(BaseModel):
    """Resultado de la ejecución de una herramienta.

    Contiene un estado, los datos producidos y metadatos que permiten reconstruir
    la trayectoria completa: tool, argumentos canonicalizados y coste estimado
    en USD.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ToolSpec(BaseModel):
    """Descripción auto-contenida de una herramienta para inyectar en el prompt.

    Cumple un subset del schema de OpenAI/Anthropic ``function_calling`` para
    facilitar la portabilidad entre proveedores.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    modality: str
    parameters: dict[str, Any]
    returns: dict[str, Any]
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class Tool(abc.ABC, Generic[ArgsT]):
    """Clase base abstracta para todas las herramientas del agente.

    Subclases deben definir:

    * :attr:`name`: identificador único, snake_case.
    * :attr:`description`: descripción natural orientada al LLM.
    * :attr:`modality`: una de ``{video, image, music, tts, sfx, agentic}``.
    * :attr:`Args`: subclase de ``BaseModel`` con los parámetros aceptados.
    * :meth:`run`: ejecución (puede ser síncrona o levantar ``ToolError``).

    El método :meth:`spec` deriva automáticamente la representación serializable
    a partir del schema de :attr:`Args`, evitando duplicación.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    modality: ClassVar[str]
    Args: ClassVar[type[BaseModel]]
    estimated_cost_usd: ClassVar[float] = 0.0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for attr in ("name", "description", "modality", "Args"):
            if not hasattr(cls, attr):
                msg = f"La subclase {cls.__name__} no define el atributo de clase {attr!r}."
                raise TypeError(msg)

    @abc.abstractmethod
    def run(self, args: ArgsT) -> ToolResult:
        """Ejecuta la herramienta sobre los argumentos validados."""

    def __call__(self, **raw_kwargs: Any) -> ToolResult:
        """Valida los argumentos y delega en :meth:`run`."""
        validated = self.Args.model_validate(raw_kwargs)
        return self.run(validated)  # type: ignore[arg-type]

    @classmethod
    def spec(cls) -> ToolSpec:
        """Construye un :class:`ToolSpec` a partir de los metadatos de la clase."""
        return ToolSpec(
            name=cls.name,
            description=cls.description.strip(),
            modality=cls.modality,
            parameters=cls.Args.model_json_schema(),
            returns=ToolResult.model_json_schema(),
            estimated_cost_usd=cls.estimated_cost_usd,
        )

    @classmethod
    def to_openai_function(cls) -> dict[str, Any]:
        """Serializa la herramienta al formato function calling de OpenAI/litellm."""
        return {
            "type": "function",
            "function": {
                "name": cls.name,
                "description": cls.description.strip(),
                "parameters": cls.Args.model_json_schema(),
            },
        }
