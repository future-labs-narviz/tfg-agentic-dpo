"""Reformulación del dataset agéntico a pares DPO turno a turno (ReAct).

A diferencia de :mod:`tfg_dpo.data.agentic`, que produce pares de preferencia
con la trayectoria completa serializada como un único JSON, este módulo
descompone cada :class:`PreferencePair` en N pares DPO turno-a-turno donde N
es el número de tool_calls del par original.

Esta es la receta DiaTool-DPO (Jung et al., 2025): para cada turno
intermedio del agente, generar un par (history, chosen_action, rejected_action)
donde la historia incluye los tool_results de los turnos anteriores. Permite
entrenar un adaptador que decide turno a turno con observación de los
resultados intermedios, en lugar de planificar toda la secuencia de antemano.

La sustitución del adaptador entrenado por este módulo permite desplegar el
agente en un agent loop real tipo ReAct/MRKL en producción.

El módulo es puramente declarativo: toma pares ya existentes (cargados desde
el split agéntico publicado en HF Hub o desde el generador local en
:mod:`tfg_dpo.data.agentic`) y produce los pares turno-a-turno listos para
publicar como un nuevo split (``agentic_react_train``) del mismo repo.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from tfg_dpo.data.schemas import PreferencePair, ToolCall, Trajectory

# Plantilla del prompt de sistema (debe coincidir con la de eval_dpo_agent.py
# y con la del agent loop de producción para que el adaptador entrenado
# funcione correctamente).
SYSTEM_PROMPT = (
    "Eres un agente que orquesta herramientas multimodales (texto, imagen, "
    "audio, vídeo). En cada turno produces UNA invocación a herramienta en "
    "formato JSON con la clave `tool_calls`. Cuando hayas completado la tarea, "
    "devuelve un mensaje sin tool_calls con la respuesta final al usuario. "
    "Razona internamente sobre los tool_results previos antes de decidir el "
    "siguiente paso."
)


@dataclass(slots=True)
class ReactTurnPair:
    """Par DPO de un único turno del agent loop ReAct.

    Atributos:
      * ``prompt``: cadena con la conversación renderizada hasta el turno
        del agente que se va a evaluar. Incluye el system prompt, el user
        message y los pares (assistant tool_call, tool_result) de los turnos
        anteriores.
      * ``chosen``: respuesta del agente para este turno según la trayectoria
        preferida del par original (JSON con tool_calls o mensaje final).
      * ``rejected``: respuesta para este turno según la trayectoria
        rechazada (JSON con un tool_call distinto u orden distinto).
      * ``metadata``: información de trazabilidad (par original, índice de
        turno, motivo de preferencia, modalidad, etc.).
    """

    prompt: str
    chosen: str
    rejected: str
    metadata: dict[str, Any]

    def to_trl_dict(self) -> dict[str, str]:
        return {"prompt": self.prompt, "chosen": self.chosen, "rejected": self.rejected}


def _serialize_tool_call(tc: ToolCall) -> str:
    """Serializa una sola tool_call al formato JSON canónico del dataset."""
    return json.dumps(
        {"tool_calls": [{"tool_name": tc.tool_name, "arguments": tc.arguments}]},
        ensure_ascii=False,
    )


def _serialize_tool_result(tc: ToolCall) -> str:
    """Serializa el resultado de un tool_call para el turno `tool` del agente.

    Incluye el output, el flag de éxito y el coste. Imita el formato que el
    runtime real del agente devolvería al modelo.
    """
    return json.dumps(
        {
            "tool_name": tc.tool_name,
            "output": tc.output,
            "success": tc.success,
            "cost_usd": tc.cost_usd,
        },
        ensure_ascii=False,
    )


def _serialize_final_response(traj: Trajectory) -> str:
    """Mensaje final del agente sin tool_calls."""
    return traj.final_response or ""


def _render_history(messages: list[dict[str, str]]) -> str:
    """Renderiza una conversación a la convención de chat de Qwen/ChatML.

    El formato es el estándar que :func:`apply_chat_template` produce para
    Qwen3.6 cuando ``enable_thinking=False``. Se incluye explícitamente
    porque el dataset se publica como cadenas y no como mensajes
    conversacionales, para preservar compatibilidad con la pipeline
    de DPOTrainer existente.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _pick_rejected_for_turn(
    index: int,
    chosen_calls: list[ToolCall],
    rejected_calls: list[ToolCall],
) -> ToolCall | None:
    """Devuelve la tool_call alternativa a usar como rechazada en este turno.

    Estrategia:
      1. Si rejected tiene al menos ``index+1`` tool_calls y la del índice
         actual difiere del chosen correspondiente, usar esa. Es la
         situación más frecuente: el dataset rechazado mutó este turno.
      2. Si rejected es más corta o coincide en este turno, buscar
         lateralmente en rejected_calls otra que difiera de la chosen
         actual; útil cuando la mutación afecta a un turno distinto.
      3. Si no se puede construir una alternativa, devolver ``None`` para
         que el llamante omita este turno.
    """
    chosen_tc = chosen_calls[index]
    if index < len(rejected_calls):
        candidate = rejected_calls[index]
        if candidate.tool_name != chosen_tc.tool_name or candidate.arguments != chosen_tc.arguments:
            return candidate
    for candidate in rejected_calls:
        if candidate.tool_name != chosen_tc.tool_name:
            return candidate
    if rejected_calls:
        # Cualquier diferencia local sirve aunque solo cambie un argumento.
        for candidate in rejected_calls:
            if candidate.arguments != chosen_tc.arguments:
                return candidate
    return None


def _pick_rejected_finish(
    chosen_traj: Trajectory,
    rejected_traj: Trajectory,
) -> str | None:
    """Mensaje final alternativo para el turno de cierre del loop.

    Si ambas trayectorias tienen la misma final_response, no aporta señal.
    Devolvemos ``None`` para omitir el par final en ese caso.
    """
    if not chosen_traj.final_response:
        return None
    rejected_finish = rejected_traj.final_response or ""
    if rejected_finish == chosen_traj.final_response:
        return None
    return rejected_finish


def expand_pair_to_react_turns(pair: PreferencePair) -> list[ReactTurnPair]:
    """Expande un par plano a una lista de pares ReAct turno-a-turno.

    Para cada turno `t` en la trayectoria chosen produce un par DPO con:
      * prompt = conversación hasta (sin incluir) el turno `t`
      * chosen = JSON con `chosen.tool_calls[t]` (o final_response si t es
        el turno de cierre)
      * rejected = JSON con la tool_call alternativa de rejected
        correspondiente, según :func:`_pick_rejected_for_turn`
    """
    pairs: list[ReactTurnPair] = []
    history: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": pair.prompt},
    ]

    chosen_calls = pair.chosen.tool_calls
    rejected_calls = pair.rejected.tool_calls

    for t, chosen_tc in enumerate(chosen_calls):
        rejected_tc = _pick_rejected_for_turn(t, chosen_calls, rejected_calls)
        if rejected_tc is None:
            history.append({"role": "assistant", "content": _serialize_tool_call(chosen_tc)})
            history.append({"role": "tool", "content": _serialize_tool_result(chosen_tc)})
            continue

        prompt_str = _render_history(history)
        pairs.append(
            ReactTurnPair(
                prompt=prompt_str,
                chosen=_serialize_tool_call(chosen_tc),
                rejected=_serialize_tool_call(rejected_tc),
                metadata={
                    "pair_id": pair.id,
                    "turn_index": t,
                    "modality": str(pair.modality.value),
                    "preference_reason": str(pair.preference_reason.value),
                    "is_final_turn": False,
                },
            ),
        )

        history.append({"role": "assistant", "content": _serialize_tool_call(chosen_tc)})
        history.append({"role": "tool", "content": _serialize_tool_result(chosen_tc)})

    rejected_finish = _pick_rejected_finish(pair.chosen, pair.rejected)
    if rejected_finish is not None:
        pairs.append(
            ReactTurnPair(
                prompt=_render_history(history),
                chosen=_serialize_final_response(pair.chosen),
                rejected=rejected_finish,
                metadata={
                    "pair_id": pair.id,
                    "turn_index": len(chosen_calls),
                    "modality": str(pair.modality.value),
                    "preference_reason": str(pair.preference_reason.value),
                    "is_final_turn": True,
                },
            ),
        )

    return pairs


def expand_pairs(pairs: Iterable[PreferencePair]) -> list[ReactTurnPair]:
    """Aplana una colección de pares a una lista de pares turno-a-turno."""
    result: list[ReactTurnPair] = []
    for pair in pairs:
        result.extend(expand_pair_to_react_turns(pair))
    return result
