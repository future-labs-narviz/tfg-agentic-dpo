"""Generador de pares de preferencia agénticos (chosen/rejected).

El generador toma una colección de :class:`tfg_dpo.data.prompts.PromptCase`,
construye una trayectoria preferida invocando las tools declaradas y aplica
una mutación sobre ella para obtener la trayectoria rechazada. El resultado
es una lista de :class:`PreferencePair` lista para alimentar al DPOTrainer.

Diseño:

* La construcción de argumentos por tool está centralizada en el dispatcher
  :data:`_ARG_BUILDERS`. Para añadir una tool nueva basta con registrar su
  builder de argumentos; el resto del flujo se mantiene igual.
* Reproducibilidad total: dado un seed, el generador produce siempre los
  mismos pares.
* Sin dependencia del catálogo concreto: ``build_agentic_pairs`` acepta un
  override ``cases`` para inyectar ejemplos personalizados desde tests o CLI.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

from tfg_dpo.data.mutations import MutationError, sample_mutation
from tfg_dpo.data.prompts import PromptCase, PromptCatalog
from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)
from tfg_dpo.tools.image import ImageGenerationTool
from tfg_dpo.tools.music import MusicGenerationTool
from tfg_dpo.tools.registry import get_tool
from tfg_dpo.tools.sfx import SoundEffectsTool
from tfg_dpo.tools.tts import TextToSpeechTool
from tfg_dpo.tools.video import VideoGenerationTool

ToolArgBuilder = Callable[[PromptCase, random.Random], dict[str, Any]]


def _video_args(case: PromptCase, rng: random.Random) -> dict[str, Any]:
    width, height = rng.choice([(480, 480), (640, 480), (1280, 720)])
    duration = rng.choice([5.0, 8.0, 10.0])
    return {
        "prompt": case.prompt,
        "duration_s": duration,
        "fps": 24,
        "width": width,
        "height": height,
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
        "seed": rng.randint(0, 10_000),
        "model_repo": "Wan-AI/Wan2.2-T2V-A14B",
    }


def _image_args(case: PromptCase, rng: random.Random) -> dict[str, Any]:
    return {
        "prompt": case.prompt,
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "num_images": 1,
        "seed": rng.randint(0, 10_000),
        "model_repo": "baidu/ERNIE-Image",
    }


def _music_args(case: PromptCase, rng: random.Random) -> dict[str, Any]:
    return {
        "prompt": f"soundtrack matching: {case.prompt}",
        "duration_s": rng.choice([15.0, 30.0, 45.0]),
        "instrumental_only": True,
        "sample_rate": 44100,
        "seed": rng.randint(0, 10_000),
        "model_repo": "ACE-Step/Ace-Step1.5",
    }


def _tts_args(case: PromptCase, rng: random.Random) -> dict[str, Any]:
    return {
        "text": case.prompt,
        "language": "es",
        "voice_id": "default",
        "speed": rng.choice([0.95, 1.0, 1.05]),
        "pitch_semitones": 0.0,
        "sample_rate": 24000,
        "seed": rng.randint(0, 10_000),
    }


def _sfx_args(case: PromptCase, rng: random.Random) -> dict[str, Any]:
    return {
        "prompt": f"sound effect for: {case.prompt}",
        "duration_s": rng.choice([3.0, 5.0, 8.0]),
        "sample_rate": 44100,
        "seed": rng.randint(0, 10_000),
        "model_repo": "declare-lab/TangoFlux",
    }


_ARG_BUILDERS: dict[str, ToolArgBuilder] = {
    VideoGenerationTool.name: _video_args,
    ImageGenerationTool.name: _image_args,
    MusicGenerationTool.name: _music_args,
    TextToSpeechTool.name: _tts_args,
    SoundEffectsTool.name: _sfx_args,
}


def build_chosen_trajectory(case: PromptCase, idx: int, *, rng: random.Random) -> Trajectory:
    """Construye la trayectoria preferida para un caso concreto.

    Itera sobre ``case.expected_tools`` en orden, genera los argumentos con el
    builder correspondiente, ejecuta la tool y acumula el resultado como un
    :class:`ToolCall`. La trayectoria final se etiqueta con ``status=SUCCESS``.
    """
    if not case.expected_tools:
        msg = f"PromptCase sin expected_tools: {case!r}"
        raise ValueError(msg)

    tool_calls: list[ToolCall] = []
    for tool_name in case.expected_tools:
        if tool_name not in _ARG_BUILDERS:
            msg = f"Tool {tool_name!r} sin builder registrado en _ARG_BUILDERS."
            raise ValueError(msg)
        args = _ARG_BUILDERS[tool_name](case, rng)
        result = get_tool(tool_name)(**args)
        tool_calls.append(
            ToolCall(
                tool_name=tool_name,
                arguments=args,
                output=result.output,
                cost_usd=result.cost_usd,
                success=result.success,
            ),
        )

    return Trajectory(
        id=f"{case.scenario.value}-{idx:05d}",
        prompt=case.prompt,
        modality=Modality.AGENTIC,
        tool_calls=tool_calls,
        final_response=_summarize(tool_calls),
        status=TrajectoryStatus.SUCCESS,
        metadata={"scenario": case.scenario.value, "sector": case.sector},
    )


def _summarize(tool_calls: Sequence[ToolCall]) -> str:
    """Genera una respuesta final compacta enumerando los assets producidos."""
    parts: list[str] = []
    for tc in tool_calls:
        uri = tc.output.get("uri") or (tc.output.get("uris") or [None])[0]
        if uri:
            parts.append(f"{tc.tool_name}: {uri}")
    return " | ".join(parts) if parts else "Sin assets generados."


def build_agentic_pairs(
    n_pairs: int,
    *,
    seed: int = 42,
    cases: Sequence[PromptCase] | None = None,
) -> list[PreferencePair]:
    """Construye ``n_pairs`` pares de preferencia agénticos.

    Args:
        n_pairs: número estricto de pares a generar.
        seed: semilla del RNG para reproducibilidad.
        cases: catálogo de casos a usar; por defecto ``PromptCatalog.all_cases()``.

    Los casos se rotan de forma round-robin para garantizar cobertura
    equilibrada del catálogo. Cada par lleva un ``id`` único y los metadatos
    de escenario y sector copiados desde el caso de origen.
    """
    if n_pairs <= 0:
        msg = "n_pairs debe ser estrictamente positivo."
        raise ValueError(msg)
    catalog = tuple(cases) if cases is not None else PromptCatalog.all_cases()
    if not catalog:
        msg = "Se requiere al menos un PromptCase."
        raise ValueError(msg)

    rng = random.Random(seed)
    pairs: list[PreferencePair] = []
    n_cases = len(catalog)

    for i in range(n_pairs):
        case = catalog[i % n_cases]
        chosen = build_chosen_trajectory(case, i, rng=rng)
        rejected = _generate_rejected(chosen, rng=rng)
        pairs.append(
            PreferencePair(
                id=f"pair_{i:05d}",
                prompt=chosen.prompt,
                modality=chosen.modality,
                chosen=chosen,
                rejected=rejected,
                preference_reason=_infer_reason(chosen, rejected),
                seed=seed + i,
                metadata={"scenario": case.scenario.value, "sector": case.sector},
            ),
        )

    return pairs


def _generate_rejected(
    chosen: Trajectory,
    *,
    rng: random.Random,
    max_attempts: int = 3,
) -> Trajectory:
    """Aplica una mutación aleatoria sobre una trayectoria preferida."""
    last_error: MutationError | None = None
    for _ in range(max_attempts):
        try:
            mutation = sample_mutation(chosen, rng=rng)
            mutated = mutation.apply(chosen, rng=rng)
            mutated = mutated.model_copy(
                update={
                    "id": f"{chosen.id}-rejected",
                    "status": TrajectoryStatus.PARTIAL,
                    "metadata": {**chosen.metadata, "mutation": mutation.name},
                },
            )
            if mutated == chosen:
                continue
            return mutated
        except MutationError as exc:
            last_error = exc
    msg = f"No se pudo generar trayectoria rechazada para {chosen.id!r}: {last_error}"
    raise MutationError(msg)


def _infer_reason(chosen: Trajectory, rejected: Trajectory) -> PreferenceReason:
    """Deduce la razón comparando heurísticas de calidad entre las trayectorias."""
    if rejected.tool_calls and rejected.tool_calls[0].tool_name != chosen.tool_calls[0].tool_name:
        return PreferenceReason.WRONG_TOOL
    if any(not tc.success for tc in rejected.tool_calls):
        return PreferenceReason.BAD_VALUE
    if len(rejected.tool_calls) > len(chosen.tool_calls):
        return PreferenceReason.REDUNDANT_CALL
    if rejected.total_cost_usd > chosen.total_cost_usd * 1.5:
        return PreferenceReason.OVER_ENGINEER
    if [tc.tool_name for tc in rejected.tool_calls] != [tc.tool_name for tc in chosen.tool_calls]:
        return PreferenceReason.WRONG_ORDER
    return PreferenceReason.MISSING_ARG
