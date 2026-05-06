"""Generador de pares de preferencia sintéticos para DPO de TTS.

A diferencia del generador agéntico, aquí cada par se construye sobre una
única invocación a :class:`tfg_dpo.tools.tts.TextToSpeechTool` y la
trayectoria rechazada introduce una **perturbación prosódica controlada**:

* ``speed_off`` — velocidad fuera del rango natural (0,5 o 1,8).
* ``pitch_off`` — desplazamiento extremo de tono (±10 semitonos).
* ``wrong_language`` — idioma destino incoherente con el texto.
* ``text_drop`` — se omite la mitad del texto a sintetizar.

Estas perturbaciones reflejan los modos de fallo más reportados en la
literatura de DPO de audio (CosyVoice 2, TangoFlux + CRPO) y producen una
señal de preferencia clara sin necesidad de un evaluador humano externo.

Para los textos base se utiliza un pequeño catálogo en castellano e inglés;
puede sustituirse pasando ``texts`` al constructor.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)
from tfg_dpo.tools.tts import TextToSpeechTool


class TTSPerturbation(StrEnum):
    SPEED_OFF = "speed_off"
    PITCH_OFF = "pitch_off"
    WRONG_LANGUAGE = "wrong_language"
    TEXT_DROP = "text_drop"


_PERTURBATION_TO_REASON: dict[TTSPerturbation, PreferenceReason] = {
    TTSPerturbation.SPEED_OFF: PreferenceReason.PROSODY_OFF,
    TTSPerturbation.PITCH_OFF: PreferenceReason.PROSODY_OFF,
    TTSPerturbation.WRONG_LANGUAGE: PreferenceReason.WRONG_LANGUAGE,
    TTSPerturbation.TEXT_DROP: PreferenceReason.TEXT_DROP,
}


DEFAULT_TEXTS_ES: tuple[str, ...] = (
    "Bienvenido al servicio de atención al cliente, ¿en qué puedo ayudarle hoy?",
    "El próximo tren con destino a Barcelona efectuará su salida a las nueve y veinte.",
    "Recuerde guardar su tarjeta antes de retirar el dinero del cajero.",
    "La conferencia comenzará en breves momentos. Por favor, ocupen sus asientos.",
    "Hoy tendremos cielos despejados con temperaturas suaves en toda la península.",
    "Se ruega a los pasajeros que abrochen el cinturón durante el despegue.",
    "Su pedido ha sido confirmado. Recibirá la notificación de envío en pocas horas.",
    "Bienvenidos al museo. La visita guiada comenzará en cinco minutos en el vestíbulo.",
)

DEFAULT_TEXTS_EN: tuple[str, ...] = (
    "Please remain seated while the aircraft taxis to the gate.",
    "Your appointment is confirmed for tomorrow at half past nine.",
    "The library will be closed during the holiday season.",
    "Welcome aboard. Our flight time today will be approximately two hours.",
)


@dataclass(frozen=True, slots=True)
class TTSCase:
    """Texto y metadatos sobre los que se construye una trayectoria preferida."""

    text: str
    language: str = "es"


def _baseline_args(case: TTSCase, rng: random.Random) -> dict[str, Any]:
    return {
        "text": case.text,
        "language": case.language,
        "voice_id": "default",
        "speed": rng.choice([0.95, 1.0, 1.05]),
        "pitch_semitones": 0.0,
        "sample_rate": 24000,
        "seed": rng.randint(0, 10_000),
    }


def _perturbed_args(
    base: dict[str, Any],
    perturbation: TTSPerturbation,
    rng: random.Random,
) -> dict[str, Any]:
    args = dict(base)
    if perturbation is TTSPerturbation.SPEED_OFF:
        args["speed"] = rng.choice([0.5, 1.8])
    elif perturbation is TTSPerturbation.PITCH_OFF:
        args["pitch_semitones"] = rng.choice([-10.0, 10.0])
    elif perturbation is TTSPerturbation.WRONG_LANGUAGE:
        wrong = "en" if base["language"] == "es" else "es"
        args["language"] = wrong
    elif perturbation is TTSPerturbation.TEXT_DROP:
        words = base["text"].split()
        if len(words) >= 2:
            args["text"] = " ".join(words[: len(words) // 2])
    args["seed"] = rng.randint(0, 10_000)
    return args


def _trajectory_from_args(
    case: TTSCase,
    args: dict[str, Any],
    *,
    idx: int,
    side: str,
    metadata_extra: dict[str, Any] | None = None,
) -> Trajectory:
    tool = TextToSpeechTool()
    result = tool(**args)
    return Trajectory(
        id=f"tts_{idx:05d}_{side}",
        prompt=case.text,
        modality=Modality.TTS,
        tool_calls=[
            ToolCall(
                tool_name=tool.name,
                arguments=args,
                output=result.output,
                cost_usd=result.cost_usd,
                success=result.success,
            ),
        ],
        final_response=result.output.get("uri", ""),
        status=TrajectoryStatus.SUCCESS if side == "chosen" else TrajectoryStatus.PARTIAL,
        metadata={"side": side, **(metadata_extra or {})},
    )


def build_tts_pairs(
    n_pairs: int,
    *,
    seed: int = 42,
    texts: Sequence[str] | None = None,
    language: str = "es",
    perturbations: Sequence[TTSPerturbation] | None = None,
) -> list[PreferencePair]:
    """Construye ``n_pairs`` pares (chosen, rejected) para DPO de TTS.

    Args:
        n_pairs: número estricto de pares.
        seed: semilla del RNG.
        texts: catálogo de textos base; por defecto se usa el catálogo en
            castellano. Si ``language='en'`` se usa el catálogo inglés.
        language: idioma destino para la síntesis preferida.
        perturbations: subconjunto de :class:`TTSPerturbation` a muestrear;
            por defecto todas.
    """
    if n_pairs <= 0:
        msg = "n_pairs debe ser estrictamente positivo."
        raise ValueError(msg)

    base_texts: tuple[str, ...]
    if texts is not None:
        base_texts = tuple(texts)
    elif language == "en":
        base_texts = DEFAULT_TEXTS_EN
    else:
        base_texts = DEFAULT_TEXTS_ES
    if not base_texts:
        msg = "Se requiere al menos un texto base."
        raise ValueError(msg)

    perturbation_pool = list(perturbations) if perturbations is not None else list(TTSPerturbation)
    if not perturbation_pool:
        msg = "Se requiere al menos una perturbación disponible."
        raise ValueError(msg)

    rng = random.Random(seed)
    pairs: list[PreferencePair] = []
    n_texts = len(base_texts)

    for i in range(n_pairs):
        case = TTSCase(text=base_texts[i % n_texts], language=language)
        baseline = _baseline_args(case, rng)
        perturbation = rng.choice(perturbation_pool)
        chosen = _trajectory_from_args(case, baseline, idx=i, side="chosen")
        rejected_args = _perturbed_args(baseline, perturbation, rng)
        rejected = _trajectory_from_args(
            case,
            rejected_args,
            idx=i,
            side="rejected",
            metadata_extra={"perturbation": perturbation.value},
        )
        if rejected == chosen:
            # Robustez extra ante perturbaciones que puedan colapsar (TEXT_DROP
            # con texto de una sola palabra). Se reintenta con otra perturbación.
            alt = next((p for p in perturbation_pool if p is not perturbation), None)
            if alt is None:
                continue
            rejected_args = _perturbed_args(baseline, alt, rng)
            rejected = _trajectory_from_args(
                case,
                rejected_args,
                idx=i,
                side="rejected",
                metadata_extra={"perturbation": alt.value},
            )
            perturbation = alt
        pairs.append(
            PreferencePair(
                id=f"tts_{i:05d}",
                prompt=case.text,
                modality=Modality.TTS,
                chosen=chosen,
                rejected=rejected,
                preference_reason=_PERTURBATION_TO_REASON[perturbation],
                seed=seed + i,
                metadata={"language": language, "perturbation": perturbation.value},
            ),
        )

    return pairs
