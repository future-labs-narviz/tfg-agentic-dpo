"""Operadores de mutación que producen trayectorias rechazadas a partir de
trayectorias preferidas.

Diseño:

* Cada mutación implementa el protocolo :class:`Mutation`: un nombre, una
  razón asociada (``PreferenceReason``), un conjunto de modalidades aplicables
  y un método :meth:`apply` puro (sin efectos secundarios).
* El registro :data:`MUTATIONS` permite seleccionar mutaciones por modalidad y
  aplicar muestreo aleatorio reproducible.
* Las mutaciones devuelven una nueva :class:`Trajectory` (no mutan in-place);
  esto facilita testing y serialización idempotente.

El conjunto cubre las categorías de error más frecuentes observadas en la
literatura de tool-augmented LLMs (DiaTool-DPO, ToolRL): herramienta incorrecta,
argumentos faltantes, valores fuera de rango, llamadas redundantes, orden
incorrecto y sobreingeniería.
"""

from __future__ import annotations

import abc
import copy
import random
from typing import ClassVar

from tfg_dpo.data.schemas import Modality, PreferenceReason, ToolCall, Trajectory


class MutationError(Exception):
    """Se lanza cuando una mutación no puede aplicarse a la trayectoria dada."""


class Mutation(abc.ABC):
    """Contrato base para todas las mutaciones."""

    name: ClassVar[str]
    reason: ClassVar[PreferenceReason]
    applies_to: ClassVar[set[Modality] | None] = None  # None = todas

    @abc.abstractmethod
    def apply(self, trajectory: Trajectory, *, rng: random.Random) -> Trajectory:
        """Devuelve una trayectoria mutada."""

    def is_applicable(self, trajectory: Trajectory) -> bool:
        """Indica si esta mutación puede aplicarse a la trayectoria."""
        if self.applies_to is not None and trajectory.modality not in self.applies_to:
            return False
        return self._extra_checks(trajectory)

    def _extra_checks(self, trajectory: Trajectory) -> bool:  # noqa: ARG002
        return True


class WrongToolMutation(Mutation):
    """Sustituye una llamada por otra herramienta de modalidad incompatible."""

    name = "wrong_tool"
    reason = PreferenceReason.WRONG_TOOL

    _SWAPS: ClassVar[dict[str, str]] = {
        "generate_video": "generate_image",
        "generate_image": "generate_music",
        "generate_music": "generate_video",
        "synthesize_speech": "generate_music",
        "generate_sfx": "synthesize_speech",
    }

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return any(tc.tool_name in self._SWAPS for tc in trajectory.tool_calls)

    def apply(self, trajectory: Trajectory, *, rng: random.Random) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        candidates = [i for i, tc in enumerate(new.tool_calls) if tc.tool_name in self._SWAPS]
        if not candidates:
            raise MutationError("No hay tool_calls aptas para WrongToolMutation.")
        idx = rng.choice(candidates)
        original = new.tool_calls[idx]
        new.tool_calls[idx] = ToolCall(
            tool_name=self._SWAPS[original.tool_name],
            arguments=original.arguments,
            output={},
            success=False,
            cost_usd=0.0,
        )
        return new


class MissingArgMutation(Mutation):
    """Elimina un argumento requerido de alguna llamada."""

    name = "missing_arg"
    reason = PreferenceReason.MISSING_ARG

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return any(tc.arguments for tc in trajectory.tool_calls)

    def apply(self, trajectory: Trajectory, *, rng: random.Random) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        candidates = [i for i, tc in enumerate(new.tool_calls) if tc.arguments]
        if not candidates:
            raise MutationError("No hay tool_calls con argumentos para mutar.")
        idx = rng.choice(candidates)
        args = dict(new.tool_calls[idx].arguments)
        if "prompt" in args:
            del args["prompt"]
        else:
            key = rng.choice(list(args))
            del args[key]
        new.tool_calls[idx] = new.tool_calls[idx].model_copy(
            update={"arguments": args, "success": False, "output": {}},
        )
        return new


class BadValueMutation(Mutation):
    """Pone un valor fuera del rango razonable en algún parámetro numérico."""

    name = "bad_value"
    reason = PreferenceReason.BAD_VALUE

    _BAD_VALUES: ClassVar[dict[str, object]] = {
        "duration_s": 9999.0,
        "fps": 1,
        "width": 16,
        "height": 16,
        "num_inference_steps": 1,
        "guidance_scale": 100.0,
        "speed": 0.01,
        "tempo_bpm": 1,
    }

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return any(any(k in self._BAD_VALUES for k in tc.arguments) for tc in trajectory.tool_calls)

    def apply(self, trajectory: Trajectory, *, rng: random.Random) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        candidates = [
            (i, k)
            for i, tc in enumerate(new.tool_calls)
            for k in tc.arguments
            if k in self._BAD_VALUES
        ]
        if not candidates:
            raise MutationError("Ningún parámetro numérico mutable presente.")
        idx, key = rng.choice(candidates)
        args = dict(new.tool_calls[idx].arguments)
        args[key] = self._BAD_VALUES[key]
        new.tool_calls[idx] = new.tool_calls[idx].model_copy(
            update={"arguments": args, "success": False},
        )
        return new


class RedundantCallMutation(Mutation):
    """Duplica la última llamada de la trayectoria."""

    name = "redundant_call"
    reason = PreferenceReason.REDUNDANT_CALL

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return len(trajectory.tool_calls) >= 1

    def apply(
        self,
        trajectory: Trajectory,
        *,
        rng: random.Random,  # noqa: ARG002  — exigido por la interfaz Mutation
    ) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        if not new.tool_calls:
            raise MutationError("Trayectoria sin tool_calls para duplicar.")
        new.tool_calls.append(copy.deepcopy(new.tool_calls[-1]))
        return new


class WrongOrderMutation(Mutation):
    """Invierte el orden de las dos primeras llamadas."""

    name = "wrong_order"
    reason = PreferenceReason.WRONG_ORDER

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return len(trajectory.tool_calls) >= 2

    def apply(
        self,
        trajectory: Trajectory,
        *,
        rng: random.Random,  # noqa: ARG002  — exigido por la interfaz Mutation
    ) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        if len(new.tool_calls) < 2:
            raise MutationError("Se requieren ≥2 tool_calls para WrongOrderMutation.")
        new.tool_calls[0], new.tool_calls[1] = new.tool_calls[1], new.tool_calls[0]
        return new


class OverEngineerMutation(Mutation):
    """Eleva los hiperparámetros de coste sin justificación (más steps, más resolución)."""

    name = "over_engineer"
    reason = PreferenceReason.OVER_ENGINEER

    def _extra_checks(self, trajectory: Trajectory) -> bool:
        return any(
            "num_inference_steps" in tc.arguments or "width" in tc.arguments
            for tc in trajectory.tool_calls
        )

    def apply(
        self,
        trajectory: Trajectory,
        *,
        rng: random.Random,  # noqa: ARG002  — exigido por la interfaz Mutation
    ) -> Trajectory:
        new = trajectory.model_copy(deep=True)
        mutated_any = False
        for i, tc in enumerate(new.tool_calls):
            args = dict(tc.arguments)
            if "num_inference_steps" in args:
                args["num_inference_steps"] = min(int(args["num_inference_steps"]) * 4, 200)
                mutated_any = True
            if "width" in args and "height" in args:
                args["width"] = min(int(args["width"]) * 2, 2048)
                args["height"] = min(int(args["height"]) * 2, 2048)
                mutated_any = True
            new.tool_calls[i] = tc.model_copy(
                update={
                    "arguments": args,
                    "cost_usd": tc.cost_usd * 4 if mutated_any else tc.cost_usd,
                },
            )
        if not mutated_any:
            raise MutationError("Sin parámetros candidatos para OverEngineerMutation.")
        return new


MUTATIONS: list[Mutation] = [
    WrongToolMutation(),
    MissingArgMutation(),
    BadValueMutation(),
    RedundantCallMutation(),
    WrongOrderMutation(),
    OverEngineerMutation(),
]


def applicable_mutations(trajectory: Trajectory) -> list[Mutation]:
    """Devuelve las mutaciones aplicables a una trayectoria dada."""
    return [m for m in MUTATIONS if m.is_applicable(trajectory)]


def sample_mutation(trajectory: Trajectory, *, rng: random.Random) -> Mutation:
    """Selecciona una mutación uniformemente entre las aplicables."""
    candidates = applicable_mutations(trajectory)
    if not candidates:
        msg = (
            f"Trayectoria {trajectory.id!r} no tiene mutaciones aplicables; "
            f"posiblemente está vacía."
        )
        raise MutationError(msg)
    return rng.choice(candidates)
