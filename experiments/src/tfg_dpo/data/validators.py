"""Validación e inspección estadística de datasets de preferencias.

Funciones puras (sin red ni I/O) que comprueban la calidad de un conjunto de
:class:`PreferencePair` y producen un resumen útil para informes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from tfg_dpo.data.schemas import Modality, PreferencePair, PreferenceReason


@dataclass(frozen=True)
class ValidationIssue:
    """Problema detectado en un par concreto."""

    pair_id: str
    severity: str  # "error" | "warning"
    message: str


@dataclass
class DatasetReport:
    """Resumen estadístico y problemas detectados."""

    n_pairs: int
    by_modality: dict[Modality, int] = field(default_factory=dict)
    by_reason: dict[PreferenceReason, int] = field(default_factory=dict)
    avg_chosen_cost_usd: float = 0.0
    avg_rejected_cost_usd: float = 0.0
    avg_cost_delta_usd: float = 0.0
    avg_chosen_calls: float = 0.0
    avg_rejected_calls: float = 0.0
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "by_modality": {k.value: v for k, v in self.by_modality.items()},
            "by_reason": {k.value: v for k, v in self.by_reason.items()},
            "avg_chosen_cost_usd": round(self.avg_chosen_cost_usd, 4),
            "avg_rejected_cost_usd": round(self.avg_rejected_cost_usd, 4),
            "avg_cost_delta_usd": round(self.avg_cost_delta_usd, 4),
            "avg_chosen_calls": round(self.avg_chosen_calls, 2),
            "avg_rejected_calls": round(self.avg_rejected_calls, 2),
            "n_issues": len(self.issues),
            "n_errors": sum(1 for i in self.issues if i.severity == "error"),
            "n_warnings": sum(1 for i in self.issues if i.severity == "warning"),
        }


def validate_pair(pair: PreferencePair) -> list[ValidationIssue]:
    """Comprueba un par individual; devuelve problemas o lista vacía."""
    issues: list[ValidationIssue] = []
    if pair.chosen == pair.rejected:
        issues.append(
            ValidationIssue(pair.id, "error", "chosen y rejected son idénticas"),
        )
    if not pair.chosen.tool_calls:
        issues.append(
            ValidationIssue(pair.id, "error", "chosen no tiene tool_calls"),
        )
    if pair.chosen.modality != pair.rejected.modality:
        issues.append(
            ValidationIssue(pair.id, "error", "modalidades distintas en chosen/rejected"),
        )
    if pair.chosen.total_cost_usd > pair.rejected.total_cost_usd * 5:
        issues.append(
            ValidationIssue(
                pair.id,
                "warning",
                f"chosen cuesta {pair.chosen.total_cost_usd:.2f} USD frente a "
                f"{pair.rejected.total_cost_usd:.2f} USD en rejected; revisar.",
            ),
        )
    return issues


def report(pairs: Iterable[PreferencePair]) -> DatasetReport:
    """Construye un :class:`DatasetReport` agregando estadísticas y problemas."""
    pair_list = list(pairs)
    n = len(pair_list)
    if n == 0:
        return DatasetReport(n_pairs=0)

    modality_counter: Counter[Modality] = Counter(p.modality for p in pair_list)
    reason_counter: Counter[PreferenceReason] = Counter(p.preference_reason for p in pair_list)

    sum_chosen_cost = sum(p.chosen.total_cost_usd for p in pair_list)
    sum_rejected_cost = sum(p.rejected.total_cost_usd for p in pair_list)
    sum_chosen_calls = sum(p.chosen.n_calls for p in pair_list)
    sum_rejected_calls = sum(p.rejected.n_calls for p in pair_list)

    issues: list[ValidationIssue] = []
    for p in pair_list:
        issues.extend(validate_pair(p))

    return DatasetReport(
        n_pairs=n,
        by_modality=dict(modality_counter),
        by_reason=dict(reason_counter),
        avg_chosen_cost_usd=sum_chosen_cost / n,
        avg_rejected_cost_usd=sum_rejected_cost / n,
        avg_cost_delta_usd=(sum_rejected_cost - sum_chosen_cost) / n,
        avg_chosen_calls=sum_chosen_calls / n,
        avg_rejected_calls=sum_rejected_calls / n,
        issues=issues,
    )
