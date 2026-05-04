"""Tests de los esquemas Pydantic de datasets de preferencias."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)


class TestToolCall:
    def test_default_values(self) -> None:
        tc = ToolCall(tool_name="x")
        assert tc.success is True
        assert tc.cost_usd == 0.0
        assert tc.arguments == {}

    def test_negative_cost_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ToolCall(tool_name="x", cost_usd=-1.0)


class TestTrajectory:
    def test_total_cost_aggregates(self, sample_trajectory: Trajectory) -> None:
        assert sample_trajectory.total_cost_usd == pytest.approx(0.6, abs=1e-6)
        assert sample_trajectory.n_calls == 2
        assert sample_trajectory.status is TrajectoryStatus.SUCCESS

    def test_immutable_modality(self, sample_trajectory: Trajectory) -> None:
        # Modificar tool_calls in-place sigue permitido (no frozen)
        sample_trajectory.tool_calls.append(
            ToolCall(tool_name="y", arguments={}, output={}),
        )
        assert sample_trajectory.n_calls == 3


class TestPreferencePair:
    def test_modalities_must_match(self, sample_trajectory: Trajectory) -> None:
        rejected = sample_trajectory.model_copy(deep=True)
        rejected.modality = Modality.IMAGE
        with pytest.raises(ValidationError, match="no coinciden"):
            PreferencePair(
                id="p1",
                prompt="x",
                modality=Modality.AGENTIC,
                chosen=sample_trajectory,
                rejected=rejected,
                preference_reason=PreferenceReason.WRONG_TOOL,
            )

    def test_chosen_and_rejected_must_differ(self, sample_trajectory: Trajectory) -> None:
        with pytest.raises(ValidationError, match="idénticas"):
            PreferencePair(
                id="p1",
                prompt="x",
                modality=Modality.AGENTIC,
                chosen=sample_trajectory,
                rejected=sample_trajectory.model_copy(deep=True),
                preference_reason=PreferenceReason.WRONG_TOOL,
            )

    def test_to_trl_dict_format(self, sample_pair: PreferencePair) -> None:
        d = sample_pair.to_trl_dict()
        assert set(d) == {"prompt", "chosen", "rejected"}
        chosen_obj = json.loads(d["chosen"])
        assert "tool_calls" in chosen_obj
        assert isinstance(chosen_obj["tool_calls"], list)

    def test_extra_fields_forbidden(self, sample_trajectory: Trajectory) -> None:
        with pytest.raises(ValidationError):
            PreferencePair(
                id="p1",
                prompt="x",
                modality=Modality.AGENTIC,
                chosen=sample_trajectory,
                rejected=sample_trajectory.model_copy(deep=True, update={"id": "other"}),
                preference_reason=PreferenceReason.WRONG_TOOL,
                unknown_field=123,  # type: ignore[call-arg]
            )
