"""Tests del módulo de validación de datasets."""

from __future__ import annotations

from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
)
from tfg_dpo.data.validators import DatasetReport, report, validate_pair


class TestValidatePair:
    def test_clean_pair_no_issues(self, sample_pair: PreferencePair) -> None:
        assert validate_pair(sample_pair) == []

    def test_empty_chosen_flagged(self, sample_pair: PreferencePair) -> None:
        broken = sample_pair.model_copy(
            update={
                "chosen": Trajectory(
                    id="x",
                    prompt="y",
                    modality=Modality.AGENTIC,
                    tool_calls=[],
                ),
            },
        )
        issues = validate_pair(broken)
        assert any(i.severity == "error" for i in issues)


class TestReport:
    def test_empty_dataset(self) -> None:
        r = report([])
        assert r.n_pairs == 0
        assert isinstance(r, DatasetReport)
        assert not r.has_errors

    def test_aggregates_across_modalities(self) -> None:
        traj = Trajectory(
            id="t",
            prompt="p",
            modality=Modality.AGENTIC,
            tool_calls=[
                ToolCall(tool_name="generate_image", arguments={"prompt": "x"}, cost_usd=0.02),
            ],
        )
        rejected = traj.model_copy(deep=True)
        rejected.tool_calls[0] = rejected.tool_calls[0].model_copy(
            update={"tool_name": "generate_video", "cost_usd": 0.5},
        )
        pair = PreferencePair(
            id="p1",
            prompt="p",
            modality=Modality.AGENTIC,
            chosen=traj,
            rejected=rejected,
            preference_reason=PreferenceReason.WRONG_TOOL,
        )
        r = report([pair])
        assert r.n_pairs == 1
        assert r.by_modality[Modality.AGENTIC] == 1
        assert r.by_reason[PreferenceReason.WRONG_TOOL] == 1
        assert r.avg_cost_delta_usd == pair.rejected.total_cost_usd - pair.chosen.total_cost_usd

    def test_to_dict_serializable(self, sample_pairs: list[PreferencePair]) -> None:
        r = report(sample_pairs)
        d = r.to_dict()
        assert d["n_pairs"] == len(sample_pairs)
        assert all(isinstance(k, str) for k in d["by_modality"])
        assert all(isinstance(k, str) for k in d["by_reason"])
