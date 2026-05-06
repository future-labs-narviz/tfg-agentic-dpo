"""Tests del módulo de mutaciones."""

from __future__ import annotations

import random

import pytest

from tfg_dpo.data.mutations import (
    MUTATIONS,
    BadValueMutation,
    MissingArgMutation,
    Mutation,
    MutationError,
    OverEngineerMutation,
    RedundantCallMutation,
    WrongOrderMutation,
    WrongToolMutation,
    applicable_mutations,
    sample_mutation,
)
from tfg_dpo.data.schemas import (
    Modality,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
)


@pytest.fixture
def empty_trajectory() -> Trajectory:
    return Trajectory(
        id="empty",
        prompt="placeholder",
        modality=Modality.AGENTIC,
        tool_calls=[],
        status=TrajectoryStatus.SUCCESS,
    )


@pytest.fixture
def single_call_trajectory() -> Trajectory:
    return Trajectory(
        id="single",
        prompt="placeholder",
        modality=Modality.AGENTIC,
        tool_calls=[
            ToolCall(
                tool_name="generate_video",
                arguments={"prompt": "x", "width": 480, "height": 480, "num_inference_steps": 50},
                output={},
                cost_usd=0.5,
            ),
        ],
    )


class TestRegistry:
    def test_six_mutations_registered(self) -> None:
        assert len(MUTATIONS) == 6

    def test_each_has_unique_name(self) -> None:
        names = [m.name for m in MUTATIONS]
        assert len(set(names)) == len(names)


class TestApplicability:
    def test_empty_trajectory_no_applicable(self, empty_trajectory: Trajectory) -> None:
        assert applicable_mutations(empty_trajectory) == []

    def test_sample_mutation_raises_on_empty(
        self,
        empty_trajectory: Trajectory,
        rng: random.Random,
    ) -> None:
        with pytest.raises(MutationError):
            sample_mutation(empty_trajectory, rng=rng)

    def test_single_call_supports_subset(self, single_call_trajectory: Trajectory) -> None:
        names = {m.name for m in applicable_mutations(single_call_trajectory)}
        assert "wrong_tool" in names
        assert "missing_arg" in names
        assert "bad_value" in names
        assert "redundant_call" in names
        assert "wrong_order" not in names  # requiere ≥2 calls


class TestEachMutation:
    @pytest.mark.parametrize(
        "mutation_cls",
        [
            WrongToolMutation,
            MissingArgMutation,
            BadValueMutation,
            RedundantCallMutation,
            OverEngineerMutation,
        ],
    )
    def test_apply_produces_distinct_trajectory(
        self,
        mutation_cls: type[Mutation],
        single_call_trajectory: Trajectory,
        rng: random.Random,
    ) -> None:
        mutation = mutation_cls()
        if not mutation.is_applicable(single_call_trajectory):
            pytest.skip(f"{mutation.name} no aplica a single_call_trajectory")
        mutated = mutation.apply(single_call_trajectory, rng=rng)
        assert mutated != single_call_trajectory

    def test_wrong_order_requires_two_calls(
        self,
        single_call_trajectory: Trajectory,
        rng: random.Random,
    ) -> None:
        with pytest.raises(MutationError):
            WrongOrderMutation().apply(single_call_trajectory, rng=rng)

    def test_redundant_call_increases_length(
        self,
        single_call_trajectory: Trajectory,
        rng: random.Random,
    ) -> None:
        mutated = RedundantCallMutation().apply(single_call_trajectory, rng=rng)
        assert mutated.n_calls == single_call_trajectory.n_calls + 1

    def test_over_engineer_inflates_cost(
        self,
        single_call_trajectory: Trajectory,
        rng: random.Random,
    ) -> None:
        mutated = OverEngineerMutation().apply(single_call_trajectory, rng=rng)
        assert mutated.total_cost_usd > single_call_trajectory.total_cost_usd
