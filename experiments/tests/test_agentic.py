"""Tests del generador de pares agénticos."""

from __future__ import annotations

import pytest

from tfg_dpo.data.agentic import build_agentic_pairs, build_chosen_trajectory
from tfg_dpo.data.prompts import PromptCatalog, Scenario
from tfg_dpo.data.schemas import Modality, PreferencePair


class TestBuildAgenticPairs:
    def test_zero_pairs_rejected(self) -> None:
        with pytest.raises(ValueError, match="estrictamente positivo"):
            build_agentic_pairs(n_pairs=0)

    def test_no_cases_rejected(self) -> None:
        with pytest.raises(ValueError, match="al menos un PromptCase"):
            build_agentic_pairs(n_pairs=1, cases=[])

    def test_basic_generation(self) -> None:
        pairs = build_agentic_pairs(n_pairs=14, seed=42)
        assert len(pairs) == 14
        assert all(isinstance(p, PreferencePair) for p in pairs)
        assert all(p.modality is Modality.AGENTIC for p in pairs)

    def test_chosen_differs_from_rejected(self) -> None:
        pairs = build_agentic_pairs(n_pairs=14, seed=42)
        for p in pairs:
            assert p.chosen != p.rejected

    def test_seed_is_reproducible(self) -> None:
        a = build_agentic_pairs(n_pairs=7, seed=42)
        b = build_agentic_pairs(n_pairs=7, seed=42)
        assert [p.id for p in a] == [p.id for p in b]
        assert [p.chosen.tool_calls[0].tool_name for p in a] == [
            p.chosen.tool_calls[0].tool_name for p in b
        ]

    def test_metadata_includes_scenario_and_sector(self) -> None:
        pairs = build_agentic_pairs(n_pairs=PromptCatalog.total(), seed=42)
        scenarios_used = {p.metadata["scenario"] for p in pairs}
        expected = {s.value for s in PromptCatalog.scenarios()}
        assert scenarios_used == expected
        assert all("sector" in p.metadata for p in pairs)

    def test_pair_ids_unique(self) -> None:
        pairs = build_agentic_pairs(n_pairs=20, seed=42)
        ids = [p.id for p in pairs]
        assert len(set(ids)) == len(ids)

    def test_rejected_inherits_metadata(self) -> None:
        pairs = build_agentic_pairs(n_pairs=5, seed=42)
        for p in pairs:
            assert p.rejected.metadata.get("scenario") == p.metadata["scenario"]
            assert "mutation" in p.rejected.metadata


class TestBuildChosenTrajectory:
    def test_single_tool_case(self) -> None:
        import random as _random  # noqa: PLC0415

        cases = PromptCatalog.by_scenario(Scenario.PRODUCT_IMAGE)
        traj = build_chosen_trajectory(cases[0], 0, rng=_random.Random(0))
        assert traj.n_calls == 1
        assert traj.tool_calls[0].tool_name == "generate_image"

    def test_multi_tool_case(self) -> None:
        import random as _random  # noqa: PLC0415

        cases = PromptCatalog.by_scenario(Scenario.NARRATED_DEMO)
        traj = build_chosen_trajectory(cases[0], 0, rng=_random.Random(0))
        assert traj.n_calls == len(cases[0].expected_tools)
        names = [tc.tool_name for tc in traj.tool_calls]
        assert names == list(cases[0].expected_tools)

    def test_summary_contains_uri(self) -> None:
        import random as _random  # noqa: PLC0415

        cases = PromptCatalog.by_scenario(Scenario.SHORT_AD_VIDEO)
        traj = build_chosen_trajectory(cases[0], 0, rng=_random.Random(0))
        assert "hf-asset://" in traj.final_response
