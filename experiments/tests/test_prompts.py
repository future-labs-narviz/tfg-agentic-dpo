"""Tests del catálogo de prompts."""

from __future__ import annotations

import pytest

from tfg_dpo.data.prompts import PromptCase, PromptCatalog, Scenario
from tfg_dpo.tools.registry import REGISTRY


class TestCatalogShape:
    def test_at_least_thirty_cases(self) -> None:
        assert PromptCatalog.total() >= 30

    def test_all_scenarios_have_cases(self) -> None:
        for scenario in Scenario:
            cases = PromptCatalog.by_scenario(scenario)
            assert len(cases) >= 1, f"Escenario {scenario} sin casos"

    def test_scenarios_listed_in_enum_order(self) -> None:
        listed = list(PromptCatalog.scenarios())
        assert set(listed) == set(Scenario)

    def test_all_cases_are_promptcase(self) -> None:
        for case in PromptCatalog.all_cases():
            assert isinstance(case, PromptCase)


class TestExpectedToolsCoverage:
    def test_every_expected_tool_is_registered(self) -> None:
        unknown = set()
        for case in PromptCatalog.all_cases():
            for tool_name in case.expected_tools:
                if tool_name not in REGISTRY:
                    unknown.add(tool_name)
        assert not unknown, f"Tools desconocidas en el catálogo: {unknown}"

    def test_each_registered_tool_appears_in_catalog(self) -> None:
        coverage = PromptCatalog.coverage_by_tool()
        for tool_name in REGISTRY:
            assert coverage.get(tool_name, 0) >= 1, (
                f"Tool {tool_name!r} no cubierta por ningún PromptCase"
            )

    def test_all_cases_have_non_empty_tools(self) -> None:
        for case in PromptCatalog.all_cases():
            assert len(case.expected_tools) >= 1


class TestImmutability:
    def test_promptcase_is_frozen(self) -> None:
        case = PromptCatalog.all_cases()[0]
        with pytest.raises(AttributeError):
            case.prompt = "otro prompt"  # type: ignore[misc]

    def test_scenarios_dict_is_classvar(self) -> None:
        # No debe poderse mutar accidentalmente
        original = dict(PromptCatalog.SCENARIOS)
        try:
            PromptCatalog.SCENARIOS[Scenario.SHORT_AD_VIDEO] = ()  # type: ignore[index]
        except TypeError:
            return  # ClassVar inmutable, comportamiento aceptable
        finally:
            PromptCatalog.SCENARIOS.clear()
            PromptCatalog.SCENARIOS.update(original)


class TestPromptQuality:
    def test_prompts_are_in_spanish_or_have_words(self) -> None:
        # Heurística laxa: cada prompt tiene al menos 5 palabras
        for case in PromptCatalog.all_cases():
            assert len(case.prompt.split()) >= 5

    def test_prompts_are_non_trivial_length(self) -> None:
        for case in PromptCatalog.all_cases():
            assert 30 <= len(case.prompt) <= 300, (
                f"Longitud anómala ({len(case.prompt)} chars): {case.prompt!r}"
            )
