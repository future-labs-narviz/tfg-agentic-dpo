"""Fixtures compartidas para la suite pytest."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import pytest

from tfg_dpo.data.agentic import build_agentic_pairs
from tfg_dpo.data.schemas import (
    Modality,
    PreferencePair,
    PreferenceReason,
    ToolCall,
    Trajectory,
)


@pytest.fixture
def rng() -> random.Random:
    """RNG con semilla determinista para tests reproducibles."""
    return random.Random(1234)


@pytest.fixture
def sample_trajectory() -> Trajectory:
    """Una trayectoria sencilla con dos tool calls (vídeo + música)."""
    return Trajectory(
        id="sample-00001",
        prompt="Genera un anuncio breve con música ambiente.",
        modality=Modality.AGENTIC,
        tool_calls=[
            ToolCall(
                tool_name="generate_video",
                arguments={
                    "prompt": "anuncio breve",
                    "duration_s": 5.0,
                    "fps": 24,
                    "width": 480,
                    "height": 480,
                    "num_inference_steps": 50,
                },
                output={"asset_id": "abc"},
                cost_usd=0.5,
            ),
            ToolCall(
                tool_name="generate_music",
                arguments={"prompt": "ambient", "duration_s": 5.0},
                output={"asset_id": "def"},
                cost_usd=0.1,
            ),
        ],
    )


@pytest.fixture
def sample_pair(sample_trajectory: Trajectory) -> PreferencePair:
    """Par de preferencia sintético con razón conocida."""
    rejected = sample_trajectory.model_copy(deep=True)
    rejected.id = "sample-00001-rejected"
    rejected.tool_calls[0] = rejected.tool_calls[0].model_copy(
        update={"tool_name": "generate_image"},
    )
    return PreferencePair(
        id="pair_test_001",
        prompt=sample_trajectory.prompt,
        modality=Modality.AGENTIC,
        chosen=sample_trajectory,
        rejected=rejected,
        preference_reason=PreferenceReason.WRONG_TOOL,
    )


@pytest.fixture
def sample_pairs() -> list[PreferencePair]:
    """Conjunto pequeño de pares construido por el generador real."""
    return build_agentic_pairs(n_pairs=14, seed=2025)


@pytest.fixture
def tmp_jsonl(tmp_path: Path) -> Iterator[Path]:
    """Path temporal para escribir/leer JSONL en tests."""
    yield tmp_path / "pairs.jsonl"
