"""Tests del loader Pick-a-Pic v2.

Los tests trabajan sobre records sintéticos en memoria; no descargan el
dataset real. La integración con HF Hub se valida en tests marcados como
``integration``.
"""

from __future__ import annotations

import pytest

from tfg_dpo.data.pickapic import (
    PickAPicConfig,
    PickAPicLoader,
    PickAPicSample,
    build_pickapic_pairs,
    sample_to_pair,
)
from tfg_dpo.data.schemas import Modality, PreferenceReason


def _record(
    *,
    caption: str = "a serene mountain landscape at sunrise",
    label_0: float = 1.0,
    label_1: float = 0.0,
    score_0: float = 5.5,
    score_1: float = 3.2,
    url_0: str = "https://example.com/a.jpg",
    url_1: str = "https://example.com/b.jpg",
    uid_0: str = "uid-a",
    uid_1: str = "uid-b",
) -> dict:
    return {
        "caption": caption,
        "label_0": label_0,
        "label_1": label_1,
        "image_0_score": score_0,
        "image_1_score": score_1,
        "jpg_0_url": url_0,
        "jpg_1_url": url_1,
        "image_0_uid": uid_0,
        "image_1_uid": uid_1,
    }


class TestExtraction:
    def test_chosen_index_zero(self) -> None:
        loader = PickAPicLoader(PickAPicConfig(min_score_margin=0.0))
        samples = list(loader.from_records([_record(label_0=1.0, label_1=0.0)]))
        assert len(samples) == 1
        assert samples[0].chosen_uri == "https://example.com/a.jpg"
        assert samples[0].rejected_uri == "https://example.com/b.jpg"

    def test_chosen_index_one(self) -> None:
        loader = PickAPicLoader(PickAPicConfig(min_score_margin=0.0))
        rec = _record(label_0=0.0, label_1=1.0, score_0=2.0, score_1=4.0)
        samples = list(loader.from_records([rec]))
        assert samples[0].chosen_uri == "https://example.com/b.jpg"
        assert samples[0].rejected_uri == "https://example.com/a.jpg"

    def test_ties_dropped_by_default(self) -> None:
        loader = PickAPicLoader(PickAPicConfig())
        rec = _record(label_0=0.5, label_1=0.5)
        samples = list(loader.from_records([rec]))
        assert samples == []

    def test_missing_url_skipped(self) -> None:
        loader = PickAPicLoader(PickAPicConfig(min_score_margin=0.0))
        rec = _record(url_0="")
        assert list(loader.from_records([rec])) == []


class TestFilters:
    def test_min_margin_filter(self) -> None:
        cfg = PickAPicConfig(min_score_margin=2.0)
        loader = PickAPicLoader(cfg)
        records = [
            _record(score_0=3.0, score_1=2.5),  # margin 0.5 → descartado
            _record(score_0=5.0, score_1=2.0),  # margin 3.0 → aceptado
        ]
        samples = list(loader.from_records(records))
        assert len(samples) == 1
        assert samples[0].score_margin == pytest.approx(3.0)

    def test_max_samples_limit(self) -> None:
        cfg = PickAPicConfig(max_samples=2, min_score_margin=0.0)
        loader = PickAPicLoader(cfg)
        records = [_record() for _ in range(10)]
        samples = list(loader.from_records(records))
        assert len(samples) == 2


class TestSampleToPair:
    def test_basic_conversion(self) -> None:
        sample = PickAPicSample(
            prompt="a city skyline at night",
            chosen_uri="hf://chosen.jpg",
            rejected_uri="hf://rejected.jpg",
            score_margin=2.5,
            chosen_uid="c-1",
            rejected_uid="r-1",
        )
        pair = sample_to_pair(sample, idx=0)
        assert pair.modality is Modality.IMAGE
        assert pair.preference_reason is PreferenceReason.HUMAN_PREFERENCE
        assert pair.chosen.tool_calls[0].output["uri"] == "hf://chosen.jpg"
        assert pair.rejected.tool_calls[0].output["uri"] == "hf://rejected.jpg"
        assert pair.metadata["score_margin"] == pytest.approx(2.5)


class TestBuildFromRecords:
    def test_end_to_end(self) -> None:
        records = [_record(score_0=4.0 + i, score_1=2.0, caption=f"prompt {i}") for i in range(5)]
        cfg = PickAPicConfig(min_score_margin=0.5)
        pairs = build_pickapic_pairs(cfg, records=records)
        assert len(pairs) == 5
        assert all(p.modality is Modality.IMAGE for p in pairs)
        assert {p.id for p in pairs} == {f"pickapic_{i:06d}" for i in range(5)}
