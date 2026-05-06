"""Tests del generador sintético de pares de TTS."""

from __future__ import annotations

import pytest

from tfg_dpo.data.schemas import Modality, PreferenceReason
from tfg_dpo.data.tts_synth import (
    DEFAULT_TEXTS_EN,
    DEFAULT_TEXTS_ES,
    TTSPerturbation,
    build_tts_pairs,
)


class TestBuildTTSPairs:
    def test_zero_pairs_rejected(self) -> None:
        with pytest.raises(ValueError, match="estrictamente positivo"):
            build_tts_pairs(n_pairs=0)

    def test_empty_texts_rejected(self) -> None:
        with pytest.raises(ValueError, match="al menos un texto"):
            build_tts_pairs(n_pairs=1, texts=[])

    def test_empty_perturbations_rejected(self) -> None:
        with pytest.raises(ValueError, match="al menos una perturbación"):
            build_tts_pairs(n_pairs=1, perturbations=[])

    def test_basic_generation(self) -> None:
        pairs = build_tts_pairs(n_pairs=8, seed=42)
        assert len(pairs) == 8
        assert all(p.modality is Modality.TTS for p in pairs)

    def test_chosen_differs_from_rejected(self) -> None:
        pairs = build_tts_pairs(n_pairs=8, seed=42)
        for p in pairs:
            assert p.chosen != p.rejected

    def test_seed_reproducible(self) -> None:
        a = build_tts_pairs(n_pairs=5, seed=7)
        b = build_tts_pairs(n_pairs=5, seed=7)
        assert [p.id for p in a] == [p.id for p in b]
        assert [p.metadata["perturbation"] for p in a] == [p.metadata["perturbation"] for p in b]

    def test_default_text_catalog_es(self) -> None:
        pairs = build_tts_pairs(n_pairs=len(DEFAULT_TEXTS_ES), seed=42)
        chosen_texts = {p.chosen.tool_calls[0].arguments["text"] for p in pairs}
        assert chosen_texts == set(DEFAULT_TEXTS_ES)

    def test_english_catalog_when_lang_en(self) -> None:
        pairs = build_tts_pairs(n_pairs=len(DEFAULT_TEXTS_EN), seed=42, language="en")
        chosen_texts = {p.chosen.tool_calls[0].arguments["text"] for p in pairs}
        assert chosen_texts == set(DEFAULT_TEXTS_EN)


class TestPerturbations:
    def test_speed_off_only(self) -> None:
        pairs = build_tts_pairs(
            n_pairs=20,
            seed=42,
            perturbations=[TTSPerturbation.SPEED_OFF],
        )
        for p in pairs:
            rejected_speed = p.rejected.tool_calls[0].arguments["speed"]
            assert rejected_speed in {0.5, 1.8}
            assert p.preference_reason is PreferenceReason.PROSODY_OFF

    def test_pitch_off_only(self) -> None:
        pairs = build_tts_pairs(
            n_pairs=20,
            seed=42,
            perturbations=[TTSPerturbation.PITCH_OFF],
        )
        for p in pairs:
            pitch = p.rejected.tool_calls[0].arguments["pitch_semitones"]
            assert pitch in {-10.0, 10.0}

    def test_wrong_language_only(self) -> None:
        pairs = build_tts_pairs(
            n_pairs=10,
            seed=42,
            perturbations=[TTSPerturbation.WRONG_LANGUAGE],
            language="es",
        )
        for p in pairs:
            assert p.rejected.tool_calls[0].arguments["language"] == "en"
            assert p.preference_reason is PreferenceReason.WRONG_LANGUAGE

    def test_text_drop_only(self) -> None:
        pairs = build_tts_pairs(
            n_pairs=10,
            seed=42,
            perturbations=[TTSPerturbation.TEXT_DROP],
        )
        for p in pairs:
            chosen_text = p.chosen.tool_calls[0].arguments["text"]
            rejected_text = p.rejected.tool_calls[0].arguments["text"]
            assert len(rejected_text) <= len(chosen_text)
            assert p.preference_reason is PreferenceReason.TEXT_DROP


class TestMetadata:
    def test_pair_metadata_complete(self) -> None:
        pairs = build_tts_pairs(n_pairs=4, seed=42, language="es")
        for p in pairs:
            assert p.metadata["language"] == "es"
            assert p.metadata["perturbation"] in {pp.value for pp in TTSPerturbation}
            assert p.rejected.metadata["perturbation"] == p.metadata["perturbation"]
