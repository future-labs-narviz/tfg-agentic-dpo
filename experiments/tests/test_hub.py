"""Tests de utilidades de I/O local del módulo data.hub.

La subida real al Hub se prueba en tests marcados como ``integration``; aquí
solo cubrimos la serialización JSONL y la conversión a records.
"""

from __future__ import annotations

import json
from pathlib import Path

from tfg_dpo.data.hub import pairs_to_records, read_jsonl, write_jsonl
from tfg_dpo.data.schemas import PreferencePair


class TestPairsToRecords:
    def test_basic_shape(self, sample_pairs: list[PreferencePair]) -> None:
        records = pairs_to_records(sample_pairs)
        assert len(records) == len(sample_pairs)
        first = records[0]
        for key in ("prompt", "chosen", "rejected", "id", "modality", "preference_reason"):
            assert key in first

    def test_chosen_and_rejected_are_json(self, sample_pair: PreferencePair) -> None:
        rec = pairs_to_records([sample_pair])[0]
        chosen_obj = json.loads(rec["chosen"])
        rejected_obj = json.loads(rec["rejected"])
        assert "tool_calls" in chosen_obj
        assert "tool_calls" in rejected_obj


class TestJsonlRoundtrip:
    def test_write_and_read(
        self,
        sample_pairs: list[PreferencePair],
        tmp_jsonl: Path,
    ) -> None:
        path = write_jsonl(sample_pairs, tmp_jsonl)
        assert path.is_file()
        loaded = read_jsonl(path)
        assert len(loaded) == len(sample_pairs)
        assert loaded[0]["id"] == sample_pairs[0].id
