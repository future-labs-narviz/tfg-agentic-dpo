"""Tests del cargador de datasets para DPO."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tfg_dpo.training.dataset_loader import (
    REQUIRED_COLUMNS,
    load_jsonl_dataset,
    prepare_dpo_dataset,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8",
    )


def _record(i: int) -> dict:
    return {
        "id": f"pair_{i:05d}",
        "prompt": f"prompt {i}",
        "chosen": json.dumps({"tool_calls": [{"tool_name": "x"}]}),
        "rejected": json.dumps({"tool_calls": [{"tool_name": "y"}]}),
        "modality": "agentic",
        "preference_reason": "wrong_tool",
        "seed": 42 + i,
        "generated_at": "2026-05-04T17:00:00Z",
        "metadata": json.dumps({"scenario": "ad_video"}),
    }


class TestLoadJsonl:
    def test_load_existing(self, tmp_path: Path) -> None:
        path = tmp_path / "pairs.jsonl"
        _write_jsonl(path, [_record(i) for i in range(5)])
        ds = load_jsonl_dataset(path)
        assert len(ds) == 5
        assert "prompt" in ds.column_names

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_jsonl_dataset(tmp_path / "missing.jsonl")


class TestPrepareDpoDataset:
    def test_keeps_required_columns_only(self, tmp_path: Path) -> None:
        path = tmp_path / "pairs.jsonl"
        _write_jsonl(path, [_record(i) for i in range(4)])
        ds = load_jsonl_dataset(path)
        prepared = prepare_dpo_dataset(ds)
        assert set(prepared.column_names) == set(REQUIRED_COLUMNS)

    def test_truncate_max_samples(self, tmp_path: Path) -> None:
        path = tmp_path / "pairs.jsonl"
        _write_jsonl(path, [_record(i) for i in range(10)])
        ds = load_jsonl_dataset(path)
        prepared = prepare_dpo_dataset(ds, max_samples=3)
        assert len(prepared) == 3

    def test_missing_columns_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.jsonl"
        bad = [{"foo": "bar", "prompt": "x"} for _ in range(2)]
        _write_jsonl(path, bad)
        ds = load_jsonl_dataset(path)
        with pytest.raises(ValueError, match="columnas requeridas"):
            prepare_dpo_dataset(ds)
