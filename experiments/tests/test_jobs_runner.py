"""Tests del wrapper sobre HF Jobs (sin invocar el CLI real)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tfg_dpo.jobs.runner import (
    JobSpec,
    build_uv_command,
    list_flavors,
    submit_uv_job,
)


class TestFlavors:
    def test_includes_required_gpus(self) -> None:
        flavors = set(list_flavors())
        assert {"t4-small", "a10g-large", "a100-large"} <= flavors


class TestBuildUvCommand:
    def test_default_spec(self, tmp_path: Path) -> None:
        spec = JobSpec(script_path=tmp_path / "train.py")
        cmd = build_uv_command(spec)
        assert cmd[:4] == ["hf", "jobs", "uv", "run"]
        assert "--flavor" in cmd and "t4-small" in cmd
        assert "--timeout" in cmd and "360m" in cmd
        assert "--detach" in cmd
        assert str(tmp_path / "train.py") in cmd

    def test_secrets_added(self, tmp_path: Path) -> None:
        spec = JobSpec(
            script_path=tmp_path / "train.py",
            secrets=("HF_TOKEN", "WANDB_API_KEY"),
        )
        cmd = build_uv_command(spec)
        assert cmd.count("--secrets") == 2
        assert "HF_TOKEN" in cmd
        assert "WANDB_API_KEY" in cmd

    def test_extras_translate_to_with_flags(self, tmp_path: Path) -> None:
        spec = JobSpec(script_path=tmp_path / "x.py", extras=("training",))
        cmd = build_uv_command(spec)
        assert ".[training]" in cmd

    def test_env_and_extra_args(self, tmp_path: Path) -> None:
        spec = JobSpec(
            script_path=tmp_path / "x.py",
            env={"DEBUG": "1", "BATCH": "8"},
            extra_args=("--config", "x.yaml"),
        )
        cmd = build_uv_command(spec)
        assert "DEBUG=1" in cmd
        assert "BATCH=8" in cmd
        assert "--config" in cmd
        assert "x.yaml" in cmd


class TestSubmitDryRun:
    def test_dry_run_returns_handle_without_executing(self, tmp_path: Path) -> None:
        script = tmp_path / "train.py"
        script.write_text("# training stub\n")
        spec = JobSpec(script_path=script, flavor="t4-small")
        handle = submit_uv_job(spec, dry_run=True)
        assert handle.dry_run is True
        assert handle.job_id == "DRY_RUN"
        assert handle.command[0] == "hf"

    def test_missing_script_raises_when_not_dry(self, tmp_path: Path) -> None:
        spec = JobSpec(script_path=tmp_path / "missing.py")
        with pytest.raises(FileNotFoundError):
            submit_uv_job(spec, dry_run=False)
