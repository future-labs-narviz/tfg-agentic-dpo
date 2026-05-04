"""Tests de utilidades transversales."""

from __future__ import annotations

import logging
from pathlib import Path

from tfg_dpo.utils.logging import configure_logging, get_logger
from tfg_dpo.utils.paths import ensure_dir, project_root, resolve_path
from tfg_dpo.utils.seeds import seed_everything


class TestPaths:
    def test_project_root_contains_pyproject(self) -> None:
        root = project_root()
        assert (root / "pyproject.toml").is_file()

    def test_resolve_relative_against_project(self) -> None:
        resolved = resolve_path("configs/agentic_dpo.yaml")
        assert resolved.is_absolute()
        assert resolved.name == "agentic_dpo.yaml"

    def test_resolve_absolute_unchanged(self, tmp_path: Path) -> None:
        assert resolve_path(tmp_path) == tmp_path.resolve()

    def test_ensure_dir_creates(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"
        result = ensure_dir(target)
        assert result.is_dir()
        assert result == target.resolve()


class TestSeeds:
    def test_seed_returns_value(self) -> None:
        assert seed_everything(123, deterministic_torch=False) == 123

    def test_seeds_random_module(self) -> None:
        import random as _random  # noqa: PLC0415

        seed_everything(7, deterministic_torch=False)
        a = [_random.random() for _ in range(5)]
        seed_everything(7, deterministic_torch=False)
        b = [_random.random() for _ in range(5)]
        assert a == b


class TestLogging:
    def test_get_logger_returns_bound_logger(self) -> None:
        configure_logging(level="INFO", fmt="json")
        log = get_logger("tfg_dpo.tests")
        assert log is not None
        log.info("test.event", key="value")

    def test_console_format_does_not_raise(self) -> None:
        configure_logging(level="DEBUG", fmt="console")
        log = get_logger(__name__)
        log.debug("debug.event", n=1)
        log.warning("warning.event", reason="test")
        # Si llegamos aquí, el formato es válido.
        assert logging.getLogger().level == logging.DEBUG
