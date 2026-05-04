# Makefile para el paquete tfg_dpo
#
# Tareas comunes durante el desarrollo y la fase experimental del TFG.
# Todas las invocaciones se canalizan a través de uv para asegurar el uso del
# entorno virtual del proyecto.

.PHONY: help install install-all install-training install-eval \
        lint format type test test-fast smoke clean precommit-install \
        precommit-run dataset-agentic show-config

PYTHON ?= python3.11
UV     ?= uv

# ──────────────────────────────────────────────────────────────────────────────
help:  ## Muestra esta ayuda.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ───────────────────────────── instalación ────────────────────────────────────
install:  ## Instala dependencias core + dev (sin training).
	$(UV) sync --extra dev

install-training:  ## Instala extras de entrenamiento (torch, trl, peft, diffusers).
	$(UV) sync --extra dev --extra training

install-eval:  ## Instala extras de evaluación (torchmetrics, pandas, sklearn).
	$(UV) sync --extra dev --extra eval

install-all:  ## Instala todos los extras.
	$(UV) sync --extra all

# ─────────────────────────────── calidad ──────────────────────────────────────
lint:  ## Ejecuta ruff check + mypy.
	$(UV) run ruff check src tests
	$(UV) run mypy src

format:  ## Aplica ruff format y autofix.
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

type:  ## Solo mypy.
	$(UV) run mypy src

# ──────────────────────────────── tests ───────────────────────────────────────
test:  ## Ejecuta toda la suite (incluye marks lentos y de integración).
	$(UV) run pytest

test-fast:  ## Solo tests rápidos sin red ni GPU.
	$(UV) run pytest -m "not slow and not gpu and not integration"

# ───────────────────────────── pre-commit ─────────────────────────────────────
precommit-install:  ## Instala los hooks de pre-commit.
	$(UV) run pre-commit install

precommit-run:  ## Ejecuta pre-commit sobre todos los ficheros.
	$(UV) run pre-commit run --all-files

# ──────────────────────────────── tareas ──────────────────────────────────────
smoke:  ## Smoke test mínimo (carga modelo pequeño, sin gasto significativo).
	$(UV) run python -m tfg_dpo.cli.smoke_test

dataset-agentic:  ## Genera el dataset agéntico de tool calling.
	$(UV) run python -m tfg_dpo.cli.build_agentic_dataset --config configs/agentic_dpo.yaml

show-config:  ## Muestra la configuración resuelta (settings + experiment).
	$(UV) run python -m tfg_dpo.cli.show_config --config configs/agentic_dpo.yaml

# ──────────────────────────────── limpieza ────────────────────────────────────
clean:  ## Limpia caches y artefactos de build.
	rm -rf .venv build dist .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
