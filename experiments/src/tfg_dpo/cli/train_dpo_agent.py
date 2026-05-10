"""CLI: entrenamiento DPO agéntico sobre Qwen3.6-27B-FP8.

Uso típico (en HF Jobs A100)::

    uv run python -m tfg_dpo.cli.train_dpo_agent \\
        --config configs/agentic_dpo.yaml \\
        --output checkpoints/agentic-qwen36-r16-beta01

Para validación local (con un modelo pequeño y dataset truncado)::

    uv run python -m tfg_dpo.cli.train_dpo_agent \\
        --config configs/agentic_dpo.yaml \\
        --local-jsonl data/agentic_pairs.jsonl \\
        --no-push
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.experiment import load_experiment
from tfg_dpo.config.settings import get_settings
from tfg_dpo.training.dpo_agent import TrainingSummary, run_dpo_training
from tfg_dpo.utils.logging import configure_logging, get_logger

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True),
    output: Path = typer.Option(
        Path("checkpoints/dpo_agent"),
        "--output",
        "-o",
        help="Directorio para checkpoints y logs.",
    ),
    local_jsonl: Path | None = typer.Option(
        default=None,
        help="JSONL local con pares de entrenamiento (alternativo al Hub).",
    ),
    push: bool = typer.Option(default=True, help="Sube el checkpoint final al Hub."),
    quantization: str | None = typer.Option(
        default=None,
        help="Cuantización para ahorro de memoria: '8bit' o '4bit' (Linux + bnb).",
    ),
    report_to: str = typer.Option(
        default="none",
        help="Backend de reporting: none / tensorboard / wandb / trackio.",
    ),
) -> None:
    """Ejecuta el entrenamiento DPO agéntico de extremo a extremo."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)

    cfg = load_experiment(config)
    if cfg.modality != "agentic":
        msg = f"Este CLI solo acepta configs con modality='agentic', recibido {cfg.modality!r}."
        raise typer.BadParameter(msg)

    token = settings.hf_token if settings.has_hf_token else None
    if push and token is None:
        msg = "push activado pero HF_TOKEN no presente. Usa --no-push o configura .env."
        raise typer.BadParameter(msg)

    log.info("cli.train_dpo_agent.start", config=str(config), output=str(output))
    summary = run_dpo_training(
        cfg,
        output_dir=output,
        local_jsonl=local_jsonl,
        hub_token=token.get_secret_value() if token else None,
        quantization=quantization,
        report_to=report_to,
    )
    _render_summary(summary)


def _render_summary(summary: TrainingSummary) -> None:
    table = Table(title="Resumen del entrenamiento")
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    table.add_row("run_name", summary.run_name)
    table.add_row("output_dir", str(summary.output_dir))
    table.add_row("train_runtime_s", f"{summary.train_runtime_s:.1f}")
    table.add_row("samples_per_second", f"{summary.train_samples_per_second:.2f}")
    table.add_row("final_loss", f"{summary.final_loss:.4f}" if summary.final_loss else "-")
    table.add_row("pushed_repo", summary.pushed_repo or "(no push)")
    console.print(table)


if __name__ == "__main__":
    app()
