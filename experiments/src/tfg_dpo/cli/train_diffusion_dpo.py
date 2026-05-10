"""CLI: entrenamiento Diffusion-DPO sobre ERNIE-Image.

Implementa la pérdida Diffusion-DPO de Wallace et al. (2024) sobre el UNet
del pipeline objetivo. Por defecto usa ``baidu/ERNIE-Image`` con LoRA r=16
sobre los proyectores ``to_q``, ``to_k``, ``to_v``, ``to_out.0``.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.experiment import load_experiment
from tfg_dpo.config.settings import get_settings
from tfg_dpo.training.diffusion_dpo import DiffusionDPOSummary, run_diffusion_dpo_training
from tfg_dpo.utils.logging import configure_logging, get_logger

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True),
    output: Path = typer.Option(
        Path("checkpoints/diffusion_dpo"),
        "--output",
        "-o",
    ),
    local_jsonl: Path | None = typer.Option(
        default=None,
        help="JSONL local con pares Pick-a-Pic (alternativo al Hub).",
    ),
    push: bool = typer.Option(default=True),
    n_steps: int | None = typer.Option(
        default=None,
        help="Número máximo de pasos. Si None, se calcula desde num_epochs.",
    ),
    report_to: str = typer.Option(default="none"),
) -> None:
    """Ejecuta el entrenamiento Diffusion-DPO end-to-end."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)

    cfg = load_experiment(config)
    if cfg.modality != "image":
        msg = f"Este CLI solo acepta configs con modality='image', recibido {cfg.modality!r}."
        raise typer.BadParameter(msg)

    token = settings.hf_token if settings.has_hf_token else None
    if push and token is None:
        msg = "push activado pero HF_TOKEN no presente."
        raise typer.BadParameter(msg)

    log.info("cli.train_diffusion_dpo.start", config=str(config), output=str(output))
    summary = run_diffusion_dpo_training(
        cfg,
        output_dir=output,
        local_jsonl=local_jsonl,
        hub_token=token.get_secret_value() if token else None,
        n_steps=n_steps,
        report_to=report_to,
    )
    _render_summary(summary)


def _render_summary(summary: DiffusionDPOSummary) -> None:
    table = Table(title="Resumen del entrenamiento Diffusion-DPO")
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    table.add_row("run_name", summary.run_name)
    table.add_row("output_dir", str(summary.output_dir))
    table.add_row("n_steps", str(summary.n_steps))
    table.add_row(
        "avg_loss", f"{summary.avg_loss:.4f}" if summary.avg_loss == summary.avg_loss else "n/a"
    )
    table.add_row("pushed_repo", summary.pushed_repo or "(no push)")
    console.print(table)


if __name__ == "__main__":
    app()
