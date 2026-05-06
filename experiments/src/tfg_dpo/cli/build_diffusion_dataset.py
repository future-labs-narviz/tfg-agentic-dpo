"""CLI: construcción del dataset Diffusion-DPO desde Pick-a-Pic v2.

Uso típico::

    uv run python -m tfg_dpo.cli.build_diffusion_dataset \\
        --config configs/diffusion_dpo_ernie.yaml \\
        --max-samples 10000 \\
        --output data/pickapic_pairs.jsonl

Por defecto descarga el split ``train`` de ``yuvalkirstain/pickapic_v2_no_images``
en streaming. Añadir ``--push`` requiere un ``HF_TOKEN`` válido.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.experiment import load_experiment
from tfg_dpo.config.settings import get_settings
from tfg_dpo.data.hub import push_to_hub, write_jsonl
from tfg_dpo.data.pickapic import PickAPicConfig, build_pickapic_pairs
from tfg_dpo.data.validators import DatasetReport, report
from tfg_dpo.utils.logging import configure_logging, get_logger
from tfg_dpo.utils.seeds import seed_everything

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True),
    max_samples: int = typer.Option(10_000, "--max-samples", "-n", min=1),
    min_score_margin: float = typer.Option(1.0, "--min-margin", min=0.0),
    output: Path = typer.Option(
        Path("data/pickapic_pairs.jsonl"),
        "--output",
        "-o",
        help="Fichero JSONL de salida.",
    ),
    streaming: bool = typer.Option(default=True, help="Streaming desde HF Hub."),
    push: bool = typer.Option(
        default=False,
        help="Si se especifica, sube el dataset al repo HF declarado en el config.",
    ),
    seed: int | None = typer.Option(default=None),
) -> None:
    """Construye y opcionalmente publica el dataset Diffusion-DPO."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    seed_everything(seed if seed is not None else settings.random_seed)

    cfg = load_experiment(config)
    log.info(
        "diffusion_dataset.start",
        experiment=cfg.name,
        modality=cfg.modality,
        max_samples=max_samples,
        min_margin=min_score_margin,
    )

    pickapic_cfg = PickAPicConfig(
        max_samples=max_samples,
        min_score_margin=min_score_margin,
        streaming=streaming,
    )
    pairs = build_pickapic_pairs(pickapic_cfg)
    log.info("diffusion_dataset.collected", n=len(pairs))

    output_path = write_jsonl(pairs, output)
    rep = report(pairs)
    _render_report(rep)

    if rep.has_errors:
        log.error("diffusion_dataset.invalid")
        raise typer.Exit(code=1)

    if push:
        token = settings.hf_token_or_raise()
        url = push_to_hub(
            pairs,
            repo_id=cfg.data.repo_id,
            token=token,
            private=settings.hf_create_private,
            commit_message=f"Build {cfg.name} dataset (n={len(pairs)})",
            split=cfg.data.split_train,
        )
        console.print(f"[green]Dataset publicado en[/green] {url}")
    else:
        console.print(f"[cyan]Dataset escrito en[/cyan] {output_path} (usa --push para HF Hub)")


def _render_report(rep: DatasetReport) -> None:
    table = Table(title="Resumen del dataset Pick-a-Pic", show_lines=False)
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    for key, value in rep.to_dict().items():
        table.add_row(key, str(value))
    console.print(table)


if __name__ == "__main__":
    app()
