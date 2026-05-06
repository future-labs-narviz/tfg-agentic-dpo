"""CLI: construcción del dataset agéntico de tool calling.

Uso típico::

    uv run python -m tfg_dpo.cli.build_agentic_dataset \\
        --config configs/agentic_dpo.yaml \\
        --n-pairs 1000 \\
        --output data/agentic_pairs.jsonl

Por defecto **no** sube nada al Hub; añadir ``--push`` requiere un ``HF_TOKEN``
válido en el entorno.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.experiment import load_experiment
from tfg_dpo.config.settings import get_settings
from tfg_dpo.data.agentic import build_agentic_pairs
from tfg_dpo.data.hub import push_to_hub, write_jsonl
from tfg_dpo.data.validators import DatasetReport, report
from tfg_dpo.utils.logging import configure_logging, get_logger
from tfg_dpo.utils.seeds import seed_everything

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True),
    n_pairs: int = typer.Option(1000, "--n-pairs", "-n", min=1),
    output: Path = typer.Option(
        Path("data/agentic_pairs.jsonl"),
        "--output",
        "-o",
        help="Fichero JSONL de salida.",
    ),
    push: bool = typer.Option(
        default=False,
        help="Si se especifica, sube el dataset al repo HF declarado en el config.",
    ),
    seed: int | None = typer.Option(
        default=None,
        help="Semilla aleatoria; por defecto se toma de Settings.",
    ),
) -> None:
    """Construye y opcionalmente publica el dataset de preferencias agénticas."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    effective_seed = seed if seed is not None else settings.random_seed
    seed_everything(effective_seed)

    cfg = load_experiment(config)
    log.info(
        "dataset.start",
        experiment=cfg.name,
        modality=cfg.modality,
        n_pairs=n_pairs,
        seed=effective_seed,
    )

    pairs = build_agentic_pairs(n_pairs=n_pairs, seed=effective_seed)
    output_path = write_jsonl(pairs, output)

    rep = report(pairs)
    _render_report(rep)

    if rep.has_errors:
        log.error("dataset.invalid", n_errors=sum(1 for i in rep.issues if i.severity == "error"))
        raise typer.Exit(code=1)

    if push:
        token = settings.hf_token_or_raise()
        url = push_to_hub(
            pairs,
            repo_id=cfg.data.repo_id,
            token=token,
            private=settings.hf_create_private,
            commit_message=f"Build {cfg.name} dataset (n={n_pairs}, seed={effective_seed})",
        )
        console.print(f"[green]Dataset publicado en[/green] {url}")
    else:
        console.print(
            f"[cyan]Dataset escrito localmente en[/cyan] {output_path} "
            "(usa --push para subirlo al Hub)",
        )


def _render_report(rep: DatasetReport) -> None:
    """Renderiza el resumen en consola con rich."""
    table = Table(title="Resumen del dataset", show_lines=False)
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    for key, value in rep.to_dict().items():
        table.add_row(key, str(value))
    console.print(table)


if __name__ == "__main__":
    app()
