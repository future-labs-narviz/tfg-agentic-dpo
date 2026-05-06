"""CLI: construcción del dataset de DPO para TTS con perturbaciones prosódicas.

Uso típico::

    uv run python -m tfg_dpo.cli.build_tts_dataset \\
        --config configs/tts_dpo.yaml \\
        --n-pairs 2000 \\
        --output data/tts_pairs.jsonl
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.experiment import load_experiment
from tfg_dpo.config.settings import get_settings
from tfg_dpo.data.hub import push_to_hub, write_jsonl
from tfg_dpo.data.tts_synth import build_tts_pairs
from tfg_dpo.data.validators import DatasetReport, report
from tfg_dpo.utils.logging import configure_logging, get_logger
from tfg_dpo.utils.seeds import seed_everything

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True),
    n_pairs: int = typer.Option(2_000, "--n-pairs", "-n", min=1),
    language: str = typer.Option("es", "--language", "-l"),
    output: Path = typer.Option(
        Path("data/tts_pairs.jsonl"),
        "--output",
        "-o",
        help="Fichero JSONL de salida.",
    ),
    push: bool = typer.Option(default=False),
    seed: int | None = typer.Option(default=None),
) -> None:
    """Construye y opcionalmente publica el dataset DPO de TTS."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    effective_seed = seed if seed is not None else settings.random_seed
    seed_everything(effective_seed)

    cfg = load_experiment(config)
    log.info(
        "tts_dataset.start",
        experiment=cfg.name,
        modality=cfg.modality,
        n_pairs=n_pairs,
        language=language,
        seed=effective_seed,
    )

    pairs = build_tts_pairs(n_pairs=n_pairs, seed=effective_seed, language=language)
    output_path = write_jsonl(pairs, output)

    rep = report(pairs)
    _render_report(rep)

    if rep.has_errors:
        log.error("tts_dataset.invalid")
        raise typer.Exit(code=1)

    if push:
        token = settings.hf_token_or_raise()
        url = push_to_hub(
            pairs,
            repo_id=cfg.data.repo_id,
            token=token,
            private=settings.hf_create_private,
            commit_message=f"Build {cfg.name} dataset (n={n_pairs}, lang={language})",
            split=cfg.data.split_train,
        )
        console.print(f"[green]Dataset publicado en[/green] {url}")
    else:
        console.print(f"[cyan]Dataset escrito en[/cyan] {output_path} (usa --push para HF Hub)")


def _render_report(rep: DatasetReport) -> None:
    table = Table(title="Resumen del dataset TTS", show_lines=False)
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    for key, value in rep.to_dict().items():
        table.add_row(key, str(value))
    console.print(table)


if __name__ == "__main__":
    app()
