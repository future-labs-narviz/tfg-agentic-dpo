"""CLI: construcción del split ReAct (turno-a-turno) del dataset agéntico.

Genera los pares ReAct a partir de la receta del dataset agéntico original
(mismo seed=42, mismas plantillas del catálogo) y publica el resultado como
un nuevo split en el repo HF ``airdude/tfg-datasets``.

Uso típico::

    uv run python -m tfg_dpo.cli.build_agentic_react_dataset \\
        --n-pairs 2000 \\
        --push
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tfg_dpo.config.settings import get_settings
from tfg_dpo.data.agentic import build_agentic_pairs
from tfg_dpo.data.agentic_react import expand_pairs
from tfg_dpo.utils.logging import configure_logging, get_logger
from tfg_dpo.utils.seeds import seed_everything

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)


@app.command()
def main(
    n_pairs: int = typer.Option(2_000, "--n-pairs", "-n", min=1),
    output: Path = typer.Option(
        Path("data/agentic_react_pairs.jsonl"),
        "--output",
        "-o",
        help="Fichero JSONL local con los pares turno-a-turno expandidos.",
    ),
    push: bool = typer.Option(default=False),
    seed: int | None = typer.Option(default=None),
    split: str = typer.Option(default="agentic_react_train"),
) -> None:
    """Construye y opcionalmente publica el split ReAct."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    effective_seed = seed if seed is not None else settings.random_seed
    seed_everything(effective_seed)

    log.info("agentic_react.start", n_pairs=n_pairs, seed=effective_seed)
    flat_pairs = build_agentic_pairs(n_pairs=n_pairs, seed=effective_seed)
    log.info("agentic_react.flat_built", n=len(flat_pairs))

    react_pairs = expand_pairs(flat_pairs)
    log.info("agentic_react.expanded", n_react_pairs=len(react_pairs))

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rp in react_pairs:
            fh.write(json.dumps({**rp.to_trl_dict(), "metadata": json.dumps(rp.metadata)}, ensure_ascii=False) + "\n")
    log.info("agentic_react.written", path=str(output_path))

    table = Table(title="Resumen dataset ReAct")
    table.add_column("Métrica", style="bold")
    table.add_column("Valor")
    table.add_row("flat pairs origen", str(len(flat_pairs)))
    table.add_row("turn-by-turn pairs", str(len(react_pairs)))
    table.add_row("ratio expansión", f"{len(react_pairs) / max(1, len(flat_pairs)):.2f}x")
    by_modality: dict[str, int] = {}
    for rp in react_pairs:
        mod = rp.metadata.get("modality", "?")
        by_modality[mod] = by_modality.get(mod, 0) + 1
    for mod, count in sorted(by_modality.items()):
        table.add_row(f"  {mod}", str(count))
    table.add_row("seed", str(effective_seed))
    console.print(table)

    if push:
        from datetime import UTC, datetime  # noqa: PLC0415

        from datasets import Dataset  # noqa: PLC0415
        from huggingface_hub import HfApi  # noqa: PLC0415

        token = settings.hf_token_or_raise()
        generated_at = datetime.now(tz=UTC).isoformat()
        records = []
        for rp in react_pairs:
            records.append(
                {
                    "prompt": rp.prompt,
                    "chosen": rp.chosen,
                    "rejected": rp.rejected,
                    "id": f"{rp.metadata['pair_id']}_t{rp.metadata['turn_index']:02d}",
                    "modality": rp.metadata["modality"],
                    "preference_reason": rp.metadata["preference_reason"],
                    "seed": effective_seed,
                    "generated_at": generated_at,
                    "metadata": json.dumps(rp.metadata, ensure_ascii=False),
                },
            )
        ds = Dataset.from_list(records)
        api = HfApi(token=token)
        api.create_repo(
            repo_id="airdude/tfg-datasets", repo_type="dataset",
            private=settings.hf_create_private, exist_ok=True,
        )
        ds.push_to_hub(
            repo_id="airdude/tfg-datasets",
            token=token,
            commit_message=f"Add agentic_react_train split (n={len(react_pairs)} turn-by-turn pairs from {len(flat_pairs)} flat)",
            split=split,
            private=settings.hf_create_private,
        )
        console.print("[green]Split publicado:[/green] https://huggingface.co/datasets/airdude/tfg-datasets")
    else:
        console.print(f"[cyan]Dataset escrito localmente en[/cyan] {output_path} (usa --push para subirlo al Hub)")


if __name__ == "__main__":
    app()
