"""CLI: smoke test del paquete sin tocar la red ni la GPU.

Comprueba que:
  1. El registro de herramientas tiene las 5 tools esperadas.
  2. El generador agéntico produce pares válidos a partir del catálogo.
  3. El loader de Pick-a-Pic procesa records sintéticos correctamente.
  4. El generador TTS sintético produce pares con perturbaciones esperadas.

Uso::

    uv run python -m tfg_dpo.cli.smoke_test
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tfg_dpo.config.settings import get_settings
from tfg_dpo.data.agentic import build_agentic_pairs
from tfg_dpo.data.pickapic import PickAPicConfig, build_pickapic_pairs
from tfg_dpo.data.tts_synth import build_tts_pairs
from tfg_dpo.data.validators import report
from tfg_dpo.tools.registry import REGISTRY, list_tools
from tfg_dpo.utils.logging import configure_logging, get_logger

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
log = get_logger(__name__)

EXPECTED_TOOLS = {
    "generate_video",
    "generate_image",
    "generate_music",
    "synthesize_speech",
    "generate_sfx",
}


@app.command()
def main(
    n_pairs: int = typer.Option(default=4, min=1, max=20),
) -> None:
    """Ejecuta el smoke test sobre tools, agentic, pickapic y tts."""
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    log.info("smoke.start", n_pairs=n_pairs)

    _check_registry()
    _show_tools()
    _check_agentic(n_pairs)
    _check_pickapic(n_pairs)
    _check_tts(n_pairs)

    console.print(Panel.fit("[green]Smoke test completado correctamente.[/green]"))


def _check_registry() -> None:
    found = set(REGISTRY)
    missing = EXPECTED_TOOLS - found
    if missing:
        msg = f"Herramientas no registradas: {sorted(missing)}"
        raise typer.BadParameter(msg)
    extra = found - EXPECTED_TOOLS
    if extra:
        log.warning("smoke.extra_tools", extra=sorted(extra))


def _show_tools() -> None:
    table = Table(title="Herramientas registradas", show_lines=False)
    table.add_column("name", style="bold")
    table.add_column("modality")
    table.add_column("cost_usd", justify="right")
    table.add_column("description")
    for spec in list_tools():
        table.add_row(
            spec.name, spec.modality, f"{spec.estimated_cost_usd:.3f}", spec.description[:60]
        )
    console.print(table)


def _check_agentic(n_pairs: int) -> None:
    pairs = build_agentic_pairs(n_pairs=n_pairs, seed=42)
    rep = report(pairs)
    if rep.has_errors:
        console.print(f"[red]Agentic report con errores: {rep.issues}[/red]")
        raise typer.Exit(code=1)
    _render_report("Agentic — pares sintéticos", rep)


def _check_pickapic(n_pairs: int) -> None:
    records = [
        {
            "caption": f"sintetic prompt #{i}",
            "label_0": 1.0 if i % 2 == 0 else 0.0,
            "label_1": 0.0 if i % 2 == 0 else 1.0,
            "image_0_score": 5.0 + i,
            "image_1_score": 2.0,
            "jpg_0_url": f"https://example.com/{i}_a.jpg",
            "jpg_1_url": f"https://example.com/{i}_b.jpg",
            "image_0_uid": f"uid-{i}-a",
            "image_1_uid": f"uid-{i}-b",
        }
        for i in range(n_pairs)
    ]
    cfg = PickAPicConfig(min_score_margin=0.5)
    pairs = build_pickapic_pairs(cfg, records=records)
    rep = report(pairs)
    if rep.has_errors:
        console.print(f"[red]Pick-a-Pic report con errores: {rep.issues}[/red]")
        raise typer.Exit(code=1)
    _render_report("Pick-a-Pic — records sintéticos", rep)


def _check_tts(n_pairs: int) -> None:
    pairs = build_tts_pairs(n_pairs=n_pairs, seed=42)
    rep = report(pairs)
    if rep.has_errors:
        console.print(f"[red]TTS report con errores: {rep.issues}[/red]")
        raise typer.Exit(code=1)
    _render_report("TTS — pares perturbados", rep)


def _render_report(title: str, rep: object) -> None:
    table = Table(title=title)
    table.add_column("clave", style="bold")
    table.add_column("valor")
    for key, value in rep.to_dict().items():  # type: ignore[attr-defined]
        table.add_row(key, str(value))
    console.print(table)


if __name__ == "__main__":
    app()
