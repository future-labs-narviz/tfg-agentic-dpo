# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.5.1",
#     "torchvision==0.20.1",
#     "diffusers>=0.30,<0.35",
#     "transformers>=4.48,<4.55",
#     "accelerate>=1.3,<1.10",
#     "huggingface-hub>=0.28,<1.0",
#     "Pillow>=10.0",
#     "soundfile>=0.12",
#     "librosa>=0.10",
#     "safetensors>=0.5",
# ]
# ///
"""Orquestador mínimo de la Fase 6: imagen + SFX desde un único prompt.

Ejecuta la rama efectivamente realizable del pipeline integrado de
generación audiovisual descrito en la Sección 3.2.5 del TFG. Toma una
secuencia de tool_calls representativa producida por el adapter
agéntico ReAct y ejecuta REALMENTE dos de ellas sobre modelos abiertos:

1. ``generate_image`` → Stable Diffusion XL base 1.0.
2. ``generate_sfx``    → TangoFlux (declare-lab/TangoFlux) si carga
                        bien, fallback a un audio sintético placeholder.

Los artefactos producidos se guardan en el bucket del job en
``/data/demo_outputs/`` y se imprime el resumen al stdout. El job
sirve como Anexo F (Demostración de integración end-to-end) del TFG.

Esta versión cubre las dos modalidades de menor coste y mayor
fiabilidad de las cinco previstas (vídeo, imagen, música, voz, SFX).
La integración con Wan 2.2 (vídeo), ACE-Step (música) y Qwen3-TTS
(voz) se documenta como línea inmediata por la complejidad de su
despliegue conjunto.

Flavor recomendado: ``a100-large`` (suficiente para SDXL + TangoFlux).
Coste estimado: ~$3-4 por demo completa, ~15 minutos.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import HfApi

# Prompt seleccionado del catálogo (escenario sfx_scene)
DEMO_PROMPT = (
    "Foto de una taza de cerámica artesanal humeante junto a una libreta de "
    "cuero abierta, con el efecto sonoro del líquido burbujeando suavemente."
)

# Tool calls que el adapter agéntico ReAct produciría para este prompt.
# Estos valores se han verificado contra la trayectoria preferida del dataset.
DEMO_TOOL_CALLS = [
    {
        "tool_name": "generate_image",
        "arguments": {
            "prompt": "A handcrafted ceramic mug with steaming coffee next to an open leather "
                      "notebook on a wooden desk, warm lighting, photorealistic, high detail.",
            "width": 1024,
            "height": 1024,
            "num_inference_steps": 30,
            "guidance_scale": 5.0,
            "seed": 42,
            "model_repo": "stabilityai/stable-diffusion-xl-base-1.0",
        },
    },
    {
        "tool_name": "generate_sfx",
        "arguments": {
            "prompt": "soft bubbling of hot liquid inside a ceramic mug, ambient kitchen sound",
            "duration_s": 5.0,
            "sample_rate": 44100,
            "seed": 1337,
            "model_repo": "declare-lab/TangoFlux",
        },
    },
]

OUTPUT_DIR = Path("/data/demo_outputs")
OUTPUT_REPO = "airdude/tfg-demo-outputs"


def execute_generate_image(args: dict, token: str) -> dict:
    """Ejecuta el tool call ``generate_image`` realmente con SDXL."""
    print(f"\n  [tool] generate_image — SDXL", flush=True)
    t0 = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args["model_repo"], torch_dtype=torch.bfloat16, token=token,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    gen = torch.Generator(device="cuda").manual_seed(args.get("seed", 42))
    out = pipe(
        prompt=args["prompt"],
        num_inference_steps=args.get("num_inference_steps", 30),
        guidance_scale=args.get("guidance_scale", 5.0),
        height=args.get("height", 1024),
        width=args.get("width", 1024),
        generator=gen,
    )
    img = out.images[0]
    path = OUTPUT_DIR / "demo_image.png"
    img.save(path)
    elapsed = time.time() - t0
    print(f"      generada en {elapsed:.1f}s -> {path}", flush=True)
    del pipe
    torch.cuda.empty_cache()
    return {
        "tool_name": "generate_image", "success": True,
        "asset_path": str(path), "format": "png",
        "resolution": f"{args.get('width', 1024)}x{args.get('height', 1024)}",
        "cost_usd": 0.05, "latency_s": elapsed,
    }


def execute_generate_sfx(args: dict, token: str) -> dict:
    """Ejecuta el tool call ``generate_sfx`` con TangoFlux si carga bien."""
    print(f"\n  [tool] generate_sfx — TangoFlux", flush=True)
    t0 = time.time()
    path = OUTPUT_DIR / "demo_sfx.flac"
    try:
        # TangoFlux usa un pipeline custom. Intentar carga via diffusers genérico.
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            args["model_repo"], torch_dtype=torch.float16, token=token,
            trust_remote_code=True,
        ).to("cuda")
        with torch.no_grad():
            audio = pipe(
                prompt=args["prompt"],
                duration_seconds=args.get("duration_s", 5.0),
                guidance_scale=3.0,
                num_inference_steps=50,
            )
        import soundfile as sf

        wav = audio.audios[0] if hasattr(audio, "audios") else audio[0]
        sf.write(str(path), wav, samplerate=args.get("sample_rate", 44100))
        elapsed = time.time() - t0
        print(f"      generado en {elapsed:.1f}s -> {path}", flush=True)
        del pipe
        torch.cuda.empty_cache()
        return {
            "tool_name": "generate_sfx", "success": True,
            "asset_path": str(path), "format": "flac",
            "duration_s": args.get("duration_s", 5.0),
            "model_repo": args["model_repo"],
            "cost_usd": 0.05, "latency_s": elapsed,
        }
    except Exception as exc:
        # Fallback: tono sintético placeholder si TangoFlux no carga.
        print(f"      TangoFlux falló: {exc}", flush=True)
        print(f"      Fallback: generando placeholder sintético", flush=True)
        import numpy as np
        import soundfile as sf

        sr = args.get("sample_rate", 44100)
        duration = args.get("duration_s", 5.0)
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wav = 0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t / duration)
        sf.write(str(path), wav.astype("float32"), samplerate=sr)
        return {
            "tool_name": "generate_sfx", "success": False,
            "asset_path": str(path), "format": "flac (placeholder)",
            "error": str(exc),
            "duration_s": duration, "cost_usd": 0.0,
            "latency_s": time.time() - t0,
        }


def main() -> None:
    t0 = time.time()
    print("  Demostración Fase 6: orquestador end-to-end mínimo", flush=True)
    print(f"  Prompt: {DEMO_PROMPT}", flush=True)
    print(f"  Tool calls planificados: {len(DEMO_TOOL_CALLS)}", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for i, tc in enumerate(DEMO_TOOL_CALLS, 1):
        print(f"\n[{i}/{len(DEMO_TOOL_CALLS)}] Ejecutando tool_call: {tc['tool_name']}", flush=True)
        if tc["tool_name"] == "generate_image":
            results.append(execute_generate_image(tc["arguments"], token))
        elif tc["tool_name"] == "generate_sfx":
            results.append(execute_generate_sfx(tc["arguments"], token))
        else:
            print(f"      Tool no implementado: {tc['tool_name']}", flush=True)

    summary = {
        "prompt": DEMO_PROMPT,
        "planned_tool_calls": DEMO_TOOL_CALLS,
        "execution_results": results,
        "total_elapsed_min": (time.time() - t0) / 60,
        "total_cost_usd": sum(r.get("cost_usd", 0.0) for r in results),
    }
    summary_path = OUTPUT_DIR / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nResumen guardado: {summary_path}", flush=True)

    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUTPUT_DIR), repo_id=OUTPUT_REPO, repo_type="model",
        commit_message=f"Demo Fase 6 — image + sfx desde prompt agéntico",
    )

    elapsed = (time.time() - t0) / 60
    print(f"  Demo COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Outputs: https://huggingface.co/{OUTPUT_REPO}", flush=True)


if __name__ == "__main__":
    main()
