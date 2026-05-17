# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=4.48",
#     "peft>=0.14",
#     "accelerate>=1.3",
#     "diffusers>=0.30",
#     "huggingface-hub>=0.28",
#     "safetensors>=0.5",
#     "sentencepiece>=0.2",
#     "Pillow>=10.0",
#     "soundfile>=0.12",
#     "numpy>=1.26",
#     "ftfy>=6.1",
#     "regex>=2024.0",
#     "phonemizer>=3.2",
# ]
# ///
"""Agent loop end-to-end con el adaptador agéntico ReAct.

Carga Qwen3.6-27B con el adaptador LoRA agéntico ReAct entrenado por DPO y
ejecuta un bucle de razonamiento turn-by-turn donde el modelo decide qué
herramienta invocar en cada turno, observa el resultado y decide el siguiente
paso, hasta producir una respuesta final.

Las herramientas disponibles invocan modelos abiertos reales:
  - generate_image → stabilityai/stable-diffusion-xl-base-1.0
  - generate_sfx   → declare-lab/TangoFlux (con fallback sintético)
  - generate_music → ACE-Step/ACE-Step-v1-3.5B (con fallback sintético)
  - generate_voice → parler-tts/parler-tts-mini-v1

Los pipelines se cargan perezosamente al primer uso y se descargan tras
ejecutar para mantener acotada la memoria GPU.

Flavor: h200 (141 GB). El modelo base ocupa ~54 GB en bf16; el adaptador,
las herramientas y las activations caben con margen.
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.6-27B"
ADAPTER_REPO = "airdude/tfg-dpo-agentic-react-qwen36-r16"
OUTPUT_REPO = "airdude/tfg-demo-outputs"
OUTPUT_DIR = Path("/data/agent_loop_outputs")

SYSTEM_PROMPT = (
    "Eres un agente que orquesta herramientas multimodales (texto, imagen, "
    "audio, vídeo). En cada turno produces UNA invocación a herramienta en "
    "formato JSON con la clave `tool_calls`. Cuando hayas completado la tarea, "
    "devuelve un mensaje sin tool_calls con la respuesta final al usuario. "
    "Razona internamente sobre los tool_results previos antes de decidir el "
    "siguiente paso."
)

TOOL_SCHEMAS = [
    {
        "name": "generate_image",
        "description": "Genera una imagen a partir de un prompt textual.",
        "parameters": {
            "prompt": "str (descripción de la imagen, en inglés)",
            "width": "int (default 1024)",
            "height": "int (default 1024)",
            "seed": "int (default 42)",
        },
    },
    {
        "name": "generate_sfx",
        "description": "Genera un efecto de sonido ambiental.",
        "parameters": {
            "prompt": "str (descripción del SFX, en inglés)",
            "duration_s": "float (1-10)",
            "seed": "int (default 1337)",
        },
    },
    {
        "name": "generate_music",
        "description": "Genera una pista musical instrumental corta.",
        "parameters": {
            "prompt": "str (estilo y mood musical)",
            "duration_s": "float (5-30)",
            "seed": "int (default 7)",
        },
    },
    {
        "name": "generate_voice",
        "description": "Genera voz hablada a partir de texto.",
        "parameters": {
            "text": "str (texto a leer)",
            "description": "str (estilo de voz, ej. 'female, warm, slow')",
            "seed": "int (default 0)",
        },
    },
]

DEMO_PROMPTS: list[str] = [
    "Genera un anuncio de 8 segundos para una cafetería artesanal: "
    "necesito una imagen de portada del local con tazas humeantes y "
    "un efecto sonoro suave de café burbujeando para acompañar.",
    "Para un podcast educativo, prepara una introducción: música suave "
    "instrumental de 10s y una locución en voz femenina cálida diciendo "
    "'Bienvenidos al episodio de hoy sobre aprendizaje automático'.",
]

MAX_ITERS = 6
MAX_NEW_TOKENS = 384


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extrae la lista de tool_calls emitidos en un único turno, si existen.

    Tolera bloques `<think>...</think>` propios de Qwen3.6, bloques markdown
    ```json ... ``` y variantes de naming: `tool_name`/`name` para el
    identificador y `arguments`/`parameters` para los argumentos.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned)
    cleaned = cleaned.replace("```", "")
    candidates: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(cleaned[start:i + 1])
                start = -1
    for cand in candidates:
        if "tool_calls" not in cand:
            continue
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        raw_calls = parsed.get("tool_calls")
        if not isinstance(raw_calls, list) or not raw_calls:
            continue
        out: list[dict[str, Any]] = []
        for raw in raw_calls:
            if not isinstance(raw, dict):
                continue
            name = raw.get("tool_name") or raw.get("name")
            if not name:
                continue
            args = raw.get("arguments")
            if args is None:
                args = raw.get("parameters", {})
            out.append({"tool_name": name, "arguments": args or {}})
        if out:
            return out
    return []


def render_tool_catalog() -> str:
    parts = ["Herramientas disponibles:"]
    for spec in TOOL_SCHEMAS:
        parts.append(
            f"- {spec['name']}: {spec['description']}\n"
            f"  parámetros: {json.dumps(spec['parameters'], ensure_ascii=False)}"
        )
    return "\n".join(parts)


def execute_image(args: dict[str, Any], token: str) -> dict[str, Any]:
    from diffusers import StableDiffusionXLPipeline

    t0 = time.time()
    log(f"      [tool] generate_image: {args.get('prompt', '')[:60]}...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.bfloat16, token=token,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    gen = torch.Generator(device="cuda").manual_seed(int(args.get("seed", 42)))
    image = pipe(
        prompt=args["prompt"],
        num_inference_steps=25,
        guidance_scale=5.0,
        height=int(args.get("height", 1024)),
        width=int(args.get("width", 1024)),
        generator=gen,
    ).images[0]
    path = OUTPUT_DIR / f"image_{int(time.time())}.png"
    image.save(path)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "success": True, "asset_path": str(path), "format": "png",
        "latency_s": round(time.time() - t0, 1),
    }


def execute_sfx(args: dict[str, Any], token: str) -> dict[str, Any]:
    import soundfile as sf

    t0 = time.time()
    duration = float(args.get("duration_s", 5.0))
    log(f"      [tool] generate_sfx: {args.get('prompt', '')[:60]}...")
    path = OUTPUT_DIR / f"sfx_{int(time.time())}.flac"
    try:
        from diffusers import AudioLDM2Pipeline

        pipe = AudioLDM2Pipeline.from_pretrained(
            "cvssp/audioldm2", torch_dtype=torch.float16, token=token,
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        gen = torch.Generator(device="cuda").manual_seed(int(args.get("seed", 1337)))
        audio = pipe(
            args["prompt"], num_inference_steps=50,
            audio_length_in_s=duration, guidance_scale=3.5, generator=gen,
        ).audios[0]
        sf.write(str(path), audio, samplerate=16000)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "success": True, "asset_path": str(path), "format": "flac",
            "duration_s": duration, "model": "cvssp/audioldm2",
            "latency_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        log(f"      AudioLDM2 falló ({exc}); fallback sintético")
        import numpy as np

        sr = 16000
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wav = 0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t / duration)
        sf.write(str(path), wav.astype("float32"), samplerate=sr)
        return {
            "success": False, "asset_path": str(path),
            "format": "flac (placeholder)", "error": str(exc),
            "latency_s": round(time.time() - t0, 1),
        }


def execute_music(args: dict[str, Any], token: str) -> dict[str, Any]:
    import soundfile as sf

    t0 = time.time()
    duration = float(args.get("duration_s", 10.0))
    log(f"      [tool] generate_music: {args.get('prompt', '')[:60]}...")
    path = OUTPUT_DIR / f"music_{int(time.time())}.flac"
    try:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        processor = AutoProcessor.from_pretrained("facebook/musicgen-small", token=token)
        mg = MusicgenForConditionalGeneration.from_pretrained(
            "facebook/musicgen-small", torch_dtype=torch.float16, token=token,
        ).to("cuda")
        inputs = processor(text=[args["prompt"]], padding=True, return_tensors="pt").to("cuda")
        # MusicGen runs at 50 tokens/sec aprox
        max_new = int(duration * 50)
        with torch.no_grad():
            audio_values = mg.generate(**inputs, max_new_tokens=max_new, do_sample=True)
        wav = audio_values[0].cpu().numpy().squeeze()
        sf.write(str(path), wav, samplerate=mg.config.audio_encoder.sampling_rate)
        del mg, processor
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "success": True, "asset_path": str(path), "format": "flac",
            "duration_s": duration, "model": "facebook/musicgen-small",
            "latency_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        log(f"      MusicGen falló ({exc}); fallback procedural")
        import numpy as np

        sr = 32000
        n = int(sr * duration)
        rng = np.random.default_rng(int(args.get("seed", 7)))
        notes = rng.choice([261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9], size=8)
        sig = np.zeros(n, dtype=np.float32)
        step = n // len(notes)
        for i, freq in enumerate(notes):
            seg = np.linspace(0, step / sr, step, endpoint=False)
            env = np.exp(-seg * 3.0)
            sig[i * step:(i + 1) * step] = 0.25 * np.sin(2 * np.pi * freq * seg) * env
        sf.write(str(path), sig, samplerate=sr)
        return {
            "success": False, "asset_path": str(path),
            "format": "flac (placeholder)", "error": str(exc),
            "duration_s": duration, "latency_s": round(time.time() - t0, 1),
        }


def execute_voice(args: dict[str, Any], token: str) -> dict[str, Any]:
    import soundfile as sf

    t0 = time.time()
    text = args.get("text", "")
    log(f"      [tool] generate_voice: \"{text[:60]}\"")
    path = OUTPUT_DIR / f"voice_{int(time.time())}.wav"
    try:
        from transformers import AutoTokenizer as _Tok
        from transformers import VitsModel

        model_id = "facebook/mms-tts-spa"
        tts = VitsModel.from_pretrained(model_id, token=token).to("cuda")
        tok = _Tok.from_pretrained(model_id, token=token)
        inputs = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = tts(**inputs).waveform
        audio = output.float().cpu().numpy().squeeze()
        sr = tts.config.sampling_rate
        sf.write(str(path), audio, samplerate=sr)
        del tts
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "success": True, "asset_path": str(path), "format": "wav",
            "model": model_id, "samplerate": sr,
            "latency_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        log(f"      VitsModel falló ({exc}); fallback sintético")
        import numpy as np

        sr = 22050
        duration = max(1.0, len(text) * 0.06)
        tt = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wav = 0.2 * np.sin(2 * np.pi * 180 * tt) * np.exp(-tt / duration)
        sf.write(str(path), wav.astype("float32"), samplerate=sr)
        return {
            "success": False, "asset_path": str(path),
            "format": "wav (placeholder)", "error": str(exc),
            "latency_s": round(time.time() - t0, 1),
        }


TOOL_EXECUTORS = {
    "generate_image": execute_image,
    "generate_sfx": execute_sfx,
    "generate_music": execute_music,
    "generate_voice": execute_voice,
}


def agent_loop(
    user_prompt: str, model: Any, tokenizer: Any, token: str,
) -> dict[str, Any]:
    """Ejecuta el bucle ReAct hasta obtener respuesta final o agotar iteraciones."""
    system_full = SYSTEM_PROMPT + "\n\n" + render_tool_catalog()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_full},
        {"role": "user", "content": user_prompt},
    ]
    trace: list[dict[str, Any]] = []

    for turn in range(MAX_ITERS):
        log(f"\n  [turno {turn + 1}/{MAX_ITERS}] generando decisión del agente...")
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_str, return_tensors="pt").to("cuda")
        t_gen = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False, temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        log(f"      modelo respondió en {time.time() - t_gen:.1f}s: {response[:120]}...")

        tool_calls = parse_tool_calls(response)
        if not tool_calls:
            trace.append({"turn": turn, "kind": "final", "response": response})
            messages.append({"role": "assistant", "content": response})
            return {"trace": trace, "final": response, "messages": messages}

        log(f"      {len(tool_calls)} tool_call(s) detectados: "
            f"{[tc['tool_name'] for tc in tool_calls]}")
        messages.append({"role": "assistant", "content": response})
        for tool_call in tool_calls:
            executor = TOOL_EXECUTORS.get(tool_call["tool_name"])
            if executor is None:
                result = {"success": False, "error": f"tool desconocido: {tool_call['tool_name']}"}
            else:
                try:
                    result = executor(tool_call["arguments"], token)
                except Exception as exc:
                    result = {"success": False, "error": str(exc)}
            trace.append({
                "turn": turn, "kind": "tool_call",
                "tool_call": tool_call, "result": result,
            })
            messages.append({
                "role": "tool",
                "content": json.dumps({
                    "tool_name": tool_call["tool_name"], **result,
                }, ensure_ascii=False),
            })

    return {"trace": trace, "final": None, "messages": messages,
            "warning": "max_iters alcanzado sin respuesta final"}


def main() -> None:
    t0 = time.time()
    log("Agent loop end-to-end — Qwen3.6-27B + adapter ReAct (H200)")
    log(f"  Modelo base: {BASE_MODEL}")
    log(f"  Adapter:     {ADAPTER_REPO}")
    log(f"  Output:      {OUTPUT_REPO}")
    log(f"  CUDA:        {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        log(f"  Device:      {prop.name} ({prop.total_memory / 1e9:.1f} GB)")

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log("\n[1/3] Cargando modelo base + adapter ReAct...")
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
        token=token, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, ADAPTER_REPO, token=token)
    model.eval()
    log(f"      Modelo + adapter cargados en {time.time() - t_load:.1f}s")
    log(f"      VRAM tras carga: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    log(f"\n[2/3] Ejecutando {len(DEMO_PROMPTS)} loops...")
    all_runs: list[dict[str, Any]] = []
    for i, user_prompt in enumerate(DEMO_PROMPTS, 1):
        log(f"\n  Demo {i}/{len(DEMO_PROMPTS)}")
        log(f"  Prompt: {user_prompt}")
        run = agent_loop(user_prompt, model, tokenizer, token)
        run["prompt"] = user_prompt
        all_runs.append(run)
        log(f"\n  Resultado: {len(run['trace'])} turnos, "
            f"final={'sí' if run.get('final') else 'no'}")

    summary = {
        "base_model": BASE_MODEL,
        "adapter_repo": ADAPTER_REPO,
        "runs": all_runs,
        "total_elapsed_min": round((time.time() - t0) / 60, 1),
    }
    summary_path = OUTPUT_DIR / "agent_loop_trace.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    log(f"\n  Trazas guardadas: {summary_path}")

    log("\n[3/3] Subiendo artefactos a HF Hub...")
    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUTPUT_DIR), repo_id=OUTPUT_REPO, repo_type="model",
        path_in_repo="agent_loop/",
        commit_message="Agent loop end-to-end — Qwen3.6-27B + ReAct adapter",
    )
    elapsed = (time.time() - t0) / 60
    log(f"\n  Agent loop completo en {elapsed:.1f} min")
    log(f"  Outputs: https://huggingface.co/{OUTPUT_REPO}/tree/main/agent_loop")


if __name__ == "__main__":
    main()
