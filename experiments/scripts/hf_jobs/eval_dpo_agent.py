# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=4.48",
#     "peft>=0.14",
#     "accelerate>=1.3",
#     "datasets>=3.2",
#     "huggingface-hub>=0.28",
#     "sentencepiece>=0.2",
#     "safetensors>=0.5",
#     "bitsandbytes>=0.45 ; platform_system == 'Linux'",
# ]
# ///
"""Eval head-to-head base vs adapter DPO agéntico con métricas estructuradas.

Carga el modelo base y el adapter LoRA DPO, genera respuestas sobre el split
de evaluación (replicando shuffle seed=42 / N_TRAIN=1800 del entrenamiento) y
calcula métricas comparativas:

* ``json_valid``    — output parsea como JSON con clave ``tool_calls`` lista.
* ``tool_match``    — al menos un tool_name coincide con el conjunto de la
                      respuesta chosen.
* ``modality_ok``   — el output usa una herramienta de la modalidad esperada
                      (extraída del chosen).
* ``len_ratio``     — len(output) / len(chosen). Próximo a 1 ⇒ verbosidad
                      ajustada; >>1 indica sobreingeniería.
* ``seq_ratio``     — ratio de coincidencia con chosen vía SequenceMatcher
                      sobre los tool_names extraídos en orden.
* ``n_calls_diff``  — diferencia entre nº de tool_calls del output y del
                      chosen. 0 ⇒ longitud de plan exacta.

Vuelca dos artefactos en /data:

* ``eval_compare_full.json`` — registros completos (uno por prompt).
* ``eval_summary.json``       — agregados (medias, win-rates, conteos).

Variables de entorno:
* ``EVAL_N``          — nº de prompts a evaluar (def. 200).
* ``EVAL_MAX_NEW``    — max_new_tokens (def. 768).
* ``EVAL_LOAD_4BIT``  — "1" para cargar el base en 4-bit (recomendado en
                        ``a10g-large`` 24 GB, ahorra VRAM).

Flavor recomendado: ``a10g-large`` (4-bit, ~40-60 min, ~1 USD para 200
prompts) o ``h200``/``a100-large`` (bf16, ~20-30 min).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen3.6-27B"
ADAPTER_REPO = os.environ.get("EVAL_ADAPTER_REPO", "airdude/tfg-dpo-agentic-qwen36-r16")
DATASET_REPO = "airdude/tfg-datasets"
N_TRAIN = 1800
N_EVAL = 200
OUTPUT_FULL = Path("/data/eval_compare_full.json")
OUTPUT_SUMMARY = Path("/data/eval_summary.json")

_TOOL_TO_MODALITY: dict[str, str] = {
    "generate_video": "video",
    "generate_image": "image",
    "generate_music": "music",
    "synthesize_speech": "tts",
    "generate_sfx": "sfx",
    "generate_audio": "audio",
    "generate_sound_effect": "sfx",
}


def build_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Eres un agente que orquesta herramientas multimodales (texto, imagen, "
                "audio, vídeo). Devuelve únicamente un JSON con la clave `tool_calls`."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    messages = build_messages(prompt)
    try:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _parse_toolcalls(text: str) -> tuple[bool, list[str]]:
    """Intenta parsear el JSON. Devuelve (válido, [tool_names...] en orden)."""
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return False, []
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return False, []
    if not isinstance(data, dict):
        return False, []
    tool_calls = data.get("tool_calls")
    if not isinstance(tool_calls, list):
        return False, []
    names: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        name = call.get("tool_name") or call.get("name")
        if not name:
            fn = call.get("function")
            if isinstance(fn, dict):
                name = fn.get("name") or fn.get("tool_name")
        if isinstance(name, str):
            names.append(name)
    return True, names


def _names_to_modalities(names: list[str]) -> set[str]:
    return {_TOOL_TO_MODALITY[n] for n in names if n in _TOOL_TO_MODALITY}


def _seq_ratio(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


_WHITESPACE_RE = re.compile(r"\s+")


def _len_ratio(output: str, chosen: str) -> float:
    o = len(_WHITESPACE_RE.sub("", output))
    c = len(_WHITESPACE_RE.sub("", chosen))
    if c == 0:
        return 0.0
    return o / c


def _summarize(records: list[dict[str, object]]) -> dict[str, object]:
    n = len(records)

    def _frac(key: str, subset: list[dict[str, object]] | None = None) -> float:
        target = subset if subset is not None else records
        if not target:
            return 0.0
        return sum(1 for r in target if r.get(key)) / len(target)

    def _mean(key: str, subset: list[dict[str, object]] | None = None) -> float:
        target = subset if subset is not None else records
        if not target:
            return 0.0
        vals = [float(r.get(key, 0.0)) for r in target]
        return sum(vals) / len(vals)

    base = {"n_eval": n}
    for side in ("base", "tuned"):
        base[f"{side}_json_valid_rate"] = _frac(f"{side}_json_valid")
        base[f"{side}_tool_match_rate"] = _frac(f"{side}_tool_match")
        base[f"{side}_modality_ok_rate"] = _frac(f"{side}_modality_ok")
        base[f"{side}_n_calls_exact_rate"] = _frac(f"{side}_n_calls_exact")
        base[f"{side}_mean_len_ratio"] = _mean(f"{side}_len_ratio")
        base[f"{side}_mean_seq_ratio"] = _mean(f"{side}_seq_ratio")

    wins_tuned = sum(1 for r in records if float(r.get("tuned_seq_ratio", 0.0)) > float(r.get("base_seq_ratio", 0.0)))
    wins_base = sum(1 for r in records if float(r.get("base_seq_ratio", 0.0)) > float(r.get("tuned_seq_ratio", 0.0)))
    ties = n - wins_tuned - wins_base
    base["seq_ratio_winrate_tuned"] = wins_tuned / n if n else 0.0
    base["seq_ratio_winrate_base"] = wins_base / n if n else 0.0
    base["seq_ratio_ties"] = ties

    by_mod: dict[str, list[dict[str, object]]] = {}
    for r in records:
        mod = str(r.get("expected_modality") or "unknown")
        by_mod.setdefault(mod, []).append(r)
    base["by_modality"] = {
        mod: {
            "n": len(subset),
            "base_json_valid_rate": _frac("base_json_valid", subset),
            "tuned_json_valid_rate": _frac("tuned_json_valid", subset),
            "base_modality_ok_rate": _frac("base_modality_ok", subset),
            "tuned_modality_ok_rate": _frac("tuned_modality_ok", subset),
            "base_mean_seq_ratio": _mean("base_seq_ratio", subset),
            "tuned_mean_seq_ratio": _mean("tuned_seq_ratio", subset),
        }
        for mod, subset in by_mod.items()
    }
    return base


def main() -> None:
    t0 = time.time()
    n_prompts = int(os.environ.get("EVAL_N", "60"))
    max_new = int(os.environ.get("EVAL_MAX_NEW", "384"))
    load_4bit = os.environ.get("EVAL_LOAD_4BIT") == "1"

    print("  Eval ampliado — base vs base+LoRA DPO agéntico", flush=True)
    print(f"  Base:    {MODEL_REPO}", flush=True)
    print(f"  Adapter: {ADAPTER_REPO}", flush=True)
    print(f"  N:       {n_prompts}    max_new_tokens: {max_new}    4bit: {load_4bit}", flush=True)
    print(f"  CUDA:    {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"  Device:  {prop.name} ({prop.total_memory / 1e9:.1f} GB)", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado en el entorno del job.")

    print("\n[1/4] Cargando dataset y replicando split de eval...", flush=True)
    full = load_dataset(DATASET_REPO, split="train", token=token).shuffle(seed=42)
    eval_split = full.select(range(N_TRAIN, N_TRAIN + N_EVAL))
    samples = eval_split.select(range(min(n_prompts, len(eval_split))))
    print(f"      Eval total: {len(eval_split)}, usando: {len(samples)}", flush=True)

    print(f"\n[2/4] Cargando base {MODEL_REPO}...", flush=True)
    t_load = time.time()
    load_kwargs: dict[str, object] = {"device_map": "auto", "token": token, "low_cpu_mem_usage": True}
    if load_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["attn_implementation"] = "eager"

    print(f"      load_kwargs ready, calling from_pretrained...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL_REPO, **load_kwargs)
    print(f"      Modelo cargado en {(time.time()-t_load):.1f}s", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base.eval()
    print(f"      base.eval() OK", flush=True)
    if torch.cuda.is_available():
        print(f"      VRAM used: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    print("\n[3/4] Generando con BASE...", flush=True)
    base_outputs: list[str] = []
    for i, row in enumerate(samples):
        t_prompt = time.time()
        out = generate(base, tokenizer, row["prompt"], max_new)
        base_outputs.append(out)
        dt = time.time() - t_prompt
        elapsed = (time.time() - t0) / 60
        print(f"  base [{i + 1:3d}/{len(samples)}] {dt:5.1f}s  elapsed {elapsed:5.1f} min", flush=True)

    print(f"\n[4/4] Aplicando adapter {ADAPTER_REPO} y regenerando...", flush=True)
    tuned = PeftModel.from_pretrained(base, ADAPTER_REPO, token=token)
    tuned.eval()

    tuned_outputs: list[str] = []
    for i, row in enumerate(samples):
        t_prompt = time.time()
        out = generate(tuned, tokenizer, row["prompt"], max_new)
        tuned_outputs.append(out)
        dt = time.time() - t_prompt
        elapsed = (time.time() - t0) / 60
        print(f"  tuned [{i + 1:3d}/{len(samples)}] {dt:5.1f}s  elapsed {elapsed:5.1f} min", flush=True)

    print("\nCalculando métricas...", flush=True)
    records: list[dict[str, object]] = []
    for row, ob, ot in zip(samples, base_outputs, tuned_outputs, strict=True):
        chosen_valid, chosen_names = _parse_toolcalls(row["chosen"])
        base_valid, base_names = _parse_toolcalls(ob)
        tuned_valid, tuned_names = _parse_toolcalls(ot)
        chosen_mods = _names_to_modalities(chosen_names)
        base_mods = _names_to_modalities(base_names)
        tuned_mods = _names_to_modalities(tuned_names)
        expected_mod = next(iter(chosen_mods), str(row.get("modality") or "unknown"))

        rec = {
            "prompt": row["prompt"],
            "expected_modality": expected_mod,
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "base_output": ob,
            "tuned_output": ot,
            "chosen_tool_names": chosen_names,
            "base_tool_names": base_names,
            "tuned_tool_names": tuned_names,
            "base_json_valid": base_valid,
            "tuned_json_valid": tuned_valid,
            "base_tool_match": bool(set(base_names) & set(chosen_names)),
            "tuned_tool_match": bool(set(tuned_names) & set(chosen_names)),
            "base_modality_ok": bool(base_mods & chosen_mods) if chosen_mods else False,
            "tuned_modality_ok": bool(tuned_mods & chosen_mods) if chosen_mods else False,
            "base_n_calls_exact": len(base_names) == len(chosen_names),
            "tuned_n_calls_exact": len(tuned_names) == len(chosen_names),
            "base_len_ratio": _len_ratio(ob, row["chosen"]),
            "tuned_len_ratio": _len_ratio(ot, row["chosen"]),
            "base_seq_ratio": _seq_ratio(base_names, chosen_names),
            "tuned_seq_ratio": _seq_ratio(tuned_names, chosen_names),
        }
        records.append(rec)

    summary = _summarize(records)
    OUTPUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FULL.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    OUTPUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    elapsed = (time.time() - t0) / 60
    print(f"  Eval ampliado COMPLETO en {elapsed:.1f} min", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"  Detalle:    {OUTPUT_FULL}", flush=True)
    print(f"  Resumen:    {OUTPUT_SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
