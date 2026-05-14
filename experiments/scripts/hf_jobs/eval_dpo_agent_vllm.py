# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "vllm>=0.7",
#     "datasets>=3.2",
#     "huggingface-hub>=0.28",
# ]
# ///
"""Eval head-to-head base vs LoRA adapter usando vLLM.

vLLM gestiona internamente los kernels CUDA de atención lineal híbrida de
Qwen3.6-27B y soporta LoRA on-the-fly mediante :class:`LoRARequest`. Una sola
instancia de la clase :class:`LLM` sirve ambas inferencias (base con
``lora_request=None`` y tuned con ``lora_request=<adapter>``), evitando recargar
el modelo y reduciendo el coste a un único arranque.

Variables de entorno:
* ``EVAL_N``         — nº de prompts a evaluar (def. 100).
* ``EVAL_MAX_NEW``   — max_new_tokens (def. 512).
* ``EVAL_MAX_MODEL`` — max_model_len de vLLM, en tokens (def. 2048).
* ``EVAL_GPU_UTIL``  — gpu_memory_utilization (def. 0.90).

Flavor recomendado: ``a100-large`` (1× A100 80 GB). Coste ~$0,30-0,50 por run
completo (carga + generación batched de 200 prompts).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

from datasets import load_dataset
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL_REPO = "Qwen/Qwen3.6-27B"
ADAPTER_REPO = "airdude/tfg-dpo-agentic-qwen36-r16"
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


def _parse_toolcalls(text: str) -> tuple[bool, list[str]]:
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

    base: dict[str, object] = {"n_eval": n}
    for side in ("base", "tuned"):
        base[f"{side}_json_valid_rate"] = _frac(f"{side}_json_valid")
        base[f"{side}_tool_match_rate"] = _frac(f"{side}_tool_match")
        base[f"{side}_modality_ok_rate"] = _frac(f"{side}_modality_ok")
        base[f"{side}_n_calls_exact_rate"] = _frac(f"{side}_n_calls_exact")
        base[f"{side}_mean_len_ratio"] = _mean(f"{side}_len_ratio")
        base[f"{side}_mean_seq_ratio"] = _mean(f"{side}_seq_ratio")

    wins_tuned = sum(
        1 for r in records if float(r.get("tuned_seq_ratio", 0.0)) > float(r.get("base_seq_ratio", 0.0))
    )
    wins_base = sum(
        1 for r in records if float(r.get("base_seq_ratio", 0.0)) > float(r.get("tuned_seq_ratio", 0.0))
    )
    base["seq_ratio_winrate_tuned"] = wins_tuned / n if n else 0.0
    base["seq_ratio_winrate_base"] = wins_base / n if n else 0.0
    base["seq_ratio_ties"] = n - wins_tuned - wins_base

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
    n_prompts = int(os.environ.get("EVAL_N", "100"))
    max_new = int(os.environ.get("EVAL_MAX_NEW", "512"))
    max_model_len = int(os.environ.get("EVAL_MAX_MODEL", "2048"))
    gpu_util = float(os.environ.get("EVAL_GPU_UTIL", "0.90"))

    print("  Eval vLLM — base vs base+LoRA DPO agéntico", flush=True)
    print(f"  Base:    {MODEL_REPO}", flush=True)
    print(f"  Adapter: {ADAPTER_REPO}", flush=True)
    print(f"  N:       {n_prompts}    max_new: {max_new}    max_model_len: {max_model_len}", flush=True)
    print(f"  gpu_memory_utilization: {gpu_util}", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado en el entorno del job.")

    print("\n[1/4] Cargando dataset y replicando split de eval...", flush=True)
    full = load_dataset(DATASET_REPO, split="train", token=token).shuffle(seed=42)
    eval_split = full.select(range(N_TRAIN, N_TRAIN + N_EVAL))
    samples = eval_split.select(range(min(n_prompts, len(eval_split))))
    print(f"      Eval total: {len(eval_split)}, usando: {len(samples)}", flush=True)

    print(f"\n[2/4] Instanciando vLLM (esto incluye CUDA graph compile)...", flush=True)
    t_load = time.time()
    llm = LLM(
        model=MODEL_REPO,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_util,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        max_cpu_loras=1,
        trust_remote_code=True,
        seed=42,
        download_dir=os.environ.get("HF_HOME"),
    )
    print(f"      vLLM listo en {(time.time() - t_load):.1f}s", flush=True)

    tokenizer = llm.get_tokenizer()
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts_text: list[str] = []
    for row in samples:
        messages = build_messages(row["prompt"])
        try:
            text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        prompts_text.append(text)

    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new, seed=42)

    print(f"\n[3/4] Generando con BASE (batch de {len(prompts_text)})...", flush=True)
    t_gen = time.time()
    base_results = llm.generate(prompts_text, sampling_params=sampling)
    base_outputs = [r.outputs[0].text for r in base_results]
    print(f"      Base completado en {(time.time() - t_gen):.1f}s", flush=True)

    print(f"\n[4/4] Generando con TUNED (LoRA={ADAPTER_REPO})...", flush=True)
    lora_req = LoRARequest("dpo_agentic", 1, ADAPTER_REPO)
    t_gen = time.time()
    tuned_results = llm.generate(prompts_text, sampling_params=sampling, lora_request=lora_req)
    tuned_outputs = [r.outputs[0].text for r in tuned_results]
    print(f"      Tuned completado en {(time.time() - t_gen):.1f}s", flush=True)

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

        records.append({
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
        })

    summary = _summarize(records)
    OUTPUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FULL.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    OUTPUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    elapsed = (time.time() - t0) / 60
    print(f"  Eval vLLM COMPLETO en {elapsed:.1f} min", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"  Detalle:    {OUTPUT_FULL}", flush=True)
    print(f"  Resumen:    {OUTPUT_SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
