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
# ]
# ///
"""Runner ReAct iterativo para el adapter agentic-react vs static head-to-head.

Recorre N prompts del split de validación y, para cada uno, ejecuta DOS
rollouts independientes:

1. **Estático**: una sola llamada al modelo con el prompt original. La
   salida es un JSON con `tool_calls` completo. Se extraen los nombres
   de herramientas y se comparan con la trayectoria chosen.

2. **ReAct iterativo**: bucle turno-a-turno con history rendering ChatML:
   - Turno 1: input = system + user. Modelo emite UN tool_call.
   - Turno T: input = history + (asistente tool_call, tool result)*. Modelo
     emite siguiente tool_call o un mensaje sin tool_calls (finish).
   - Se simula el tool_result mirando la trayectoria chosen del dataset:
     si el tool_name coincide, se devuelve su output canónico; si no,
     se devuelve un "tool failure" sintético.
   - Hasta max_turns=8 o hasta que el modelo emita un mensaje finish.

Salida JSON con la secuencia de tool_names producida por cada adapter más
los siguientes agregados:

* ``tool_match_rate`` — set intersection entre la secuencia generada y la
  trayectoria chosen.
* ``modality_ok_rate`` — al menos un tool de la modalidad esperada.
* ``exact_match_rate`` — secuencia completa coincide exactamente.
* ``first_tool_match_rate`` — el primer tool emitido coincide.
* ``avg_turns`` — número medio de turnos hasta finish (solo ReAct).

Variables de entorno:
* ``EVAL_N`` — nº de prompts (def. 50).
* ``EVAL_MAX_NEW`` — max_new_tokens por turno (def. 384).
* ``EVAL_MAX_TURNS`` — máximo de turnos ReAct (def. 8).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen3.6-27B"
STATIC_ADAPTER = "airdude/tfg-dpo-agentic-qwen36-r16"
REACT_ADAPTER = "airdude/tfg-dpo-agentic-react-qwen36-r16"
DATASET_REPO = "airdude/tfg-datasets"
N_TRAIN = 1800
N_EVAL = 200
SYSTEM_PROMPT = (
    "Eres un agente que orquesta herramientas multimodales (texto, imagen, "
    "audio, vídeo). En cada turno produces UNA invocación a herramienta en "
    "formato JSON con la clave `tool_calls`. Cuando hayas completado la tarea, "
    "devuelve un mensaje sin tool_calls con la respuesta final al usuario. "
    "Razona internamente sobre los tool_results previos antes de decidir el "
    "siguiente paso."
)
STATIC_SYSTEM = (
    "Eres un agente que orquesta herramientas multimodales (texto, imagen, "
    "audio, vídeo). Devuelve únicamente un JSON con la clave `tool_calls`."
)
OUTPUT_PATH = Path("/data/eval_react_comparison.json")

_TOOL_TO_MODALITY = {
    "generate_video": "video", "generate_image": "image", "generate_music": "music",
    "synthesize_speech": "tts", "generate_sfx": "sfx",
    "generate_audio": "audio", "generate_sound_effect": "sfx",
}


def _parse_first_tool_call(text: str) -> tuple[bool, str | None, dict] | None:
    """Parsea el primer tool_call de un texto que contiene JSON.

    Devuelve (es_finish, tool_name, arguments) o None si no se puede parsear.
    Si el texto no tiene tool_calls válidos pero es texto plano → marca
    como finish (tool_name=None).
    """
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return (True, None, {})  # no JSON: finish
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return (True, None, {})
    if not isinstance(data, dict):
        return (True, None, {})
    tc = data.get("tool_calls")
    if not isinstance(tc, list) or not tc:
        return (True, None, {})
    call = tc[0]
    if not isinstance(call, dict):
        return (True, None, {})
    name = call.get("tool_name") or call.get("name")
    if not name:
        fn = call.get("function")
        if isinstance(fn, dict):
            name = fn.get("name") or fn.get("tool_name")
    if not isinstance(name, str):
        return (True, None, {})
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        args = {}
    return (False, name, args)


def _parse_all_tool_names(text: str) -> list[str]:
    """Igual que _parse_first_tool_call pero devuelve TODOS los nombres."""
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            return []
        data = json.loads(text[start : end + 1])
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    tc = data.get("tool_calls")
    if not isinstance(tc, list):
        return []
    names: list[str] = []
    for call in tc:
        if not isinstance(call, dict):
            continue
        n = call.get("tool_name") or call.get("name")
        if not n:
            fn = call.get("function")
            if isinstance(fn, dict):
                n = fn.get("name") or fn.get("tool_name")
        if isinstance(n, str):
            names.append(n)
    return names


def _render_history(messages: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _generate(model, tokenizer, prompt: str, max_new: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=False)
    # Truncate at first <|im_end|>
    end = text.find("<|im_end|>")
    if end != -1:
        text = text[:end]
    return text


def _chat_template(messages: list[dict[str, str]], tokenizer, enable_thinking: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )


def _simulate_tool_result(tool_name: str | None, chosen_calls: list[dict]) -> str:
    """Simula el tool_result mirando la trayectoria chosen del dataset."""
    if tool_name is None:
        return ""
    for tc in chosen_calls:
        if tc.get("tool_name") == tool_name:
            return json.dumps(
                {"tool_name": tool_name, "output": tc.get("output", {}),
                 "success": True, "cost_usd": tc.get("cost_usd", 0.0)},
                ensure_ascii=False,
            )
    return json.dumps(
        {"tool_name": tool_name, "output": {},
         "success": False, "error": f"tool {tool_name!r} not in canonical trajectory"},
        ensure_ascii=False,
    )


def _react_rollout(model, tokenizer, prompt: str, chosen_calls: list[dict], max_new: int, max_turns: int) -> dict:
    """Ejecuta un rollout ReAct turno-a-turno y devuelve la secuencia."""
    history: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    tool_names: list[str] = []
    finished = False
    for _turn in range(max_turns):
        rendered = _render_history(history)
        text = _generate(model, tokenizer, rendered, max_new)
        parsed = _parse_first_tool_call(text)
        if parsed is None or parsed[0]:
            finished = True
            break
        _, name, args = parsed
        tool_names.append(name)
        history.append({"role": "assistant", "content": json.dumps(
            {"tool_calls": [{"tool_name": name, "arguments": args}]}, ensure_ascii=False)})
        result_str = _simulate_tool_result(name, chosen_calls)
        history.append({"role": "tool", "content": result_str})
    return {"tool_names": tool_names, "n_turns": len(tool_names), "finished": finished}


def _static_rollout(model, tokenizer, prompt: str, max_new: int) -> dict:
    """Genera el plan completo en una sola llamada al adapter estático."""
    messages = [
        {"role": "system", "content": STATIC_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    rendered = _chat_template(messages, tokenizer)
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {"raw": text, "tool_names": _parse_all_tool_names(text)}


def _metrics(rollouts: list[dict], chosen_names_list: list[list[str]], chosen_mods_list: list[set]) -> dict:
    n = len(rollouts)
    tool_match = sum(1 for r, c in zip(rollouts, chosen_names_list, strict=True) if set(r["tool_names"]) & set(c))
    modality_ok = sum(
        1 for r, cm in zip(rollouts, chosen_mods_list, strict=True)
        if cm and ({_TOOL_TO_MODALITY[t] for t in r["tool_names"] if t in _TOOL_TO_MODALITY} & cm)
    )
    exact = sum(1 for r, c in zip(rollouts, chosen_names_list, strict=True) if r["tool_names"] == c)
    first_match = sum(
        1 for r, c in zip(rollouts, chosen_names_list, strict=True)
        if r["tool_names"] and c and r["tool_names"][0] == c[0]
    )
    avg_turns = sum(len(r["tool_names"]) for r in rollouts) / max(1, n)
    return {
        "n_eval": n,
        "tool_match_rate": tool_match / n if n else 0.0,
        "modality_ok_rate": modality_ok / n if n else 0.0,
        "exact_match_rate": exact / n if n else 0.0,
        "first_tool_match_rate": first_match / n if n else 0.0,
        "avg_n_tools": avg_turns,
    }


def main() -> None:
    t0 = time.time()
    n_prompts = int(os.environ.get("EVAL_N", "50"))
    max_new = int(os.environ.get("EVAL_MAX_NEW", "384"))
    max_turns = int(os.environ.get("EVAL_MAX_TURNS", "8"))

    print("  Eval head-to-head: ESTÁTICO vs ReAct (turn-by-turn)", flush=True)
    print(f"  Base:    {MODEL_REPO}", flush=True)
    print(f"  Static:  {STATIC_ADAPTER}", flush=True)
    print(f"  ReAct:   {REACT_ADAPTER}", flush=True)
    print(f"  N:       {n_prompts}    max_new: {max_new}    max_turns: {max_turns}", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    print("\n[1/4] Cargando dataset...", flush=True)
    full = load_dataset(DATASET_REPO, split="train", token=token).shuffle(seed=42)
    eval_split = full.select(range(N_TRAIN, N_TRAIN + N_EVAL))
    samples = eval_split.select(range(min(n_prompts, len(eval_split))))
    print(f"      Usando {len(samples)} prompts", flush=True)

    chosen_names_list: list[list[str]] = []
    chosen_mods_list: list[set] = []
    chosen_calls_list: list[list[dict]] = []
    for row in samples:
        chosen_data = json.loads(row["chosen"])
        calls = chosen_data.get("tool_calls", [])
        names = [c.get("tool_name") for c in calls if isinstance(c, dict) and c.get("tool_name")]
        chosen_names_list.append(names)
        chosen_mods_list.append({_TOOL_TO_MODALITY[n] for n in names if n in _TOOL_TO_MODALITY})
        chosen_calls_list.append(calls)

    print(f"\n[2/4] Cargando base {MODEL_REPO}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, torch_dtype=torch.bfloat16, device_map="auto", token=token,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base.eval()

    print("\n[3/4] Rollouts del adapter ESTÁTICO...", flush=True)
    static_model = PeftModel.from_pretrained(base, STATIC_ADAPTER, token=token)
    static_model.eval()
    static_rollouts: list[dict] = []
    for i, row in enumerate(samples):
        result = _static_rollout(static_model, tokenizer, row["prompt"], max_new)
        static_rollouts.append(result)
        if (i + 1) % 5 == 0 or i + 1 == len(samples):
            print(f"  static [{i+1:3d}/{len(samples)}] elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    static_model = static_model.unload()
    del static_model
    torch.cuda.empty_cache()

    print(f"\n[4/4] Rollouts del adapter ReAct (max_turns={max_turns})...", flush=True)
    react_model = PeftModel.from_pretrained(base, REACT_ADAPTER, token=token)
    react_model.eval()
    react_rollouts: list[dict] = []
    for i, row in enumerate(samples):
        result = _react_rollout(
            react_model, tokenizer, row["prompt"], chosen_calls_list[i], max_new, max_turns,
        )
        react_rollouts.append(result)
        if (i + 1) % 5 == 0 or i + 1 == len(samples):
            print(f"  react  [{i+1:3d}/{len(samples)}] elapsed {(time.time()-t0)/60:.1f} min", flush=True)

    static_metrics = _metrics(static_rollouts, chosen_names_list, chosen_mods_list)
    react_metrics = _metrics(react_rollouts, chosen_names_list, chosen_mods_list)

    summary = {
        "n_eval": len(samples),
        "max_turns": max_turns,
        "static": static_metrics,
        "react": react_metrics,
        "per_prompt": [
            {
                "prompt": row["prompt"][:120],
                "chosen_tools": cn,
                "static_tools": sr["tool_names"],
                "react_tools": rr["tool_names"],
                "react_n_turns": rr["n_turns"],
            }
            for row, cn, sr, rr in zip(samples, chosen_names_list, static_rollouts, react_rollouts, strict=True)
        ],
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    elapsed = (time.time() - t0) / 60
    print(f"  Eval head-to-head COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Static: tool_match={static_metrics['tool_match_rate']:.2%}  "
          f"first_match={static_metrics['first_tool_match_rate']:.2%}  "
          f"exact={static_metrics['exact_match_rate']:.2%}  "
          f"avg_n={static_metrics['avg_n_tools']:.2f}", flush=True)
    print(f"  ReAct : tool_match={react_metrics['tool_match_rate']:.2%}  "
          f"first_match={react_metrics['first_tool_match_rate']:.2%}  "
          f"exact={react_metrics['exact_match_rate']:.2%}  "
          f"avg_n={react_metrics['avg_n_tools']:.2f}", flush=True)
    print(f"  Resultados: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
