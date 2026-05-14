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
"""Dump completo de salidas base vs tuned para prompts SFX.

Filtra del eval split del dataset los pares cuya trayectoria chosen invoca
``generate_sfx`` y genera/dumpea las salidas base y tuned para ese subconjunto.
Diseñado para alimentar el Anexo E de la memoria con ejemplos cualitativos
reales sobre los que la Sec 3.6.10 documenta la mejora de modality_ok.

Imprime cada registro entero a stdout con un delimitador inequívoco para que
los logs sean parseables a posteriori.

Variables de entorno:
* ``EVAL_N_SFX`` — máximo de prompts SFX a evaluar (def. 10).
* ``EVAL_MAX_NEW`` — max_new_tokens (def. 512).
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen3.6-27B"
ADAPTER_REPO = "airdude/tfg-dpo-agentic-qwen36-r16"
DATASET_REPO = "airdude/tfg-datasets"
N_TRAIN = 1800
N_EVAL = 200
DELIM = "===RECORD==="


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
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main() -> None:
    t0 = time.time()
    n_target = int(os.environ.get("EVAL_N_SFX", "10"))
    max_new = int(os.environ.get("EVAL_MAX_NEW", "512"))

    print("  Dump SFX records — base vs tuned", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    print("\n[1/3] Cargando dataset y filtrando SFX...", flush=True)
    full = load_dataset(DATASET_REPO, split="train", token=token).shuffle(seed=42)
    eval_split = full.select(range(N_TRAIN, N_TRAIN + N_EVAL))

    sfx_records: list[dict[str, str]] = []
    for row in eval_split:
        chosen_str = row["chosen"]
        if "generate_sfx" in chosen_str and len(sfx_records) < n_target:
            sfx_records.append({"prompt": row["prompt"], "chosen": chosen_str, "rejected": row["rejected"]})
        if len(sfx_records) >= n_target:
            break
    print(f"      SFX records: {len(sfx_records)}", flush=True)

    print(f"\n[2/3] Cargando base {MODEL_REPO}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, torch_dtype=torch.bfloat16, device_map="auto", token=token,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base.eval()

    print(f"\n[3/3] Generando base y tuned para {len(sfx_records)} prompts...", flush=True)
    base_outs: list[str] = []
    for i, r in enumerate(sfx_records):
        out = generate(base, tokenizer, r["prompt"], max_new)
        base_outs.append(out)
        elapsed = (time.time() - t0) / 60
        print(f"  base [{i+1}/{len(sfx_records)}] elapsed {elapsed:.1f} min", flush=True)

    tuned = PeftModel.from_pretrained(base, ADAPTER_REPO, token=token)
    tuned.eval()
    tuned_outs: list[str] = []
    for i, r in enumerate(sfx_records):
        out = generate(tuned, tokenizer, r["prompt"], max_new)
        tuned_outs.append(out)
        elapsed = (time.time() - t0) / 60
        print(f"  tuned [{i+1}/{len(sfx_records)}] elapsed {elapsed:.1f} min", flush=True)

    print(f"\n{DELIM}START{DELIM}", flush=True)
    for r, ob, ot in zip(sfx_records, base_outs, tuned_outs, strict=True):
        record = {
            "prompt": r["prompt"],
            "chosen": r["chosen"],
            "base_output": ob,
            "tuned_output": ot,
        }
        print(DELIM, flush=True)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    print(f"{DELIM}END{DELIM}", flush=True)
    print(f"\nDump COMPLETO en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
