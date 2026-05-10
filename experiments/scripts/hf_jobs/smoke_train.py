# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=4.48",
#     "trl>=0.16",
#     "peft>=0.14",
#     "accelerate>=1.3",
#     "datasets>=3.2",
#     "huggingface-hub>=0.28",
#     "sentencepiece>=0.2",
# ]
# ///
"""Smoke DPO end-to-end en HF Jobs T4 — 5 pasos sobre Qwen2.5-0.5B-Instruct.

Objetivo: validar la cadena completa (HF Jobs UV runner -> instalación de
deps -> carga de modelo -> DPOTrainer -> push) antes de gastar en runs
mayores. Coste estimado: < 0,10 USD a 5-10 min en T4.

Cargas:
  * Modelo:  ``Qwen/Qwen2.5-0.5B-Instruct`` (CausalLM estándar, ~500 M).
  * Dataset: ``airdude/tfg-datasets`` (privado), 50 pares para 5 pasos.
  * Output:  ``airdude/tfg-models-smoke`` (creado privado si no existe).

Las columnas requeridas (prompt, chosen, rejected) ya están presentes en el
dataset; el resto se descartan para que TRL no se queje de columnas extra.
"""

from __future__ import annotations

import os
import sys

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_REPO = "airdude/tfg-datasets"
OUTPUT_REPO = "airdude/tfg-models-smoke"
RUN_NAME = "smoke-t4-qwen25-05b"
N_TRAIN_SAMPLES = 50
N_STEPS = 5
KEEP_COLS = ["prompt", "chosen", "rejected"]


def main() -> None:
    print("=== Smoke DPO start ===", flush=True)
    print(f"  Model:   {MODEL_REPO}", flush=True)
    print(f"  Dataset: {DATASET_REPO}", flush=True)
    print(f"  Output:  {OUTPUT_REPO}", flush=True)
    print(f"  CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado en el entorno del job.")

    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"  Repo de salida listo: https://huggingface.co/{OUTPUT_REPO}", flush=True)

    print("\n[1/4] Cargando dataset...", flush=True)
    ds = load_dataset(DATASET_REPO, split="train", token=token)
    ds = ds.select(range(min(N_TRAIN_SAMPLES, len(ds))))
    drop_cols = [c for c in ds.column_names if c not in KEEP_COLS]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    print(f"      Dataset listo: {len(ds)} samples, columnas={ds.column_names}", flush=True)

    print(f"\n[2/4] Cargando modelo {MODEL_REPO}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=token,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      Modelo cargado: {n_params:.1f} M params, pad_token={tokenizer.pad_token!r}", flush=True)

    peft_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dpo_cfg = DPOConfig(
        output_dir=f"./checkpoints/{RUN_NAME}",
        beta=0.1,
        learning_rate=3e-6,
        max_steps=N_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        warmup_steps=1,
        logging_steps=1,
        save_strategy="no",
        push_to_hub=True,
        hub_model_id=OUTPUT_REPO,
        hub_token=token,
        hub_private_repo=True,
        hub_strategy="end",
        bf16=True,
        report_to="none",
        run_name=RUN_NAME,
        remove_unused_columns=False,
    )

    print("\n[3/4] Construyendo DPOTrainer...", flush=True)
    trainer = DPOTrainer(
        model=model,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    print(f"      Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M", flush=True)

    print(f"\n[4/4] Entrenando {N_STEPS} pasos...", flush=True)
    train_result = trainer.train()
    print(f"      Train metrics: {train_result.metrics}", flush=True)

    print(f"\nPubliando checkpoint en {OUTPUT_REPO}...", flush=True)
    trainer.push_to_hub(commit_message=f"Smoke test {RUN_NAME} ({N_STEPS} steps)")

    print("\n=== Smoke DPO COMPLETO ===", flush=True)
    print(f"  Modelo publicado: https://huggingface.co/{OUTPUT_REPO}", flush=True)


if __name__ == "__main__":
    main()
