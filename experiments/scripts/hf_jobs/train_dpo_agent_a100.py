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
#     "safetensors>=0.5",
# ]
# ///
"""DPO agéntico real sobre Qwen3.6-27B-FP8 en HF Jobs A100 80 GB.

Configuración derivada de ``configs/agentic_dpo.yaml``:

* Modelo:   ``Qwen/Qwen3.6-27B-FP8`` (bf16 efectivo para LoRA + FP8 frozen).
* Dataset:  ``airdude/tfg-datasets`` (privado), 1800 train + 200 eval.
* LoRA:     r=16, alpha=32, dropout=0.05, target=q/k/v/o + gate/up/down.
* DPO:      β=0.1, lr=3e-6, 3 épocas, batch_size=1, grad_accum=16,
            warmup_ratio=0.1, optim=adamw_torch_fused.
* Output:   ``airdude/tfg-dpo-agentic-qwen36-r16`` (creado privado).

Coste estimado: ~3 h en A100-large ($2.50/h) ≈ $7.50.
"""

from __future__ import annotations

import os
import sys
import time

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL_REPO = "Qwen/Qwen3.6-27B"
DATASET_REPO = "airdude/tfg-datasets"
OUTPUT_REPO = "airdude/tfg-dpo-agentic-qwen36-r16"
RUN_NAME = "agentic-qwen36-bf16-r16-beta01"
KEEP_COLS = ["prompt", "chosen", "rejected"]
N_TRAIN = 1800
N_EVAL = 200


def main() -> None:
    t0 = time.time()
    print("  DPO agentico — Qwen3.6-27B-FP8 (A100 80 GB)", flush=True)
    print(f"  Modelo:  {MODEL_REPO}", flush=True)
    print(f"  Dataset: {DATASET_REPO}", flush=True)
    print(f"  Output:  {OUTPUT_REPO}", flush=True)
    print(f"  CUDA:    {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"  Device:  {prop.name} ({prop.total_memory / 1e9:.1f} GB)", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado en el entorno del job.")

    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"  Repo OK: https://huggingface.co/{OUTPUT_REPO}", flush=True)

    print("\n[1/4] Cargando dataset...", flush=True)
    full = load_dataset(DATASET_REPO, split="train", token=token)
    full = full.shuffle(seed=42)
    n_total = len(full)
    n_train = min(N_TRAIN, n_total - N_EVAL)
    train_ds = full.select(range(n_train))
    eval_ds = full.select(range(n_train, n_train + N_EVAL))
    drop_train = [c for c in train_ds.column_names if c not in KEEP_COLS]
    if drop_train:
        train_ds = train_ds.remove_columns(drop_train)
    drop_eval = [c for c in eval_ds.column_names if c not in KEEP_COLS]
    if drop_eval:
        eval_ds = eval_ds.remove_columns(drop_eval)
    print(f"      Train: {len(train_ds)}, Eval: {len(eval_ds)}, cols={train_ds.column_names}", flush=True)

    print(f"\n[2/4] Cargando {MODEL_REPO}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=token,
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"      Modelo cargado: {n_params:.2f} B params", flush=True)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dpo_cfg = DPOConfig(
        output_dir=f"./checkpoints/{RUN_NAME}",
        beta=0.1,
        learning_rate=3e-6,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        warmup_ratio=0.1,
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=100,
        per_device_eval_batch_size=1,
        push_to_hub=True,
        hub_model_id=OUTPUT_REPO,
        hub_token=token,
        hub_private_repo=True,
        hub_strategy="every_save",
        bf16=True,
        report_to="none",
        run_name=RUN_NAME,
        remove_unused_columns=False,
        seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print("\n[3/4] Construyendo DPOTrainer...", flush=True)
    trainer = DPOTrainer(
        model=model,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"      Trainable params: {trainable:.2f} M", flush=True)
    print(f"      Effective batch: {dpo_cfg.per_device_train_batch_size * dpo_cfg.gradient_accumulation_steps}", flush=True)

    print(f"\n[4/4] Entrenando 3 epocas (~{3 * len(train_ds) // 16} pasos)...", flush=True)
    train_result = trainer.train()
    print(f"\n      Train metrics: {train_result.metrics}", flush=True)

    print(f"\nEvaluacion final...", flush=True)
    eval_metrics = trainer.evaluate()
    print(f"      Eval metrics: {eval_metrics}", flush=True)

    elapsed = (time.time() - t0) / 60
    print(f"  DPO agentico COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Modelo: https://huggingface.co/{OUTPUT_REPO}", flush=True)


if __name__ == "__main__":
    main()
