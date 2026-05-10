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
"""DPO agéntico ReAct sobre Qwen3.6-27B en HF Jobs H200.

Variante turn-by-turn del experimento agéntico principal. Idéntica receta
(LoRA r=16, β=0.1, lr=3e-6, 3 épocas) pero entrenada sobre el split
``agentic_react_train`` que contiene pares DPO de un solo turno con la
historia de tool_results renderizada en el prompt.

Output: ``airdude/tfg-dpo-agentic-react-qwen36-r16``.

Coste estimado: ~$25 en H200 (~4-5 h con ~2988 pares + 3 épocas).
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
DATASET_SPLIT = "agentic_react_train"
OUTPUT_REPO = "airdude/tfg-dpo-agentic-react-qwen36-r16"
RUN_NAME = "agentic-react-qwen36-bf16-r16-beta01"
KEEP_COLS = ["prompt", "chosen", "rejected"]
N_EVAL = 200


def main() -> None:
    t0 = time.time()
    print("  DPO agéntico ReAct — Qwen3.6-27B (H200)", flush=True)
    print(f"  Modelo:  {MODEL_REPO}", flush=True)
    print(f"  Dataset: {DATASET_REPO} (split={DATASET_SPLIT})", flush=True)
    print(f"  Output:  {OUTPUT_REPO}", flush=True)
    print(f"  CUDA:    {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"  Device:  {prop.name} ({prop.total_memory / 1e9:.1f} GB)", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"  Repo OK: https://huggingface.co/{OUTPUT_REPO}", flush=True)

    print("\n[1/4] Cargando dataset...", flush=True)
    full = load_dataset(DATASET_REPO, split=DATASET_SPLIT, token=token)
    full = full.shuffle(seed=42)
    n_total = len(full)
    n_eval = min(N_EVAL, max(1, n_total // 10))
    n_train = n_total - n_eval
    train_ds = full.select(range(n_train))
    eval_ds = full.select(range(n_train, n_train + n_eval))
    for ds_name, ds in (("train", train_ds), ("eval", eval_ds)):
        drop = [c for c in ds.column_names if c not in KEEP_COLS]
        if drop:
            if ds_name == "train":
                train_ds = ds.remove_columns(drop)
            else:
                eval_ds = ds.remove_columns(drop)
    print(f"      Train: {len(train_ds)}, Eval: {len(eval_ds)}", flush=True)

    print(f"\n[2/4] Cargando {MODEL_REPO}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, torch_dtype=torch.bfloat16, device_map="auto", token=token,
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )

    dpo_cfg = DPOConfig(
        output_dir=f"./checkpoints/{RUN_NAME}",
        beta=0.1, learning_rate=3e-6, num_train_epochs=3,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        warmup_ratio=0.1, weight_decay=0.0, lr_scheduler_type="cosine",
        max_grad_norm=1.0, optim="adamw_torch_fused",
        logging_steps=10, save_strategy="steps", save_steps=100, save_total_limit=3,
        eval_strategy="steps", eval_steps=100, per_device_eval_batch_size=1,
        push_to_hub=True, hub_model_id=OUTPUT_REPO, hub_token=token, hub_private_repo=True,
        hub_strategy="every_save", bf16=True, report_to="none",
        run_name=RUN_NAME, remove_unused_columns=False, seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print("\n[3/4] Construyendo DPOTrainer...", flush=True)
    trainer = DPOTrainer(
        model=model, args=dpo_cfg, train_dataset=train_ds, eval_dataset=eval_ds,
        processing_class=tokenizer, peft_config=peft_cfg,
    )

    print(f"\n[4/4] Entrenando 3 epocas sobre {len(train_ds)} pares turn-by-turn...", flush=True)
    result = trainer.train()
    print(f"\n      Train metrics: {result.metrics}", flush=True)
    eval_metrics = trainer.evaluate()
    print(f"      Eval metrics: {eval_metrics}", flush=True)

    elapsed = (time.time() - t0) / 60
    print(f"  DPO agéntico ReAct COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Modelo: https://huggingface.co/{OUTPUT_REPO}", flush=True)


if __name__ == "__main__":
    main()
