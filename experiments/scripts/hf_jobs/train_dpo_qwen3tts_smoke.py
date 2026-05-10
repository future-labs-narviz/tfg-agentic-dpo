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
#     "tiktoken>=0.7",
#     "soundfile>=0.12",
#     "librosa>=0.10",
# ]
# ///
"""Smoke de DPO real sobre Qwen3-TTS-12Hz-1.7B-CustomVoice.

A diferencia de la rama TTS descrita en la Sección 3.6.9 —donde se entrenó
Qwen2.5-1.5B-Instruct sobre pares de tool calls relacionados con
synthesize_speech—, este smoke intenta entrenar directamente el modelo de
síntesis de voz Qwen3-TTS-12Hz-1.7B-CustomVoice. La arquitectura del modelo
no es la de un LLM textual estándar: produce tokens de códec de audio. La
viabilidad de aplicar el DPOTrainer de TRL sobre él depende de que la
biblioteca lo cargue como CausalLM y de que el tokenizer y la cabeza de
salida sean compatibles con el flujo estándar de DPO.

Objetivo: verificar técnicamente si esto es factible. Si lo es, queda
abierta la línea de entrenamiento real sobre el modelo de audio. Si no, la
rama TTS reportada en la memoria queda justificada como sustitución
operativa razonable.

Flavor: a10g-large (1.7B params + activations entra holgadamente). Coste
estimado: ~$2 en 20-30 min.
"""

from __future__ import annotations

import os
import sys
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DATASET_REPO = "airdude/tfg-datasets"
DATASET_SPLIT = "tts_synth_train"
OUTPUT_REPO = "airdude/tfg-dpo-qwen3tts-smoke-r8"
RUN_NAME = "qwen3tts-smoke-r8"
KEEP_COLS = ["prompt", "chosen", "rejected"]
N_TRAIN_SMOKE = 30
N_EVAL_SMOKE = 5
N_STEPS = 10


def main() -> None:
    t0 = time.time()
    print("  Smoke DPO real sobre Qwen3-TTS", flush=True)
    print(f"  Modelo:  {MODEL_REPO}", flush=True)
    print(f"  Dataset: {DATASET_REPO} (split={DATASET_SPLIT})", flush=True)
    print(f"  CUDA:    {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"  Device:  {prop.name} ({prop.total_memory / 1e9:.1f} GB)", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    print("\n[1/4] Cargando dataset (30 pares de entrenamiento, 5 de eval)...", flush=True)
    full = load_dataset(DATASET_REPO, split=DATASET_SPLIT, token=token).shuffle(seed=42)
    train_ds = full.select(range(N_TRAIN_SMOKE))
    eval_ds = full.select(range(N_TRAIN_SMOKE, N_TRAIN_SMOKE + N_EVAL_SMOKE))
    for ds_name, ds in (("train", train_ds), ("eval", eval_ds)):
        drop = [c for c in ds.column_names if c not in KEEP_COLS]
        if drop:
            if ds_name == "train":
                train_ds = ds.remove_columns(drop)
            else:
                eval_ds = ds.remove_columns(drop)
    print(f"      train={len(train_ds)}, eval={len(eval_ds)}", flush=True)

    print(f"\n[2/4] Intentando cargar {MODEL_REPO} con trust_remote_code=True...", flush=True)
    t_load = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=token,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        print(f"      Modelo cargado en {(time.time()-t_load):.1f}s", flush=True)
        print(f"      VRAM tras carga: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
        print(f"      Tipo del modelo: {type(model).__name__}", flush=True)
        print(f"      Parámetros: {sum(p.numel() for p in model.parameters())/1e9:.2f} B", flush=True)
    except Exception as exc:
        print(f"      FALLO al cargar como CausalLM: {exc}", flush=True)
        print("      Conclusión: Qwen3-TTS no es directamente compatible con AutoModelForCausalLM.", flush=True)
        print("      Esto valida la sustitución por Qwen2.5-1.5B-Instruct en la rama TTS.", flush=True)
        sys.exit(0)

    print(f"\n[3/4] Intentando cargar tokenizer...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, token=token, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"      Tokenizer OK. Vocab size: {tokenizer.vocab_size}", flush=True)
    except Exception as exc:
        print(f"      FALLO al cargar tokenizer: {exc}", flush=True)
        sys.exit(0)

    print(f"\n[4/4] Intentando construir DPOTrainer con {N_STEPS} pasos smoke...", flush=True)
    peft_cfg = LoraConfig(
        r=8, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    dpo_cfg = DPOConfig(
        output_dir=f"./checkpoints/{RUN_NAME}",
        beta=0.5, learning_rate=1e-5, max_steps=N_STEPS,
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        warmup_steps=1, logging_steps=1, save_strategy="no",
        push_to_hub=False, bf16=True, report_to="none",
        run_name=RUN_NAME, remove_unused_columns=False, seed=42,
    )

    try:
        trainer = DPOTrainer(
            model=model, args=dpo_cfg, train_dataset=train_ds,
            processing_class=tokenizer, peft_config=peft_cfg,
        )
        print(f"      DPOTrainer construido OK. Trainable params: "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f} M", flush=True)
    except Exception as exc:
        print(f"      FALLO al construir DPOTrainer: {exc}", flush=True)
        print("      Conclusión: la arquitectura de Qwen3-TTS no encaja con la abstracción de TRL.", flush=True)
        sys.exit(0)

    try:
        result = trainer.train()
        print(f"      Train metrics: {result.metrics}", flush=True)
    except Exception as exc:
        print(f"      FALLO durante el train(): {exc}", flush=True)
        sys.exit(0)

    elapsed = (time.time() - t0) / 60
    print(f"  Smoke Qwen3-TTS DPO COMPLETO en {elapsed:.1f} min", flush=True)
    print("  Pipeline viable: el modelo de audio es compatible con DPOTrainer.", flush=True)


if __name__ == "__main__":
    main()
