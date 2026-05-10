# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.5.1",
#     "torchvision==0.20.1",
#     "diffusers>=0.30,<0.35",
#     "transformers>=4.48,<4.55",
#     "peft>=0.14,<0.18",
#     "accelerate>=1.3,<1.10",
#     "datasets>=3.2,<4.0",
#     "huggingface-hub>=0.28,<1.0",
#     "Pillow>=10.0",
#     "safetensors>=0.5",
# ]
# ///
"""Diffusion-DPO sobre SDXL siguiendo Wallace et al. (2024).

Pipeline autocontenido para HF Jobs:

1. Carga ``stabilityai/stable-diffusion-xl-base-1.0`` con sus dos text encoders,
   VAE y UNet en bf16.
2. Envuelve el UNet con un adaptador LoRA r=8 sobre las proyecciones de
   atención. El resto de pesos quedan congelados.
3. Clona el UNet original sin LoRA y lo congela como modelo de referencia.
4. Recorre el dataset ``kashif/pickascore`` (validation split, ~500 pares con
   imágenes embebidas) filtrando los pares con preferencia inequívoca.
5. Para cada par calcula la pérdida Diffusion-DPO de Wallace 2024::

       L = -log σ(-β·(Δ_w - Δ_l))
       Δ_x = ‖ε - ε̂_θ(x_t,t)‖² - ‖ε - ε̂_ref(x_t,t)‖²

6. Publica el adaptador LoRA resultante en repositorio privado.

Configuración por defecto (overridable vía env vars):

* ``DDPO_N_PAIRS``  — pares máximos del dataset (def. 500).
* ``DDPO_EPOCHS``   — épocas (def. 2).
* ``DDPO_BETA``     — temperatura DPO (def. 2000).
* ``DDPO_LR``       — tasa de aprendizaje (def. 1e-8).
* ``DDPO_GRAD_ACCUM`` — gradient accumulation (def. 4).
* ``DDPO_RESOLUTION`` — resolución de entrenamiento (def. 1024).
* ``DDPO_MAX_STEPS`` — si >0, limita el número de pasos (smoke runs).

Flavor: ``a100-large`` (80 GB) o ``h200`` (141 GB). El stack SDXL + ref UNet +
LoRA + activations entra cómodamente en 80 GB.
"""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model
from PIL import Image
from torchvision import transforms

MODEL_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
DATASET_REPO = "kashif/pickascore"
OUTPUT_REPO = "airdude/tfg-diffusion-dpo-sdxl-r8"
RUN_NAME = "diffusion-dpo-sdxl-r8-beta2000"


def encode_prompt_sdxl(
    prompt: str,
    text_encoder_1,
    text_encoder_2,
    tokenizer_1,
    tokenizer_2,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Codifica el prompt con los dos encoders de SDXL.

    Devuelve ``(prompt_embeds, pooled_embeds)`` donde:
    * ``prompt_embeds`` concatena las hidden states de los dos encoders.
    * ``pooled_embeds`` es el pooler output del encoder 2 (usado en added_cond).
    """
    text_input_1 = tokenizer_1(
        prompt,
        padding="max_length",
        max_length=tokenizer_1.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    text_input_2 = tokenizer_2(
        prompt,
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)

    with torch.no_grad():
        prompt_embeds_1 = text_encoder_1(text_input_1, output_hidden_states=True).hidden_states[-2]
        out_2 = text_encoder_2(text_input_2, output_hidden_states=True)
        prompt_embeds_2 = out_2.hidden_states[-2]
        pooled_embeds = out_2[0]

    prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
    return prompt_embeds, pooled_embeds


def build_time_ids(resolution: int, device, dtype) -> torch.Tensor:
    """SDXL exige time_ids = (orig_h, orig_w, crop_top, crop_left, target_h, target_w)."""
    add_time_ids = torch.tensor(
        [[resolution, resolution, 0, 0, resolution, resolution]],
        device=device,
        dtype=dtype,
    )
    return add_time_ids


def main() -> None:
    t0 = time.time()
    n_pairs = int(os.environ.get("DDPO_N_PAIRS", "500"))
    n_epochs = int(os.environ.get("DDPO_EPOCHS", "2"))
    beta = float(os.environ.get("DDPO_BETA", "2000"))
    lr = float(os.environ.get("DDPO_LR", "1e-8"))
    grad_accum = int(os.environ.get("DDPO_GRAD_ACCUM", "4"))
    resolution = int(os.environ.get("DDPO_RESOLUTION", "1024"))
    max_steps = int(os.environ.get("DDPO_MAX_STEPS", "0"))

    print("  Diffusion-DPO — SDXL + LoRA r=8 + Pickascore", flush=True)
    print(f"  Base:       {MODEL_REPO}", flush=True)
    print(f"  Dataset:    {DATASET_REPO}", flush=True)
    print(f"  Output:     {OUTPUT_REPO}", flush=True)
    print(f"  n_pairs:    {n_pairs}    epochs: {n_epochs}    grad_accum: {grad_accum}", flush=True)
    print(f"  beta:       {beta}    lr: {lr}    resolution: {resolution}", flush=True)
    print(f"  max_steps:  {max_steps if max_steps > 0 else 'no cap'}", flush=True)
    print(f"  CUDA:       {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"  Device:     {prop.name} ({prop.total_memory / 1e9:.1f} GB)", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    device = "cuda"
    dtype = torch.bfloat16

    print("\n[1/5] Creando pipeline SDXL...", flush=True)
    t_load = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_REPO,
        torch_dtype=dtype,
        token=token,
    )
    pipe.to(device)
    print(f"      Pipeline OK en {(time.time() - t_load):.1f}s", flush=True)
    print(f"      VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    vae = pipe.vae
    unet = pipe.unet
    text_encoder_1 = pipe.text_encoder
    text_encoder_2 = pipe.text_encoder_2
    tokenizer_1 = pipe.tokenizer
    tokenizer_2 = pipe.tokenizer_2
    scheduler = pipe.scheduler

    vae.requires_grad_(False).eval()
    text_encoder_1.requires_grad_(False).eval()
    text_encoder_2.requires_grad_(False).eval()

    print("\n[2/5] Cargando UNet de referencia (frozen)...", flush=True)
    ref_unet = UNet2DConditionModel.from_pretrained(
        MODEL_REPO, subfolder="unet", torch_dtype=dtype, token=token,
    ).to(device)
    ref_unet.requires_grad_(False).eval()
    print(f"      Ref UNet OK. VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    print("\n[3/5] Adaptando UNet con LoRA r=8...", flush=True)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        bias="none",
    )
    unet_lora = get_peft_model(unet, lora_cfg)
    unet_lora.print_trainable_parameters()
    if hasattr(unet_lora, "enable_gradient_checkpointing"):
        unet_lora.enable_gradient_checkpointing()
    elif hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        [p for p in unet_lora.parameters() if p.requires_grad],
        lr=lr,
    )

    print("\n[4/5] Cargando y filtrando dataset...", flush=True)
    ds = load_dataset(DATASET_REPO, split="validation", token=token)
    n_raw = len(ds)
    ds = ds.filter(lambda r: r.get("label_0") != r.get("label_1") and r.get("jpg_0") and r.get("jpg_1"))
    if len(ds) > n_pairs:
        ds = ds.select(range(n_pairs))
    print(f"      Dataset: raw={n_raw}, válidos={len(ds)}, usados={len(ds)}", flush=True)

    image_transform = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def load_image_bytes(b: bytes) -> torch.Tensor:
        img = Image.open(io.BytesIO(b)).convert("RGB")
        return image_transform(img)

    print("\n[5/5] Bucle de entrenamiento Diffusion-DPO...", flush=True)
    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)

    total_steps = 0
    accum_count = 0
    loss_log: list[float] = []
    optimizer.zero_grad()
    unet_lora.train()

    for epoch in range(n_epochs):
        ds_epoch = ds.shuffle(seed=42 + epoch)
        for idx, row in enumerate(ds_epoch):
            try:
                if float(row["label_0"]) > float(row["label_1"]):
                    chosen_b, rejected_b = row["jpg_0"], row["jpg_1"]
                else:
                    chosen_b, rejected_b = row["jpg_1"], row["jpg_0"]
                chosen_img = load_image_bytes(chosen_b).unsqueeze(0).to(device, dtype=dtype)
                rejected_img = load_image_bytes(rejected_b).unsqueeze(0).to(device, dtype=dtype)
            except Exception as e:
                print(f"  skip {idx}: {e}", flush=True)
                continue

            with torch.no_grad():
                lat_w = vae.encode(chosen_img).latent_dist.sample() * vae.config.scaling_factor
                lat_l = vae.encode(rejected_img).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(lat_w)
            timestep = torch.randint(
                0, scheduler.config.num_train_timesteps, (1,), device=device
            ).long()
            noisy_w = scheduler.add_noise(lat_w, noise, timestep)
            noisy_l = scheduler.add_noise(lat_l, noise, timestep)

            prompt_embeds, pooled = encode_prompt_sdxl(
                row["caption"], text_encoder_1, text_encoder_2,
                tokenizer_1, tokenizer_2, device,
            )
            prompt_embeds = prompt_embeds.to(dtype)
            pooled = pooled.to(dtype)
            time_ids = build_time_ids(resolution, device, dtype)
            added_cond = {"text_embeds": pooled, "time_ids": time_ids}

            pred_w = unet_lora(
                noisy_w, timestep, encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond,
            ).sample
            pred_l = unet_lora(
                noisy_l, timestep, encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond,
            ).sample

            with torch.no_grad():
                ref_pred_w = ref_unet(
                    noisy_w, timestep, encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond,
                ).sample
                ref_pred_l = ref_unet(
                    noisy_l, timestep, encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond,
                ).sample

            model_loss_w = F.mse_loss(pred_w.float(), noise.float(), reduction="mean")
            model_loss_l = F.mse_loss(pred_l.float(), noise.float(), reduction="mean")
            ref_loss_w = F.mse_loss(ref_pred_w.float(), noise.float(), reduction="mean")
            ref_loss_l = F.mse_loss(ref_pred_l.float(), noise.float(), reduction="mean")

            delta_w = model_loss_w - ref_loss_w
            delta_l = model_loss_l - ref_loss_l
            loss = -F.logsigmoid(-beta * (delta_w - delta_l))
            (loss / grad_accum).backward()

            accum_count += 1
            if accum_count >= grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in unet_lora.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0
                total_steps += 1
                loss_log.append(float(loss.item()))
                if total_steps % 5 == 0 or total_steps == 1:
                    elapsed = (time.time() - t0) / 60
                    mean_recent = sum(loss_log[-10:]) / max(1, len(loss_log[-10:]))
                    print(
                        f"  step {total_steps:4d}/epoch {epoch+1} | loss={float(loss.item()):.4f} "
                        f"| mean10={mean_recent:.4f} | Δw={delta_w.item():+.5f} Δl={delta_l.item():+.5f} "
                        f"| elapsed {elapsed:.1f} min",
                        flush=True,
                    )
                if max_steps > 0 and total_steps >= max_steps:
                    break
        if max_steps > 0 and total_steps >= max_steps:
            break

    print(f"\nEntrenamiento terminado: {total_steps} pasos optimizador", flush=True)
    print(f"      Loss final: {loss_log[-1] if loss_log else float('nan'):.4f}", flush=True)
    print(f"      Loss media: {sum(loss_log)/max(1,len(loss_log)):.4f}", flush=True)

    out_dir = Path("./lora_adapter")
    out_dir.mkdir(parents=True, exist_ok=True)
    unet_lora.save_pretrained(out_dir)
    readme_path = out_dir / "README.md"
    if readme_path.exists():
        readme_path.unlink()
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=OUTPUT_REPO,
        repo_type="model",
        commit_message=f"Final LoRA adapter — {total_steps} steps, β={beta}, lr={lr}",
        allow_patterns=["adapter_*", "*.safetensors", "*.json"],
    )

    elapsed = (time.time() - t0) / 60
    print(f"  Diffusion-DPO COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Adapter: https://huggingface.co/{OUTPUT_REPO}", flush=True)


if __name__ == "__main__":
    main()
