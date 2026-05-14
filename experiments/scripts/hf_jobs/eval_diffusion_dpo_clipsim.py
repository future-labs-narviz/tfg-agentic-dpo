# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.5.1",
#     "torchvision==0.20.1",
#     "diffusers>=0.30,<0.35",
#     "transformers>=4.48,<4.55",
#     "peft>=0.14,<0.18",
#     "accelerate>=1.3,<1.10",
#     "huggingface-hub>=0.28,<1.0",
#     "Pillow>=10.0",
#     "safetensors>=0.5",
# ]
# ///
"""Evaluación CLIPSIM del adapter Diffusion-DPO sobre SDXL.

Genera N imágenes (semilla fija) con el modelo base y N con el modelo base
más el adapter LoRA sobre un conjunto fijo de prompts. Mide la alineación
texto-imagen (CLIPSIM) y reporta la comparativa.

Variables de entorno:
* ``DDPO_EVAL_N``           — nº de prompts (def. 20).
* ``DDPO_EVAL_STEPS``        — pasos de denoising (def. 30).
* ``DDPO_EVAL_GUIDANCE``     — CFG scale (def. 5.0).
* ``DDPO_EVAL_RESOLUTION``   — resolución (def. 1024).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
ADAPTER_REPO = "airdude/tfg-diffusion-dpo-sdxl-r8"
CLIP_REPO = "openai/clip-vit-large-patch14"
OUTPUT_PATH = Path("/data/diffusion_eval_summary.json")
IMAGES_DIR = Path("/data/diffusion_eval_samples")

PROMPTS: list[str] = [
    "A serene Japanese garden with cherry blossoms and a koi pond at golden hour",
    "Studio portrait of a smiling elderly woman, soft lighting, shallow depth of field",
    "An astronaut riding a horse on the moon, cinematic lighting, photorealistic",
    "A medieval castle on top of a misty mountain at dawn, fantasy art",
    "A cozy coffee shop interior with warm lighting and bookshelves",
    "A close-up macro photograph of a dewdrop on a rose petal",
    "Cyberpunk street at night with neon signs and rain reflections, ultra-detailed",
    "A handcrafted ceramic mug next to an open leather notebook on a wooden desk",
    "A golden retriever puppy playing in autumn leaves in a forest",
    "A futuristic city skyline at sunset with flying cars",
    "Oil painting of a bowl of fresh fruit on a rustic kitchen table, still life",
    "A surreal underwater scene with a giant turtle swimming through ancient ruins",
    "A snow-covered alpine village at twilight with warm lights in windows",
    "A barista pouring latte art into a porcelain cup in a sunlit café",
    "An ancient library with towering bookshelves and floating dust particles in light beams",
    "A red panda eating bamboo in a rainforest canopy, wildlife photography",
    "A jazz quartet performing in a smoky 1950s nightclub, black and white",
    "A wide aerial view of a tropical island with turquoise water and white sand beaches",
    "A steampunk airship floating above a Victorian city, intricate brass details",
    "A close portrait of a Bengal tiger walking through tall grass at sunrise",
    "A children's bedroom decorated with hand-painted wall art and a tent fort",
    "A vintage bicycle leaning against a stone wall covered in ivy",
    "A bowl of steaming ramen with green onions and a soft-boiled egg",
    "Northern lights dancing over a frozen Scandinavian lake at midnight",
    "A potter shaping a clay vessel on a wheel, hands and clay in motion blur",
    "A small wooden cabin in a dense pine forest covered in fresh snow",
    "A street market in Marrakech with vibrant spices and woven baskets",
    "A close-up of a bumblebee landing on a sunflower",
    "A dramatic stormy seascape with lighthouse on a rocky cliff at dusk",
    "A peaceful Zen rock garden with raked sand patterns and a single bonsai tree",
]


def main() -> None:
    t0 = time.time()
    n_prompts = int(os.environ.get("DDPO_EVAL_N", "20"))
    n_steps = int(os.environ.get("DDPO_EVAL_STEPS", "30"))
    guidance = float(os.environ.get("DDPO_EVAL_GUIDANCE", "5.0"))
    resolution = int(os.environ.get("DDPO_EVAL_RESOLUTION", "1024"))

    print("  Diffusion-DPO eval — CLIPSIM base vs adapter", flush=True)
    print(f"  Base:    {MODEL_REPO}", flush=True)
    print(f"  Adapter: {ADAPTER_REPO}", flush=True)
    print(f"  N:       {n_prompts}    steps: {n_steps}    CFG: {guidance}", flush=True)
    print(f"  Resol:   {resolution}", flush=True)
    print(f"  CUDA:    {torch.cuda.is_available()}", flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN no encontrado.")

    prompts = PROMPTS[:n_prompts]
    print(f"\n[1/4] Cargando pipeline SDXL...", flush=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_REPO, torch_dtype=torch.bfloat16, token=token,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    base_images: list[Image.Image] = []
    print(f"\n[2/4] Generando {n_prompts} imágenes con BASE...", flush=True)
    for i, prompt in enumerate(prompts):
        gen = torch.Generator(device="cuda").manual_seed(42 + i)
        out = pipe(
            prompt=prompt, num_inference_steps=n_steps, guidance_scale=guidance,
            height=resolution, width=resolution, generator=gen,
        )
        img = out.images[0]
        img.save(IMAGES_DIR / f"base_{i:02d}.png")
        base_images.append(img)
        elapsed = (time.time() - t0) / 60
        print(f"  base [{i+1:2d}/{n_prompts}] elapsed {elapsed:.1f} min", flush=True)

    print(f"\n[3/4] Aplicando adapter y regenerando...", flush=True)
    pipe.load_lora_weights(ADAPTER_REPO, token=token)
    tuned_images: list[Image.Image] = []
    for i, prompt in enumerate(prompts):
        gen = torch.Generator(device="cuda").manual_seed(42 + i)
        out = pipe(
            prompt=prompt, num_inference_steps=n_steps, guidance_scale=guidance,
            height=resolution, width=resolution, generator=gen,
        )
        img = out.images[0]
        img.save(IMAGES_DIR / f"tuned_{i:02d}.png")
        tuned_images.append(img)
        elapsed = (time.time() - t0) / 60
        print(f"  tuned [{i+1:2d}/{n_prompts}] elapsed {elapsed:.1f} min", flush=True)

    print(f"\n[4/4] Cargando CLIP y midiendo CLIPSIM...", flush=True)
    del pipe
    torch.cuda.empty_cache()
    clip_model = CLIPModel.from_pretrained(CLIP_REPO, token=token).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_REPO, token=token)

    def clipsim(images: list[Image.Image], prompts: list[str]) -> list[float]:
        scores: list[float] = []
        for img, prompt in zip(images, prompts, strict=True):
            inputs = clip_proc(
                text=[prompt], images=[img], return_tensors="pt", padding=True, truncation=True,
            ).to("cuda")
            with torch.no_grad():
                outs = clip_model(**inputs)
            img_emb = outs.image_embeds / outs.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = outs.text_embeds / outs.text_embeds.norm(dim=-1, keepdim=True)
            sim = (img_emb * txt_emb).sum(dim=-1).item()
            scores.append(sim)
        return scores

    base_scores = clipsim(base_images, prompts)
    tuned_scores = clipsim(tuned_images, prompts)
    print("      CLIPSIM calculados.", flush=True)

    records = []
    wins_tuned = 0
    wins_base = 0
    for prompt, bs, ts in zip(prompts, base_scores, tuned_scores, strict=True):
        records.append({
            "prompt": prompt,
            "base_clipsim": bs,
            "tuned_clipsim": ts,
            "delta": ts - bs,
        })
        if ts > bs:
            wins_tuned += 1
        elif bs > ts:
            wins_base += 1

    summary = {
        "n_prompts": len(prompts),
        "base_mean_clipsim": sum(base_scores) / len(base_scores),
        "tuned_mean_clipsim": sum(tuned_scores) / len(tuned_scores),
        "delta_mean_clipsim": (sum(tuned_scores) - sum(base_scores)) / len(base_scores),
        "winrate_tuned": wins_tuned / len(prompts),
        "winrate_base": wins_base / len(prompts),
        "ties": len(prompts) - wins_tuned - wins_base,
        "per_prompt": records,
        "config": {
            "n_steps": n_steps, "guidance_scale": guidance, "resolution": resolution,
            "model": MODEL_REPO, "adapter": ADAPTER_REPO, "clip": CLIP_REPO,
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    elapsed = (time.time() - t0) / 60
    print(f"  Eval Diffusion-DPO COMPLETO en {elapsed:.1f} min", flush=True)
    print(f"  Base mean CLIPSIM:  {summary['base_mean_clipsim']:.4f}", flush=True)
    print(f"  Tuned mean CLIPSIM: {summary['tuned_mean_clipsim']:.4f}", flush=True)
    print(f"  Delta:              {summary['delta_mean_clipsim']:+.4f}", flush=True)
    print(f"  Win-rate tuned:     {summary['winrate_tuned']*100:.1f}%", flush=True)
    print(f"  Win-rate base:      {summary['winrate_base']*100:.1f}%", flush=True)
    print(f"  Resultados:         {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
