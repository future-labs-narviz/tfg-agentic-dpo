# DPO multimodal — código experimental

Código de los experimentos de alineamiento por Direct Preference Optimization
(DPO) sobre modelos generativos multimodales de código abierto. Cubre
DPO agéntico sobre Qwen3.6-27B en dos vertientes (estática y ReAct turn-by-turn),
DPO sobre tres ramas de audio (TTS, música, SFX) y Diffusion-DPO sobre SDXL,
con un smoke verificado de VideoDPO sobre Wan 2.2.

## Estructura

```
experiments/
├── src/tfg_dpo/          # Paquete instalable (uv-managed)
│   ├── config/           # ExperimentConfig (Pydantic) + Settings
│   ├── tools/            # Tools del agente (image, video, music, tts, sfx)
│   ├── data/             # Esquemas de preferencias, generadores, validadores
│   ├── training/         # Wrappers DPO (TRL, Diffusion-DPO, TTS-DPO)
│   ├── jobs/             # Orquestación de HF Jobs
│   ├── cli/              # Entrypoints typer
│   └── utils/            # Logging, seeds, paths
├── scripts/hf_jobs/      # Scripts PEP 723 ejecutados en HF Jobs
├── configs/              # YAML por experimento
├── tests/                # pytest, 154 tests, cobertura ~92 %
├── pyproject.toml
└── README.md
```

## Cómo correr los experimentos

```bash
cd experiments
uv sync --extra training
hf jobs uv run --flavor h200 \
  scripts/hf_jobs/train_dpo_agent_a100.py
```

Cada script PEP 723 declara sus dependencias inline, lo que permite lanzarlo
sobre HF Jobs sin instalar el paquete completo en el contenedor remoto.

## Adaptadores publicados

Diez adaptadores LoRA en `airdude/` en Hugging Face Hub (privados):

| Adapter | Modelo base | Hardware | Propósito |
|---|---|---|---|
| `tfg-dpo-agentic-qwen36-r16` | Qwen3.6-27B | H200 | Run agéntico principal (β=0,1) |
| `tfg-dpo-agentic-qwen36-r16-beta05` | Qwen3.6-27B | H200 | Ablación β=0,05 |
| `tfg-dpo-agentic-qwen36-r16-beta20` | Qwen3.6-27B | H200 | Ablación β=0,20 |
| `tfg-dpo-agentic-react-qwen36-r16` | Qwen3.6-27B | H200 | Vertiente ReAct turn-by-turn |
| `tfg-dpo-tts-qwen25-15b-r16` | Qwen2.5-1.5B-Instruct | A10G | Rama TTS |
| `tfg-dpo-music-qwen25-15b-r16` | Qwen2.5-1.5B-Instruct | A10G | Rama música |
| `tfg-dpo-sfx-qwen25-15b-r16` | Qwen2.5-1.5B-Instruct | A10G | Rama SFX |
| `tfg-diffusion-dpo-sdxl-r8` | stable-diffusion-xl-base-1.0 | A100 | Diffusion-DPO a escala reducida |
| `tfg-video-dpo-wan22-r8` | Wan-AI/Wan2.2-T2V-A14B | H200 | VideoDPO smoke |
| `tfg-demo-outputs` | — | A100/H200 | Artefactos demo Fase 6 |

Datasets de preferencias en `airdude/tfg-datasets` con tres splits:
`train` (agéntico estático), `agentic_react_train` (ReAct turn-by-turn) y
`tts_synth_train` (TTS sintético).

## Licencia

Apache 2.0 — los modelos base son todos de licencia abierta.
