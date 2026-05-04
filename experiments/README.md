# tfg-dpo — fase experimental

Paquete Python que implementa los experimentos del TFG **Optimización de
Preferencias Directas (DPO) para Modelos Generativos Multimodales de Código
Abierto: Alineamiento Agéntico con Uso de Herramientas para Generación
Audiovisual Optimizada en Coste**.

> Este subdirectorio (`experiments/`) contiene únicamente la fase experimental
> en `src/tfg_dpo/`. La memoria académica del TFG vive en el directorio padre
> y no depende de este código.

## Requisitos

- Python 3.11
- [uv](https://docs.astral.sh/uv/) ≥ 0.5
- Cuenta de Hugging Face con suscripción PRO (HF Jobs)

## Instalación

```bash
cd experiments
uv sync --extra dev                # core + herramientas de calidad
# uv sync --extra all              # añade training + eval
make precommit-install             # opcional, instala git hooks
cp .env.example .env               # rellena HF_TOKEN y HF_USERNAME
```

`uv sync` crea un entorno virtual local en `.venv/` con la versión de Python
fijada por `.python-version` (3.11) y resuelve todas las dependencias del
`pyproject.toml`.

## Ejecución

Todas las tareas comunes están expuestas en el `Makefile`:

```bash
make help                          # lista de comandos disponibles
make lint                          # ruff check + mypy
make format                        # ruff format + autofix
make test-fast                     # tests sin red ni GPU
make smoke                         # smoke test (carga modelo pequeño)
make dataset-agentic               # genera dataset agéntico de tool calling
```

## Arquitectura

```
experiments/
├── src/tfg_dpo/
│   ├── config/         # Settings (Pydantic) + ExperimentConfig (YAML)
│   ├── tools/          # Herramientas Pydantic del agente:
│   │                   #   video, image, music, tts, sfx
│   ├── data/           # Esquemas de preferencias, generación agéntica,
│   │                   # mutaciones, validación, subida a HF Hub
│   ├── training/       # Wrappers DPO (TRL DPOTrainer, Diffusion-DPO, TTS-DPO)
│   ├── eval/           # Métricas (tool call accuracy, FID, CLIPSIM, MOS)
│   ├── utils/          # logging (structlog), seeds, paths
│   └── cli/            # entrypoints typer
├── configs/            # YAML por experimento
├── tests/              # pytest (sin GPU/red por defecto)
└── notebooks/          # análisis exploratorio
```

### Capas

1. **Dominio** (`tfg_dpo.tools`, `tfg_dpo.data.schemas`,
   `tfg_dpo.data.mutations`): lógica pura, sin efectos de red ni GPU,
   completamente testeable con pytest.
2. **Infraestructura** (`tfg_dpo.data.hub`, `tfg_dpo.training.*`,
   `tfg_dpo.eval.runner`): I/O contra HF Hub, transformers, TRL.
3. **Entrypoints** (`tfg_dpo.cli.*`): wrappers delgados sobre typer que
   cargan la configuración y orquestan el dominio.

### Convenciones

- **Tipado estático con mypy strict**: cero `Any` salvo en frontera con
  bibliotecas externas sin stubs.
- **Pydantic v2 para todos los esquemas**: tools, configs, datasets,
  resultados de evaluación.
- **structlog para logging estructurado**: cada log es JSON parseable.
- **Configuración por YAML + Pydantic Settings**: separación estricta
  entre código y configuración. Los hiperparámetros DPO viven en YAML.
- **Tests por capa**: tests unitarios sobre dominio (rápidos), tests de
  integración marcados con `@pytest.mark.integration` (HF Hub).

## Plan experimental

| Fase | Días | Resultado |
|---|---|---|
| F1 — Setup | 1-3 | Estructura, smoke test, repos HF privados |
| F2 — Datasets | 2-3 | Dataset agéntico (1k pares), Pick-a-Pic v2 (10k), TTS sintético (2k) |
| F3 — Entrenamientos | 4-9 | DPO agéntico (Qwen3.6-27B-FP8), Diffusion-DPO (ERNIE-Image), DPO TTS |
| F4 — Evaluación | 10-12 | Métricas: tool call accuracy, FID, CLIPSIM, MOS automático |
| F5 — Memoria final | 12-14 | Reescritura Sec 3.6 con resultados, figuras nuevas |

## Stack de modelos (todo Apache 2.0)

| Modalidad | Modelo | Repo HF |
|---|---|---|
| Agente target | Qwen3.6-27B-FP8 | `Qwen/Qwen3.6-27B-FP8` |
| Vídeo (T2V) | Wan 2.2-T2V-A14B | `Wan-AI/Wan2.2-T2V-A14B` |
| Imagen (T2I) | ERNIE-Image | `baidu/ERNIE-Image` |
| Música (T2M) | ACE-Step v1.5 | `ACE-Step/Ace-Step1.5` |
| TTS | Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| SFX (referencia) | TangoFlux + HunyuanVideo-Foley | — |

## Licencia

Apache-2.0. El código del paquete sigue la licencia de los modelos base.
