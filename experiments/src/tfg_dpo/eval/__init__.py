"""Capa de evaluación del paquete.

Los runners de evaluación efectivamente ejecutados durante el trabajo no
viven como módulos importables aquí sino como scripts autocontenidos
conformes a PEP 723 en ``experiments/scripts/hf_jobs/``:

* ``eval_dpo_agent.py``           — eval comparativo del adaptador agéntico
  estático frente al modelo base (Tablas 3.6, 3.7, 3.10).
* ``eval_react_runner.py``        — eval cruzado head-to-head entre las
  variantes estática y ReAct (Tabla 3.11).
* ``eval_diffusion_dpo_clipsim.py``— CLIPSIM del adaptador SDXL (Tabla 3.8).
* ``eval_sfx_dump.py``            — dump cualitativo para el Anexo E.

La elección de mantener los runners como scripts standalone, en lugar de
importarlos desde aquí, permite lanzarlos directamente con
``hf jobs uv run`` sin instalar el paquete completo en el contenedor
remoto y mantener cada experimento autoreplicable con sus dependencias
declaradas inline.
"""
