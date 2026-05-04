"""Reproducibilidad: semillas para los generadores aleatorios disponibles.

Fija de forma cohesionada las semillas de:
  * ``random`` (stdlib)
  * ``numpy`` si está instalado
  * ``torch`` (CPU + CUDA + MPS) si está instalado
  * ``transformers.set_seed`` si está disponible
  * Variable de entorno ``PYTHONHASHSEED`` para hashing determinista

Se importa de forma defensiva: el paquete core no depende de torch ni de
transformers, por lo que la función opera en grado ``best-effort``.
"""

from __future__ import annotations

import os
import random
from contextlib import suppress

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, *, deterministic_torch: bool = True) -> int:
    """Fija las semillas de todos los generadores disponibles en el proceso.

    Args:
        seed: valor entero de la semilla. Se exporta también a
            ``PYTHONHASHSEED`` para procesos hijos.
        deterministic_torch: si es ``True`` y torch está disponible, configura
            ``torch.use_deterministic_algorithms(True)``. Puede degradar el
            rendimiento, conviene desactivarlo en entrenamientos largos.

    Returns:
        La semilla efectivamente fijada (idéntica al argumento).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    with suppress(ImportError):
        import numpy as np  # noqa: PLC0415

        np.random.seed(seed)

    with suppress(ImportError):
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        if deterministic_torch:
            with suppress(RuntimeError):
                torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    with suppress(ImportError):
        from transformers import set_seed as transformers_set_seed  # noqa: PLC0415

        transformers_set_seed(seed)

    return seed
