"""Settings globales del paquete leídos del entorno y de ``.env``.

Implementado con ``pydantic-settings``: la clase :class:`Settings` define los
campos esperados, validados con tipos y restricciones, y se cachea como
singleton mediante :func:`get_settings`.

Convenciones:
  * Las variables de entorno se prefijan con ``HF_`` para los repos del Hub y
    sin prefijo para configuración general.
  * El fichero ``.env`` se carga automáticamente desde la raíz del paquete
    (``experiments/.env``); puede sobreescribirse con la variable
    ``TFG_DPO_ENV_FILE``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from tfg_dpo.utils.paths import project_root

LogFormat = Literal["console", "json"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _default_env_file() -> Path:
    """Resuelve el fichero ``.env`` a usar (override por env var)."""
    override = os.environ.get("TFG_DPO_ENV_FILE")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / ".env"


class Settings(BaseSettings):
    """Configuración global del proceso.

    Todos los campos pueden sobreescribirse vía variables de entorno
    homónimas (case-insensitive) o vía el fichero ``.env``.
    """

    model_config = SettingsConfigDict(
        env_file=_default_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    hf_token: SecretStr | None = Field(
        default=None,
        description="Token de Hugging Face con permisos de escritura.",
    )
    hf_username: str = Field(
        default="airdude",
        description="Username de Hugging Face del autor.",
    )
    hf_datasets_repo: str = Field(
        default="airdude/tfg-datasets",
        description="Repo HF donde se publican los datasets de preferencias.",
    )
    hf_models_repo: str = Field(
        default="airdude/tfg-models",
        description="Repo HF donde se publican los checkpoints LoRA.",
    )
    hf_sessions_repo: str = Field(
        default="airdude/tfg-sessions",
        description="Repo HF donde se publican logs y trazas de los jobs.",
    )
    hf_create_private: bool = Field(
        default=True,
        description="Si los repos creados deben ser privados por defecto.",
    )

    log_level: LogLevel = Field(default="INFO")
    log_format: LogFormat = Field(default="console")

    random_seed: int = Field(default=42, ge=0)

    cache_dir: Path | None = Field(default=None)
    data_dir: Path | None = Field(default=None)

    @field_validator("hf_datasets_repo", "hf_models_repo", "hf_sessions_repo")
    @classmethod
    def _validate_repo_id(cls, v: str) -> str:
        if "/" not in v or v.startswith("/") or v.endswith("/"):
            msg = f"Repo HF inválido: {v!r} (formato esperado 'usuario/nombre')"
            raise ValueError(msg)
        return v

    @property
    def has_hf_token(self) -> bool:
        """Indica si el token está presente y no vacío."""
        return self.hf_token is not None and bool(self.hf_token.get_secret_value())

    def hf_token_or_raise(self) -> str:
        """Devuelve el token o lanza ``RuntimeError`` con un mensaje accionable."""
        if not self.has_hf_token:
            msg = (
                "HF_TOKEN no configurado. Define la variable en el entorno o en "
                "experiments/.env (consulta .env.example)."
            )
            raise RuntimeError(msg)
        assert self.hf_token is not None
        return self.hf_token.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Devuelve la instancia singleton de :class:`Settings`."""
    return Settings()
