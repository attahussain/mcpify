"""Runtime settings, loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, model_validator

ENV_DATA_DIR = "MCPIFY_DATA_DIR"
ENV_EMBEDDING_MODEL_PATH = "MCPIFY_EMBEDDING_MODEL_PATH"


def default_data_dir() -> Path:
    return Path.home() / ".mcpify"


class Settings(BaseModel):
    """Paths used by mcpify. Unset paths derive from ``data_dir``."""

    data_dir: Path
    index_dir: Path
    db_path: Path
    embedding_model_path: Path

    @model_validator(mode="before")
    @classmethod
    def _derive_defaults(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        data_dir = Path(values.setdefault("data_dir", default_data_dir()))
        values["data_dir"] = data_dir
        values.setdefault("index_dir", data_dir / "index")
        values.setdefault("db_path", data_dir / "mcpify.db")
        values.setdefault("embedding_model_path", data_dir / "models" / "embedding")
        return values

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        kwargs: dict[str, Any] = {}
        if env.get(ENV_DATA_DIR):
            kwargs["data_dir"] = Path(env[ENV_DATA_DIR])
        if env.get(ENV_EMBEDDING_MODEL_PATH):
            kwargs["embedding_model_path"] = Path(env[ENV_EMBEDDING_MODEL_PATH])
        return cls(**kwargs)
