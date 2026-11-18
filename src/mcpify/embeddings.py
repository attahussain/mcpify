"""Local, offline text embeddings (bge-small-en-v1.5, ONNX, via fastembed).

The model weights are read from a directory on disk (``Settings.embedding_model_path``).
Nothing is ever downloaded: offline mode is forced before the hub libraries are imported,
the model is loaded from an explicit directory rather than resolved by name, and a missing
or incomplete directory is an error, not a trigger to fetch weights.
"""

from __future__ import annotations

import os

# Force offline mode *before* fastembed / huggingface_hub are imported: huggingface_hub reads
# HF_HUB_OFFLINE once, at import time, into a module constant. Assigned unconditionally (not
# setdefault) so an inherited "0" cannot re-enable network access.
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_var] = "1"

from pathlib import Path  # noqa: E402

from fastembed import TextEmbedding  # noqa: E402

from mcpify.config import Settings  # noqa: E402

# The registry name fastembed knows this model by. It only selects the pooling/normalisation
# recipe and the ONNX file name; the weights themselves come from the directory we pass in.
_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_REQUIRED_FILES = (
    "model_optimized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


class Embedder:
    """Embeds text into unit-length vectors using a locally stored model.

    The model is loaded once, at construction. Construct one per process and reuse it.
    """

    dimension: int

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        directory = Path(model_path)
        if not directory.is_dir():
            raise FileNotFoundError(f"Embedding model directory not found: {directory}")
        missing = [name for name in _REQUIRED_FILES if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Embedding model directory {directory} is missing: {', '.join(missing)}"
            )
        self._model = TextEmbedding(
            model_name=_MODEL_NAME,
            specific_model_path=str(directory),
            local_files_only=True,
            providers=["CPUExecutionProvider"],
        )
        self.dimension = len(self.embed_query("dimension probe"))

    @classmethod
    def from_settings(cls, settings: Settings) -> Embedder:
        return cls(settings.embedding_model_path)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed chunk texts, returning one vector per input, in order."""
        if not texts:
            return []
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return [float(x) for x in next(iter(self._model.embed([text])))]
