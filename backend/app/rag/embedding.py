"""Local multilingual sentence embeddings."""

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, cast

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class _SentenceTransformerModel(Protocol):
    def encode(
        self, sentences: list[str], *, normalize_embeddings: bool
    ) -> Sequence[Sequence[float]]:
        """Return normalized sentence vectors."""


class _SentenceTransformerModule(Protocol):
    SentenceTransformer: Callable[..., _SentenceTransformerModel]


class TextEmbedder(Protocol):
    """Interface for local text encoders used by ingestion and retrieval."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts as finite, dense vectors."""


class SentenceTransformerEmbedder:
    """Run the multilingual MiniLM model locally on CPU."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        try:
            module = cast(
                _SentenceTransformerModule,
                import_module("sentence_transformers"),
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                'Install AutoClinic with the "rag" extra to use clinic retrieval'
            ) from exc
        self._model = module.SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return normalized vectors without sending text to an external service."""
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in vectors]
