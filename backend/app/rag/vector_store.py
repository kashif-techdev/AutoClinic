"""Typed boundary for the local Chroma collection."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol, cast


class VectorCollection(Protocol):
    """Minimal Chroma operations used by the knowledge base."""

    def count(self) -> int:
        """Return the number of indexed chunks."""

    def upsert(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, str | bool]],
    ) -> None:
        """Insert or replace chunks by deterministic identifier."""

    def query(
        self,
        *,
        query_embeddings: Sequence[Sequence[float]],
        n_results: int,
        include: list[Literal["documents", "metadatas", "distances"]],
    ) -> dict[str, object]:
        """Return ranked chunks, metadata, and distances."""


COLLECTION_NAME = "clinic_knowledge"


def open_collection(persist_directory: Path) -> VectorCollection:
    """Open or create the persistent cosine-similarity collection."""
    try:
        chromadb = import_module("chromadb")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'Install AutoClinic with the "rag" extra to use clinic retrieval'
        ) from exc
    config = import_module("chromadb.config")
    client = chromadb.PersistentClient(
        path=str(persist_directory),
        settings=config.Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    return cast(VectorCollection, collection)
