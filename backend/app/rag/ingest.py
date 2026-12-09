"""Embed and upsert the approved clinic knowledge base into local Chroma."""

import math
from collections.abc import Sequence
from pathlib import Path

from app.config import settings
from app.rag.documents import KnowledgeChunk, load_knowledge_chunks
from app.rag.embedding import SentenceTransformerEmbedder, TextEmbedder
from app.rag.vector_store import VectorCollection, open_collection

KB_DIRECTORY = Path(__file__).parent / "kb"


def ingest_knowledge_base(
    *,
    directory: Path = KB_DIRECTORY,
    persist_directory: Path | None = None,
    embedder: TextEmbedder | None = None,
    collection: VectorCollection | None = None,
) -> int:
    """Encode approved documents and deterministically upsert every chunk."""
    chunks = load_knowledge_chunks(directory)
    encoder = embedder or SentenceTransformerEmbedder()
    vectors = encoder.encode([chunk.content for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding count does not match knowledge chunk count")
    if any(not vector or not all(map(_finite_number, vector)) for vector in vectors):
        raise RuntimeError("Embedding vectors must contain finite values")

    target = collection or open_collection(
        persist_directory or settings.rag_persist_dir
    )
    _upsert_chunks(target, chunks, vectors)
    return len(chunks)


def _upsert_chunks(
    collection: VectorCollection,
    chunks: Sequence[KnowledgeChunk],
    vectors: Sequence[Sequence[float]],
) -> None:
    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        embeddings=vectors,
        documents=[chunk.content for chunk in chunks],
        metadatas=[chunk.metadata() for chunk in chunks],
    )


def _finite_number(value: float) -> bool:
    return isinstance(value, int | float) and math.isfinite(value)


def main() -> None:
    """Ingest the packaged clinic knowledge base for local retrieval."""
    count = ingest_knowledge_base()
    print(f"Indexed {count} clinic knowledge chunks.")


if __name__ == "__main__":
    main()
