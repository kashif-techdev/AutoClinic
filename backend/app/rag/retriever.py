"""Thresholded retrieval from approved clinic documents."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from app.config import settings
from app.rag.embedding import SentenceTransformerEmbedder, TextEmbedder
from app.rag.vector_store import VectorCollection, open_collection
from app.safety.pii import mask_pii


class ClinicKnowledgeRetriever:
    """Return only sufficiently similar clinic content with source citations."""

    def __init__(
        self,
        *,
        persist_directory: Path | None = None,
        embedder: TextEmbedder | None = None,
        collection: VectorCollection | None = None,
        similarity_threshold: float | None = None,
        top_k: int | None = None,
    ) -> None:
        threshold = (
            settings.rag_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        result_limit = settings.rag_top_k if top_k is None else top_k
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if result_limit < 1:
            raise ValueError("top_k must be at least one")
        self._threshold = threshold
        self._top_k = result_limit
        self._embedder = embedder or SentenceTransformerEmbedder()
        self._collection = collection or open_collection(
            persist_directory or settings.rag_persist_dir
        )

    def retrieve(
        self, query: str, language: str
    ) -> Sequence[Mapping[str, object]]:
        """Return ranked, threshold-passing chunks with human-readable citations."""
        del language
        masked_query = mask_pii(query).strip()
        if not masked_query or self._collection.count() == 0:
            return []
        vectors = self._embedder.encode([masked_query])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("Query embedder returned an invalid vector")
        raw = self._collection.query(
            query_embeddings=vectors,
            n_results=min(self._top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents = cast(list[list[str | None]] | None, raw.get("documents"))
        metadatas = cast(
            list[list[dict[str, object] | None]] | None, raw.get("metadatas")
        )
        distances = cast(list[list[float | None]] | None, raw.get("distances"))
        if not documents or not metadatas or not distances:
            raise RuntimeError("Vector store returned incomplete retrieval results")
        doc_rows, metadata_rows, distance_rows = (
            documents[0],
            metadatas[0],
            distances[0],
        )
        if not (len(doc_rows) == len(metadata_rows) == len(distance_rows)):
            raise RuntimeError("Vector store result fields have different lengths")

        results: list[Mapping[str, object]] = []
        for content, metadata, distance in zip(
            doc_rows, metadata_rows, distance_rows, strict=True
        ):
            if content is None or metadata is None or distance is None:
                continue
            if not math.isfinite(distance):
                raise RuntimeError("Vector store returned a non-finite distance")
            score = 1.0 - distance
            if score < self._threshold:
                continue
            title = metadata.get("title")
            section = metadata.get("section")
            source = metadata.get("source")
            if not all(
                isinstance(value, str) and value
                for value in (title, section, source)
            ):
                raise RuntimeError("Retrieved chunk is missing source metadata")
            results.append(
                {
                    "title": title,
                    "section": section,
                    "source": source,
                    "content": content,
                    "score": score,
                    "citation": f"[{title}]",
                    "handoff_required": metadata.get("handoff_required") is True,
                }
            )
        return results
