"""Offline tests for clinic knowledge ingestion and thresholded retrieval."""

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from app.rag.documents import load_knowledge_chunks
from app.rag.embedding import TextEmbedder
from app.rag.evaluation import evaluate_retrieval
from app.rag.ingest import KB_DIRECTORY, ingest_knowledge_base
from app.rag.retriever import ClinicKnowledgeRetriever
from app.rag.vector_store import open_collection

RETRIEVAL_SET = Path(__file__).parents[1] / "app" / "rag" / "retrieval_set.json"


class LexicalEmbedder:
    """Deterministic local test encoder; no model download or external call."""

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * 256
            for token in set(re.findall(r"[a-z0-9]+", text.casefold())):
                index = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % len(
                    vector
                )
                vector[index] += 1.0
            vectors.append(vector)
        return vectors


class MemoryCollection:
    """Small cosine-search test double implementing the Chroma boundary."""

    def __init__(self) -> None:
        self.rows: dict[
            str, tuple[list[float], str, Mapping[str, str | bool]]
        ] = {}

    def count(self) -> int:
        return len(self.rows)

    def upsert(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, str | bool]],
    ) -> None:
        for row_id, vector, document, metadata in zip(
            ids, embeddings, documents, metadatas, strict=True
        ):
            self.rows[row_id] = (list(vector), document, dict(metadata))

    def query(
        self,
        *,
        query_embeddings: Sequence[Sequence[float]],
        n_results: int,
        include: list[Literal["documents", "metadatas", "distances"]],
    ) -> dict[str, object]:
        del include
        query = list(query_embeddings[0])
        ranked = sorted(
            (
                (
                    _cosine_similarity(query, vector),
                    document,
                    metadata,
                )
                for vector, document, metadata in self.rows.values()
            ),
            key=lambda row: row[0],
            reverse=True,
        )[:n_results]
        return {
            "documents": [[document for _, document, _ in ranked]],
            "metadatas": [[dict(metadata) for _, _, metadata in ranked]],
            "distances": [[1.0 - score for score, _, _ in ranked]],
        }


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(first * second for first, second in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def test_knowledge_chunks_are_stable_bounded_and_mark_handoffs() -> None:
    chunks = load_knowledge_chunks(KB_DIRECTORY, max_characters=200)
    repeat = load_knowledge_chunks(KB_DIRECTORY, max_characters=200)

    assert [chunk.id for chunk in chunks] == [chunk.id for chunk in repeat]
    assert all(len(chunk.content) <= 200 for chunk in chunks)
    assert any(chunk.handoff_required for chunk in chunks)
    assert all(chunk.metadata()["source"].endswith(".md") for chunk in chunks)


def test_ingestion_is_idempotent_and_retrieval_returns_citations() -> None:
    collection = MemoryCollection()
    embedder: TextEmbedder = LexicalEmbedder()

    first_count = ingest_knowledge_base(
        directory=KB_DIRECTORY,
        embedder=embedder,
        collection=collection,
    )
    second_count = ingest_knowledge_base(
        directory=KB_DIRECTORY,
        embedder=embedder,
        collection=collection,
    )
    retriever = ClinicKnowledgeRetriever(
        embedder=embedder,
        collection=collection,
        similarity_threshold=0.2,
    )

    results = retriever.retrieve("What are the clinic opening hours?", "en")

    assert first_count == second_count
    assert collection.count() == first_count
    assert results
    assert results[0]["source"] == "opening-hours.md"
    assert results[0]["citation"] == "[Opening Hours and Local Time]"
    assert isinstance(results[0]["score"], float)


def test_retrieval_masks_pii_and_returns_no_low_similarity_matches() -> None:
    collection = MemoryCollection()
    embedder = LexicalEmbedder()
    ingest_knowledge_base(
        directory=KB_DIRECTORY,
        embedder=embedder,
        collection=collection,
    )
    retriever = ClinicKnowledgeRetriever(
        embedder=embedder,
        collection=collection,
        similarity_threshold=0.95,
    )

    results = retriever.retrieve(
        "Parking details for +1 (555) 010-1234", "en"
    )

    assert "+1 (555) 010-1234" not in embedder.inputs[-1]
    assert "<PHONE>" in embedder.inputs[-1]
    assert results == []


def test_retrieval_test_set_contains_twenty_documented_queries() -> None:
    cases = json.loads(RETRIEVAL_SET.read_text(encoding="utf-8"))
    known_sources = {path.name for path in KB_DIRECTORY.glob("*.md")}

    assert len(cases) == 20
    assert {case["language"] for case in cases} == {"en", "roman_ur"}
    assert all(case["expected_doc"] in known_sources for case in cases)


def test_persistent_chroma_collection_supports_local_ingestion_and_search(
    tmp_path: Path,
) -> None:
    collection = open_collection(tmp_path / "chroma")
    embedder = LexicalEmbedder()
    ingested = ingest_knowledge_base(
        directory=KB_DIRECTORY,
        embedder=embedder,
        collection=collection,
    )
    retriever = ClinicKnowledgeRetriever(
        embedder=embedder,
        collection=collection,
        similarity_threshold=0.2,
    )

    results = retriever.retrieve("clinic opening hours", "en")

    assert collection.count() == ingested
    assert results[0]["source"] == "opening-hours.md"


def test_hit_at_three_evaluation_runs_the_bilingual_query_set() -> None:
    collection = MemoryCollection()
    embedder = LexicalEmbedder()
    ingest_knowledge_base(
        directory=KB_DIRECTORY,
        embedder=embedder,
        collection=collection,
    )
    retriever = ClinicKnowledgeRetriever(
        embedder=embedder,
        collection=collection,
        similarity_threshold=0.0,
    )

    result = evaluate_retrieval(retriever)

    assert result.total == 20
    assert result.k == 3
    assert 0 <= result.hits <= result.total
