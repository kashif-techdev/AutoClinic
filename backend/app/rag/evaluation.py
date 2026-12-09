"""Measure document hit@k against the bilingual retrieval test set."""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.rag.retriever import ClinicKnowledgeRetriever

RETRIEVAL_SET = Path(__file__).with_name("retrieval_set.json")


class RetrievalCase(BaseModel):
    """One synthetic query and its expected source document."""

    model_config = ConfigDict(extra="forbid")

    id: str
    language: str
    query: str
    expected_doc: str


@dataclass(frozen=True)
class RetrievalEvaluation:
    """Aggregate hit@k result for the fixed retrieval test set."""

    hits: int
    total: int
    k: int

    @property
    def hit_rate(self) -> float:
        """Return the fraction of cases with an expected source in the top k."""
        return self.hits / self.total


def evaluate_retrieval(
    retriever: ClinicKnowledgeRetriever,
    *,
    dataset_path: Path = RETRIEVAL_SET,
    k: int = 3,
) -> RetrievalEvaluation:
    """Run each synthetic query and compute expected-source hit@k."""
    if k < 1:
        raise ValueError("k must be at least one")
    raw: object = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Retrieval dataset must be a non-empty JSON array")
    cases = [RetrievalCase.model_validate(item) for item in raw]
    hits = 0
    for case in cases:
        results = retriever.retrieve(case.query, case.language)
        if any(result.get("source") == case.expected_doc for result in results[:k]):
            hits += 1
    return RetrievalEvaluation(hits=hits, total=len(cases), k=k)


def main() -> None:
    """Evaluate the local multilingual embedding model on the fixed query set."""
    result = evaluate_retrieval(ClinicKnowledgeRetriever())
    print(
        f"RAG hit@{result.k}: {result.hits}/{result.total} "
        f"({result.hit_rate:.1%})"
    )


if __name__ == "__main__":
    main()
