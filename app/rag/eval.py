"""Retrieval evaluation harness.

Given a small labeled set of (question, expected_source) pairs, scores
whether the retriever surfaces a chunk from the expected source in its
top-k results. This is a minimal but genuine IR evaluation — the kind of
signal that should gate deploys of a RAG pipeline, similar in spirit to
"evaluation harnesses ... to validate GenAI outputs before surfacing to
end users" from production RAG work.

Run directly:  python -m app.rag.eval
"""

from dataclasses import dataclass

from app.rag.pipeline import RAGPipeline


@dataclass
class EvalCase:
    question: str
    expected_source: str


def hit_at_k(pipeline: RAGPipeline, cases: list[EvalCase], k: int = 4) -> dict:
    hits = 0
    details = []
    for case in cases:
        result = pipeline.query(case.question, top_k=k, use_cache=False)
        sources_hit = {s["source"] for s in result["sources"]}
        hit = case.expected_source in sources_hit
        hits += int(hit)
        details.append(
            {
                "question": case.question,
                "expected_source": case.expected_source,
                "retrieved_sources": list(sources_hit),
                "hit": hit,
            }
        )

    return {
        "hit_at_k": round(hits / len(cases), 3) if cases else 0.0,
        "total_cases": len(cases),
        "details": details,
    }


if __name__ == "__main__":
    import json

    pipeline = RAGPipeline()
    pipeline.ingest(
        "The Eiffel Tower was completed in 1889 and stands in Paris, France.",
        source="landmarks.txt",
    )
    pipeline.ingest(
        "Python was created by Guido van Rossum and first released in 1991.",
        source="python_history.txt",
    )

    cases = [
        EvalCase("When was the Eiffel Tower built?", "landmarks.txt"),
        EvalCase("Who created Python?", "python_history.txt"),
    ]

    print(json.dumps(hit_at_k(pipeline, cases), indent=2))
