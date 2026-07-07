from app.rag.eval import EvalCase, hit_at_k
from app.rag.pipeline import RAGPipeline


def test_hit_at_k_scores_expected_source():
    test_pipeline = RAGPipeline()
    test_pipeline.ingest(
        "The Amazon rainforest produces roughly 20% of the world's oxygen.",
        source="amazon.txt",
    )
    test_pipeline.ingest(
        "The Sahara desert is the largest hot desert in the world.",
        source="sahara.txt",
    )

    cases = [
        EvalCase("What does the Amazon rainforest produce?", "amazon.txt"),
        EvalCase("What is the largest hot desert?", "sahara.txt"),
    ]

    result = hit_at_k(test_pipeline, cases, k=4)
    assert result["total_cases"] == 2
    assert result["hit_at_k"] == 1.0
    assert all(d["hit"] for d in result["details"])


def test_hit_at_k_with_empty_cases():
    test_pipeline = RAGPipeline()
    result = hit_at_k(test_pipeline, [], k=4)
    assert result["hit_at_k"] == 0.0
    assert result["total_cases"] == 0
