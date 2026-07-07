from app.rag.vectorstore import StoredChunk

RAG_PROMPT_TEMPLATE = """Answer the question using ONLY the context below. \
If the context doesn't contain the answer, say you don't know — do not \
make up information.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_prompt(question: str, context_chunks: list[StoredChunk]) -> str:
    context = "\n\n".join(
        f"[Source: {c.source}, chunk {c.chunk_index}]\n{c.text}" for c in context_chunks
    )
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


UNCERTAIN_PHRASES = (
    "i don't know",
    "i do not know",
    "not sure",
    "cannot determine",
    "no information",
)


def validate_answer(answer: str, context_chunks: list[StoredChunk]) -> dict:
    """Lightweight grounding check before surfacing an answer to the user.

    This mirrors the "prompt templates and response validation logic" /
    "reducing hallucinations" pattern from production RAG work: rather than
    trusting the LLM output blindly, flag answers that look uncertain or
    that share very little vocabulary overlap with the retrieved context.
    """
    normalized = answer.lower()
    is_uncertain = any(phrase in normalized for phrase in UNCERTAIN_PHRASES)

    context_tokens = set()
    for chunk in context_chunks:
        context_tokens.update(chunk.text.lower().split())
    answer_tokens = set(normalized.split())

    overlap = len(answer_tokens & context_tokens) / max(len(answer_tokens), 1)
    is_grounded = overlap >= 0.15 or is_uncertain

    return {
        "is_uncertain": is_uncertain,
        "is_grounded": is_grounded,
        "vocabulary_overlap": round(overlap, 3),
    }
