from abc import ABC, abstractmethod

from app.core.config import settings
from app.rag.vectorstore import StoredChunk


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, question: str, context_chunks: list[StoredChunk]) -> str: ...


class ExtractiveLLMProvider(LLMProvider):
    """No-API-key fallback: returns the most relevant retrieved passage(s)
    directly instead of generating free-form text.

    This keeps the service fully functional — and CI/tests fully offline —
    without an LLM API key. It's also a legitimate small-scale QA strategy
    on its own (extractive QA), and a clear seam for swapping in
    `OpenAILLMProvider` once a key is configured.
    """

    def generate(self, question: str, context_chunks: list[StoredChunk]) -> str:
        if not context_chunks:
            return "I couldn't find any relevant information in the indexed documents to answer that."

        top = context_chunks[0]
        answer = (
            f"Based on the most relevant passage (source: {top.source}):\n\n{top.text}"
        )
        if len(context_chunks) > 1:
            answer += f"\n\n(Additional supporting context found in {len(context_chunks) - 1} other passage(s).)"
        return answer


class OpenAILLMProvider(LLMProvider):
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, question: str, context_chunks: list[StoredChunk]) -> str:
        from app.rag.prompts import build_rag_prompt

        prompt = build_rag_prompt(question, context_chunks)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise, source-grounded assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""


def get_llm_provider() -> LLMProvider:
    if settings.LLM_PROVIDER == "openai":
        return OpenAILLMProvider(settings.OPENAI_API_KEY, settings.OPENAI_MODEL)
    return ExtractiveLLMProvider()
