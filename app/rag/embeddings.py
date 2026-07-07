import hashlib
import math
from abc import ABC, abstractmethod

from app.core.config import settings


class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...


class LocalHashingEmbeddingProvider(EmbeddingProvider):
    """Deterministic, dependency-free embedding using feature hashing.

    This is a classic feature-hashing / "hashing trick" embedding: each
    token is hashed into one of `dim` buckets, and the resulting vector is
    L2-normalized so cosine similarity behaves sensibly. It won't match the
    semantic quality of a transformer embedding model, but it requires no
    model download and no API key, which keeps CI, tests, and local demos
    fast and offline. Swap in `HuggingFaceEmbeddingProvider` or
    `OpenAIEmbeddingProvider` for production-quality retrieval.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = text.lower().split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            bucket = int(digest, 16) % self.dim
            sign = 1.0 if int(digest[:2], 16) % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """Production-quality embeddings via sentence-transformers.

    Requires `sentence-transformers` installed and network access to
    download the model on first use (or a pre-cached model directory).
    """

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Production embeddings via the OpenAI API. Requires OPENAI_API_KEY."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = 1536

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embedding_provider() -> EmbeddingProvider:
    if settings.EMBEDDING_PROVIDER == "huggingface":
        return HuggingFaceEmbeddingProvider(settings.HUGGINGFACE_MODEL)
    if settings.EMBEDDING_PROVIDER == "openai":
        return OpenAIEmbeddingProvider(settings.OPENAI_API_KEY)
    return LocalHashingEmbeddingProvider(dim=settings.EMBEDDING_DIM)
