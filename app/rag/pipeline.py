import uuid

from app.core.config import settings
from app.rag.cache import get_query_cache, make_cache_key
from app.rag.chunking import chunk_text
from app.rag.embeddings import get_embedding_provider
from app.rag.llm import get_llm_provider
from app.rag.prompts import validate_answer
from app.rag.vectorstore import StoredChunk, VectorStore


class RAGPipeline:
    def __init__(self):
        self.embedding_provider = get_embedding_provider()
        self.llm_provider = get_llm_provider()
        self.vector_store = VectorStore(dim=self.embedding_provider.dim)
        self.cache = get_query_cache()
        self.documents: dict[str, dict] = {}

    def ingest(self, text: str, source: str) -> dict:
        doc_id = str(uuid.uuid4())
        chunks = chunk_text(
            text,
            source=source,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
        )
        if not chunks:
            raise ValueError("Document contained no extractable text")

        vectors = self.embedding_provider.embed_documents([c.text for c in chunks])
        stored_chunks = [
            StoredChunk(
                text=c.text, source=source, chunk_index=c.chunk_index, doc_id=doc_id
            )
            for c in chunks
        ]
        self.vector_store.add(vectors, stored_chunks)
        self.documents[doc_id] = {"source": source, "chunk_count": len(chunks)}
        return {"doc_id": doc_id, "source": source, "chunk_count": len(chunks)}

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        self.vector_store.delete_by_doc_id(doc_id)
        del self.documents[doc_id]
        return True

    def query(
        self, question: str, top_k: int | None = None, use_cache: bool = True
    ) -> dict:
        cache_key = make_cache_key(question)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {**cached, "cache_hit": True}

        query_vector = self.embedding_provider.embed_query(question)
        results = self.vector_store.search(query_vector, top_k=top_k or settings.TOP_K)
        context_chunks = [chunk for chunk, _score in results]

        answer = self.llm_provider.generate(question, context_chunks)
        validation = validate_answer(answer, context_chunks)

        response = {
            "answer": answer,
            "sources": [
                {
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "score": round(score, 4),
                }
                for c, score in results
            ],
            "validation": validation,
            "cache_hit": False,
        }

        if use_cache:
            self.cache.set(
                cache_key, {k: v for k, v in response.items() if k != "cache_hit"}
            )

        return response


# Single shared pipeline instance for the process. For a horizontally
# scaled deployment, the FAISS index and cache would move to shared
# services (a managed vector DB and Redis respectively) rather than
# living in-process — see README "Scaling notes".
pipeline = RAGPipeline()
