import threading
from dataclasses import dataclass

import faiss
import numpy as np


@dataclass
class StoredChunk:
    text: str
    source: str
    chunk_index: int
    doc_id: str


class VectorStore:
    """Thread-safe in-process FAISS index over normalized embeddings.

    Uses IndexFlatIP (inner product) on L2-normalized vectors, which is
    mathematically equivalent to cosine similarity — the standard setup for
    semantic search when embeddings are normalized.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[StoredChunk] = []
        self._lock = threading.Lock()

    def add(self, vectors: list[list[float]], chunks: list[StoredChunk]) -> None:
        if not vectors:
            return
        matrix = np.array(vectors, dtype="float32")
        with self._lock:
            self.index.add(matrix)
            self.chunks.extend(chunks)

    def search(
        self, query_vector: list[float], top_k: int = 4
    ) -> list[tuple[StoredChunk, float]]:
        if self.index.ntotal == 0:
            return []
        query = np.array([query_vector], dtype="float32")
        with self._lock:
            scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Rebuilds the index without the given document's chunks.

        FAISS's flat index doesn't support in-place deletion by id, so we
        rebuild from the retained chunks. Fine for the scale this in-memory
        store targets; a production deployment with large corpora would use
        IndexIDMap plus IVF/HNSW, or an external vector DB (Pinecone,
        Weaviate, pgvector).
        """
        with self._lock:
            keep = [
                (c, v)
                for c, v in zip(self.chunks, self._all_vectors())
                if c.doc_id != doc_id
            ]
            removed = len(self.chunks) - len(keep)
            self.index = faiss.IndexFlatIP(self.dim)
            self.chunks = []
            if keep:
                kept_chunks, kept_vectors = zip(*keep)
                self.index.add(np.array(kept_vectors, dtype="float32"))
                self.chunks = list(kept_chunks)
            return removed

    def _all_vectors(self) -> list[list[float]]:
        if self.index.ntotal == 0:
            return []
        return self.index.reconstruct_n(0, self.index.ntotal).tolist()

    @property
    def size(self) -> int:
        return self.index.ntotal
