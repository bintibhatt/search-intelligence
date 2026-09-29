from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from nlp.embeddings import compute_cosine_similarity
from retrieval.chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    source: str
    score: float
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "document_id": self.chunk.document_id,
            "source": self.source,
            "score": round(float(self.score), 4),
            "text": self.chunk.text,
            "metadata": self.metadata,
        }


class InMemoryVectorStore:
    """
    Lightweight, transparent in-memory vector store.
    Stores chunks alongside their dense float32 vector embeddings and
    performs exact Top-K nearest neighbor search via cosine similarity.
    """

    def __init__(self):
        self.chunks: List[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self._document_registry: dict[str, dict] = {}

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Add chunks and their corresponding embeddings into the store.
        
        Args:
            chunks: List of Chunk objects.
            embeddings: 2D numpy array of shape (len(chunks), embedding_dim).
        """
        if not chunks:
            return

        embeddings_arr = np.asarray(embeddings, dtype=np.float32)
        if len(chunks) != len(embeddings_arr):
            raise ValueError(
                f"Mismatch: Got {len(chunks)} chunks but {len(embeddings_arr)} embeddings."
            )

        if self.embeddings is None or len(self.chunks) == 0:
            self.embeddings = embeddings_arr
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings_arr])

        self.chunks.extend(chunks)

        # Update document registry
        for chunk in chunks:
            doc_id = chunk.document_id
            if doc_id not in self._document_registry:
                self._document_registry[doc_id] = {
                    "document_id": doc_id,
                    "source": chunk.source,
                    "chunk_count": 0,
                    "metadata": chunk.metadata,
                }
            self._document_registry[doc_id]["chunk_count"] += 1

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0
    ) -> List[SearchResult]:
        """
        Execute cosine similarity search over stored vectors and return Top-K ranked results.
        
        Args:
            query_embedding: Dense embedding vector for user query.
            top_k: Number of highest-ranked results to return.
            score_threshold: Minimum similarity score cutoff.
            
        Returns:
            List of SearchResult objects sorted by score descending.
        """
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        # Explicit cosine similarity computation
        scores = compute_cosine_similarity(query_embedding, self.embeddings)

        # Rank indices descending by score
        ranked_indices = np.argsort(scores)[::-1]

        results: List[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < score_threshold:
                continue

            chunk = self.chunks[idx]
            result = SearchResult(
                chunk=chunk,
                source=chunk.source,
                score=score,
                metadata=chunk.metadata,
            )
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def list_documents(self) -> List[dict]:
        """Return summary of all registered documents currently indexed."""
        return list(self._document_registry.values())

    def get_chunk_count(self) -> int:
        return len(self.chunks)

    def get_document_count(self) -> int:
        return len(self._document_registry)

    def clear(self):
        """Reset the vector store state."""
        self.chunks = []
        self.embeddings = None
        self._document_registry = {}
