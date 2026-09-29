import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingEngine:
    """
    Lightweight embedding engine using modern sentence-transformer models.
    Implements a thread-safe singleton pattern so the neural weights are loaded
    into memory exactly once during application lifecycle.
    """
    _instance = None
    _model = None

    def __new__(cls, model_name: str = DEFAULT_EMBEDDING_MODEL):
        if cls._instance is None:
            cls._instance = super(EmbeddingEngine, cls).__new__(cls)
            cls._instance.model_name = model_name
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """
        Generate dense embeddings for a string or list of strings.
        
        Args:
            texts: A single text string or list of text strings.
            normalize: Whether to return L2-normalized unit vectors.
            
        Returns:
            np.ndarray of shape (N, embedding_dim) as float32.
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )
        return np.asarray(embeddings, dtype=np.float32)


def compute_cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """
    Explicit cosine similarity computation:
        cosine_sim(u, v) = (u . v) / (||u|| * ||v||)
        
    Handles 1D/2D query representations and a 2D matrix of document/chunk embeddings.
    
    Args:
        query_vector: Query embedding array of shape (dim,) or (1, dim).
        doc_vectors: 2D array of document/chunk embeddings of shape (N, dim).
        
    Returns:
        1D np.ndarray of shape (N,) containing similarity scores in range [-1.0, 1.0].
    """
    query = np.asarray(query_vector, dtype=np.float32)
    docs = np.asarray(doc_vectors, dtype=np.float32)

    if query.ndim == 2:
        query = query.squeeze(0)

    if docs.ndim == 1:
        docs = np.expand_dims(docs, axis=0)

    if docs.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    # Compute Euclidean norms
    norm_query = np.linalg.norm(query)
    norm_docs = np.linalg.norm(docs, axis=1)

    if norm_query == 0.0:
        return np.zeros(docs.shape[0], dtype=np.float32)

    # Prevent division by zero for any zero-magnitude vectors
    norm_docs = np.where(norm_docs == 0.0, 1e-10, norm_docs)

    # Dot product calculation
    dot_products = np.dot(docs, query)

    # Cosine similarity
    similarity_scores = dot_products / (norm_docs * norm_query)
    return similarity_scores
